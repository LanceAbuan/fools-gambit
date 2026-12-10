"""Immutable, content-addressed artifact contracts (CPU-only, stdlib only).

Payloads live in ``artifacts/<artifact_id>/`` next to ``manifest.json``. The id
is the SHA-256 of canonical manifest content (excluding ``created_at``), so
identical content maps to the same directory. Channel pointers are small files
under ``channels/`` replaced atomically with ``os.replace``.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import tempfile
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

from training.durability import fsync_directory, fsync_file

SCHEMA_VERSION = 1
_MANIFEST_NAME = "manifest.json"
_CHANNEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

class ArtifactError(ValueError):
    """Raised when an artifact path, manifest, or channel is invalid."""

def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ArtifactError(message)

def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


class _FrozenDict(dict):
    """A dict that refuses mutation (keeps ``isinstance(x, dict)``).

    Manifests are frozen dataclasses, but ``files``/``metadata`` were
    plain dicts, so callers could mutate a manifest into an internally
    invalid artifact_id/content_hash pair. A dict subclass blocks writes
    while staying compatible with consumers that require real dicts
    (JSON serialization, ``isinstance(..., dict)``).
    """

    def _immutable(self, *args: Any, **kwargs: Any) -> None:
        raise TypeError("manifest data is immutable")

    __setitem__ = _immutable
    __delitem__ = _immutable
    __ior__ = _immutable
    clear = _immutable
    pop = _immutable
    popitem = _immutable
    setdefault = _immutable
    update = _immutable


def _freeze_json(value: Any) -> Any:
    """Deeply freeze JSON-native data (dicts/lists become read-only)."""

    if isinstance(value, Mapping):
        return _FrozenDict(
            {key: _freeze_json(item) for key, item in value.items()}
        )
    if isinstance(value, list):
        return tuple(_freeze_json(item) for item in value)
    return value


def _thaw_json(value: Any) -> Any:
    """Inverse of :func:`_freeze_json` for JSON serialization/copies."""

    if isinstance(value, Mapping):
        return {key: _thaw_json(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw_json(item) for item in value]
    return value

def _sha256_file(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()

def _validate_relative_name(name: str) -> PurePosixPath:
    _require(isinstance(name, str) and bool(name) and "\x00" not in name and "\\" not in name,
             f"unsafe artifact path: {name!r}")
    path = PurePosixPath(name)
    _require(not path.is_absolute() and bool(path.parts) and ".." not in path.parts
             and not name.endswith("/") and not PureWindowsPath(name).drive, f"unsafe path: {name!r}")
    # Reject aliases: PurePosixPath collapses "./w" and "a//b" to "w" and
    # "a/b", but callers used the original spelling as the manifest key,
    # so two aliases wrote the same file twice and verification failed.
    _require(
        path.as_posix() == name,
        f"non-canonical artifact path: {name!r}",
    )
    return path

def _safe_join(base: Path, name: str) -> Path:
    relative = _validate_relative_name(name)
    root = base.resolve()
    target = (base / Path(*relative.parts)).resolve()
    _require(target.is_relative_to(root), f"path escapes artifact directory: {name!r}")
    return target

@dataclass(frozen=True, init=False)
class ArtifactManifest:
    schema_version: int
    artifact_id: str
    kind: str
    created_at: float
    files: dict[str, dict[str, Any]]
    metadata: dict[str, Any]
    parent_id: str | None
    def __init__(self, schema_version: int = SCHEMA_VERSION, artifact_id: str = "", kind: str = "",
                 created_at: float | None = None, files: Mapping[str, Mapping[str, Any]] | None = None,
                 metadata: Mapping[str, Any] | None = None, parent_id: str | None = None, *,
                 clock: Callable[[], float] | None = None) -> None:
        _require(isinstance(schema_version, int) and not isinstance(schema_version, bool)
                 and schema_version >= 1, "schema_version must be a positive integer")
        _require(isinstance(kind, str) and bool(kind), "kind must be a non-empty string")
        _require(isinstance(artifact_id, str), "artifact_id must be a string")
        _require(not artifact_id or _SHA256_RE.fullmatch(artifact_id) is not None,
                 f"invalid artifact id: {artifact_id!r}")
        _require(
            parent_id is None
            or (
                isinstance(parent_id, str)
                and _SHA256_RE.fullmatch(parent_id) is not None
            ),
            "parent_id must be a 64-char hex artifact id or None",
        )
        _require(files is None or isinstance(files, Mapping), "files must be a mapping")
        _require(metadata is None or isinstance(metadata, Mapping), "metadata must be a mapping")
        normalized_files: dict[str, dict[str, Any]] = {}
        names = list(files or {})
        for name in names:
            _validate_relative_name(name)
        for name in sorted(names):
            relative = _validate_relative_name(name)
            _require(relative.parts[0].casefold() != _MANIFEST_NAME, f"reserved artifact path: {name!r}")
            entry = files[name]
            _require(isinstance(entry, Mapping), f"file entry must be a mapping: {name!r}")
            digest, size = entry.get("sha256"), entry.get("size")
            _require(isinstance(digest, str) and _SHA256_RE.fullmatch(digest), f"invalid sha256 for {name!r}")
            _require(isinstance(size, int) and not isinstance(size, bool) and size >= 0,
                     f"invalid size for {name!r}")
            normalized_files[name] = {"sha256": digest, "size": size}
        normalized_metadata = json.loads(_canonical_json(dict(metadata or {})))
        stamp = (clock or time.time)() if created_at is None else created_at
        _require(isinstance(stamp, (int, float)) and not isinstance(stamp, bool)
                 and math.isfinite(stamp), "created_at must be a finite number")
        # Deep-freeze: `files`/`metadata` are read-only mappings (nested
        # lists become tuples) so callers cannot mutate a manifest into an
        # internally invalid artifact_id/content_hash pair.
        self.__dict__.update(schema_version=schema_version, kind=kind, created_at=float(stamp),
                             files=_freeze_json(normalized_files),
                             metadata=_freeze_json(normalized_metadata),
                             parent_id=parent_id)
        object.__setattr__(self, "artifact_id", artifact_id or self.content_hash())
    def content_hash(self) -> str:
        fields = ("schema_version", "kind", "files", "metadata", "parent_id")
        payload = _canonical_json(
            _thaw_json({name: getattr(self, name) for name in fields})
        ).encode()
        return hashlib.sha256(payload).hexdigest()
    def to_dict(self) -> dict[str, Any]:
        return {"schema_version": self.schema_version, "artifact_id": self.artifact_id, "kind": self.kind,
                "created_at": self.created_at, "files": _thaw_json(self.files),
                "metadata": _thaw_json(self.metadata), "parent_id": self.parent_id}
    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ArtifactManifest:
        _require(isinstance(data, Mapping), "manifest must be a mapping")
        known = {"schema_version", "artifact_id", "kind", "created_at", "files", "metadata", "parent_id"}
        unknown = set(data) - known
        _require(not unknown, f"manifest has unknown fields: {sorted(unknown)}")
        missing = {"schema_version", "kind", "created_at", "files"} - set(data)
        _require(not missing, f"manifest missing fields: {sorted(missing)}")
        manifest = cls(**dict(data))
        _require(manifest.artifact_id == manifest.content_hash(),
                 "artifact_id does not match manifest content")
        return manifest

class ArtifactStore:
    def __init__(self, root: str | os.PathLike[str]) -> None:
        self.root = Path(root)
        self.artifacts_dir = self.root / "artifacts"
        self.channels_dir = self.root / "channels"
    def artifact_dir(self, artifact_id: str) -> Path:
        _require(isinstance(artifact_id, str) and _SHA256_RE.fullmatch(artifact_id),
                 f"invalid artifact id: {artifact_id!r}")
        return self.artifacts_dir / artifact_id
    def channel_path(self, channel: str) -> Path:
        _require(isinstance(channel, str) and _CHANNEL_RE.fullmatch(channel), f"invalid channel: {channel!r}")
        return self.channels_dir / channel
    @staticmethod
    def _write_text(path: Path, text: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
                handle.write(text)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_name, path)
            fsync_directory(path.parent)
        finally:
            Path(tmp_name).unlink(missing_ok=True)
    def write(self, files: Mapping[str, bytes], *, kind: str, metadata: Mapping[str, Any] | None = None,
              parent_id: str | None = None, clock: Callable[[], float] | None = None) -> ArtifactManifest:
        _require(isinstance(files, Mapping), "files must be a mapping of relative names to bytes")
        entries: dict[str, dict[str, Any]] = {}
        payloads: dict[str, bytes] = {}
        names = list(files)
        for name in names:
            _validate_relative_name(name)
        for name in sorted(names):
            relative = _validate_relative_name(name)
            _require(relative.parts[0].casefold() != _MANIFEST_NAME, f"reserved artifact path: {name!r}")
            data = files[name]
            _require(isinstance(data, (bytes, bytearray)), f"artifact payload must be bytes: {name!r}")
            payload = bytes(data)
            entries[name] = {"sha256": hashlib.sha256(payload).hexdigest(), "size": len(payload)}
            payloads[name] = payload
        manifest = ArtifactManifest(kind=kind, files=entries, metadata=metadata,
                                    parent_id=parent_id, clock=clock)
        final_dir = self.artifact_dir(manifest.artifact_id)
        if final_dir.is_dir():
            existing = self.read_manifest(manifest.artifact_id)
            self.verify(existing)
            return existing
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        tmp_dir = Path(tempfile.mkdtemp(prefix=".tmp-artifact-", dir=self.artifacts_dir))
        try:
            for name, payload in payloads.items():
                target = _safe_join(tmp_dir, name)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(payload)
                fsync_file(target)
            self._write_text(tmp_dir / _MANIFEST_NAME, _canonical_json(manifest.to_dict()) + "\n")
            fsync_directory(tmp_dir)
            try:
                os.replace(tmp_dir, final_dir)
                fsync_directory(self.artifacts_dir)
            except OSError:
                if not final_dir.is_dir():
                    raise
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)
        return self.read_manifest(manifest.artifact_id)
    def read_manifest(self, artifact_id: str) -> ArtifactManifest:
        manifest_path = self.artifact_dir(artifact_id) / _MANIFEST_NAME
        if not manifest_path.is_file():
            raise FileNotFoundError(f"artifact {artifact_id!r} not found in {self.root}")
        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ArtifactError(f"invalid manifest for {artifact_id!r}: {exc}") from exc
        manifest = ArtifactManifest.from_dict(data)
        if manifest.artifact_id != artifact_id:
            raise ArtifactError("manifest artifact_id does not match requested artifact")
        return manifest
    def publish(self, channel: str, manifest: ArtifactManifest) -> Path:
        self.verify(manifest)
        path = self.channel_path(channel)
        self._write_text(path, manifest.artifact_id + "\n")
        return path
    def resolve(self, channel: str) -> ArtifactManifest:
        path = self.channel_path(channel)
        if not path.is_file():
            raise FileNotFoundError(f"channel {channel!r} is not published")
        text = path.read_text(encoding="utf-8").strip()
        artifact_id = text
        try:
            payload = json.loads(text)
        except ValueError:
            payload = None
        if isinstance(payload, dict):
            # Trainer-published channel documents carry the id in
            # ``model_id``; store-published channels are bare ids.
            model_id = payload.get("model_id")
            _require(
                isinstance(model_id, str),
                f"channel {channel!r} has no model_id",
            )
            artifact_id = model_id
        return self.read_manifest(artifact_id)
    def verify(self, manifest: ArtifactManifest) -> bool:
        _require(isinstance(manifest, ArtifactManifest), "manifest must be an ArtifactManifest")
        _require(manifest.artifact_id == manifest.content_hash(),
                 "artifact_id does not match manifest content")
        directory = self.artifact_dir(manifest.artifact_id)
        if not directory.is_dir():
            raise FileNotFoundError(f"artifact {manifest.artifact_id!r} is missing")
        stored = self.read_manifest(manifest.artifact_id)
        _require(stored.content_hash() == manifest.content_hash(),
                 "manifest does not match stored artifact")
        for name in sorted(manifest.files):
            expected = manifest.files[name]
            path = _safe_join(directory, name)
            if not path.is_file():
                raise FileNotFoundError(f"artifact file missing: {name!r}")
            if path.stat().st_size != expected["size"]:
                raise ArtifactError(f"size mismatch for {name!r}")
            if _sha256_file(path) != expected["sha256"]:
                raise ArtifactError(f"sha256 mismatch for {name!r}")
        return True