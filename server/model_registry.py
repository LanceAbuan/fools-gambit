"""Manifest-first model resolution with legacy champion fallback.

This module is CPU-only and import-safe: it never imports torch. It resolves a
servable :class:`ModelRef` from published artifact manifests and falls back to
the legacy ``runs/*/champion.json`` pointers when no usable manifest exists.

Two on-disk layouts are accepted so the serving contract can evolve without a
flag day:

* the artifact-store layout: ``<root>/artifacts/<id>/manifest.json`` with a
  ``<root>/channels/<channel>`` pointer (the ``ArtifactStore`` contract);
* the serving-plan layout: ``<root>/models/<id>/manifest.json`` with a
  ``<root>/channels/champion.json`` pointer.

Channel files may contain a bare artifact id or a JSON object with
``model_id``/``artifact_id``/``id``. Manifest files use the versioned
``ArtifactManifest`` contract.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from training.engine.artifacts import ArtifactManifest

log = logging.getLogger(__name__)

DEFAULT_ELO = 800.0
MODEL_ARTIFACT_KIND = "model"
DEFAULT_CHANNEL = "champion"
_LEGACY_PREFIX = "legacy:"


@dataclass(frozen=True)
class ModelRef:
    """One servable model identity and the file that backs it."""

    model_id: str
    source: Literal["manifest", "legacy"]
    checkpoint_path: Path
    tag: str
    elo: float
    regime: str
    model_config: dict[str, object] | None = None
    manifest: ArtifactManifest | None = None
    bundle_dir: Path | None = None
    pointer_path: Path | None = None
    mtime: float = 0.0
    generation: int | None = None

    @property
    def is_manifest(self) -> bool:
        return self.source == "manifest"


def _sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def verify_bundle(manifest: ArtifactManifest, bundle_dir: Path) -> None:
    """Verify every manifest file against its recorded size and SHA-256."""

    if manifest.artifact_id != manifest.content_hash():
        raise ValueError("manifest artifact_id does not match its content")
    root = bundle_dir.resolve()
    for name, entry in manifest.files.items():
        path = (bundle_dir / name).resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"manifest file escapes bundle: {name!r}")
        if not path.is_file():
            raise FileNotFoundError(f"manifest file missing: {name!r}")
        if path.stat().st_size != entry["size"]:
            raise ValueError(f"size mismatch for {name!r}")
        if _sha256_file(path) != entry["sha256"]:
            raise ValueError(f"sha256 mismatch for {name!r}")


def _checkpoint_name(manifest: ArtifactManifest) -> str | None:
    metadata = manifest.metadata
    for key in ("checkpoint_file", "checkpoint", "weights_file", "model_file", "filename"):
        value = metadata.get(key)
        if isinstance(value, str) and value:
            return value if value in manifest.files else None
    for candidate in ("model.pt", "checkpoint.pt"):
        if candidate in manifest.files:
            return candidate
    pt_files = sorted(name for name in manifest.files if name.endswith(".pt"))
    if len(pt_files) == 1:
        return pt_files[0]
    return None


def _bundle_dirs(root: Path, model_id: str) -> Iterator[Path]:
    """Candidate bundle directories for the supported layouts, de-duplicated."""

    bases = [root]
    if root.name != "artifacts":
        bases.append(root / "artifacts")
    seen: set[Path] = set()
    for base in bases:
        for dirname in ("models", "artifacts"):
            candidate = base / dirname / model_id
            if candidate not in seen:
                seen.add(candidate)
                yield candidate


def _channel_paths(root: Path, channel: str) -> Iterator[Path]:
    names = [channel] if channel.endswith(".json") else [channel, f"{channel}.json"]
    bases = [root / "channels"]
    if root.name != "artifacts":
        bases.append(root / "artifacts" / "channels")
    seen: set[Path] = set()
    for base in bases:
        for name in names:
            path = base / name
            if path not in seen:
                seen.add(path)
                yield path


def _channel_model_id(path: Path) -> str | None:
    try:
        text = path.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    if not text:
        return None
    try:
        payload = json.loads(text)
    except ValueError:
        return text
    if isinstance(payload, str):
        return payload
    if isinstance(payload, dict):
        for key in ("model_id", "artifact_id", "id"):
            value = payload.get(key)
            if isinstance(value, str) and value:
                return value
    return None


def _safe_elo(raw: object) -> float:
    """Finite Elo metadata or the default base rating (overflow/NaN guarded)."""
    if raw is None:
        return DEFAULT_ELO
    try:
        value = float(raw)
    except (TypeError, ValueError, OverflowError):
        return DEFAULT_ELO
    if not math.isfinite(value):
        return DEFAULT_ELO
    return value


def _load_manifest(bundle_dir: Path) -> ArtifactManifest | None:
    path = bundle_dir / "manifest.json"
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return ArtifactManifest.from_dict(data)
    except (OSError, ValueError, TypeError, OverflowError):
        return None


def _manifest_ref(
    manifest: ArtifactManifest,
    bundle_dir: Path,
    *,
    channel_mtime: float,
) -> ModelRef | None:
    if manifest.kind != MODEL_ARTIFACT_KIND:
        return None
    checkpoint_name = _checkpoint_name(manifest)
    if checkpoint_name is None:
        return None
    checkpoint = bundle_dir / checkpoint_name
    if not checkpoint.is_file():
        return None
    metadata = manifest.metadata
    tag = metadata.get("tag")
    if not isinstance(tag, str) or not tag:
        tag = manifest.artifact_id
    elo = _safe_elo(metadata.get("elo"))
    regime = metadata.get("regime")
    if not isinstance(regime, str) or not regime:
        regime = "artifacts"
    config = metadata.get("model_config")
    if not isinstance(config, dict):
        config = metadata.get("config")
    if not isinstance(config, dict):
        config = None
    generation = metadata.get("generation")
    if isinstance(generation, bool) or not isinstance(generation, int):
        generation = None
    return ModelRef(
        model_id=manifest.artifact_id,
        source="manifest",
        checkpoint_path=checkpoint,
        tag=tag,
        elo=elo,
        regime=regime,
        model_config=config,
        manifest=manifest,
        bundle_dir=bundle_dir,
        mtime=channel_mtime,
        generation=generation,
    )


def resolve_manifest_model(
    artifacts_dir: str | Path,
    *,
    channel: str = DEFAULT_CHANNEL,
    verify: bool = False,
) -> ModelRef | None:
    """Resolve a published model manifest, or None when absent/unusable.

    ``verify=True`` hashes every manifest file before returning the reference;
    callers use it at session creation/load time. The hot resolve path checks
    structure and file presence only, leaving content verification to the
    eventual model load.
    """

    root = Path(artifacts_dir)
    for channel_path in _channel_paths(root, channel):
        model_id = _channel_model_id(channel_path)
        if not model_id:
            continue
        try:
            channel_mtime = channel_path.stat().st_mtime
        except OSError:
            channel_mtime = 0.0
        for bundle_dir in _bundle_dirs(root, model_id):
            manifest = _load_manifest(bundle_dir)
            if manifest is None or manifest.artifact_id != model_id:
                continue
            if verify:
                try:
                    verify_bundle(manifest, bundle_dir)
                except (OSError, ValueError):
                    continue
            ref = _manifest_ref(manifest, bundle_dir, channel_mtime=channel_mtime)
            if ref is not None:
                return ref
    return None


def _legacy_ref_from_pointer(pointer: Path, *, repo_root: Path) -> ModelRef | None:
    try:
        data = json.loads(pointer.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    raw = data.get("checkpoint_path")
    if not isinstance(raw, str) or not raw:
        return None
    checkpoint = Path(raw)
    if not checkpoint.is_absolute():
        checkpoint = repo_root / checkpoint
    if not checkpoint.is_file():
        return None
    try:
        pointer_stat = pointer.stat()
        checkpoint_stat = checkpoint.stat()
    except OSError:
        return None
    tag = data.get("tag")
    if not isinstance(tag, str) or not tag:
        tag = checkpoint.stem
    elo = _safe_elo(data.get("elo"))
    config = data.get("model_config")
    if not isinstance(config, dict):
        config = None
    generation = data.get("generation")
    if isinstance(generation, bool) or not isinstance(generation, int):
        generation = None
    regime = pointer.parent.name
    identity = f"{regime}\0{tag}\0{checkpoint_stat.st_mtime_ns}\0{checkpoint_stat.st_size}"
    digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:16]
    return ModelRef(
        model_id=f"{_LEGACY_PREFIX}{regime}:{tag}:{digest}",
        source="legacy",
        checkpoint_path=checkpoint,
        tag=tag,
        elo=elo,
        regime=regime,
        model_config=config,
        pointer_path=pointer,
        mtime=pointer_stat.st_mtime,
        generation=generation,
    )


def legacy_model_from_pointer(pointer: str | Path, *, repo_root: str | Path) -> ModelRef | None:
    """Adapt one legacy ``champion.json`` pointer into a ModelRef."""

    return _legacy_ref_from_pointer(Path(pointer), repo_root=Path(repo_root))


def resolve_legacy_models(runs_dir: str | Path, *, repo_root: str | Path) -> list[ModelRef]:
    """All valid legacy champion pointers, newest first."""

    root = Path(runs_dir)
    repo = Path(repo_root)
    refs: list[ModelRef] = []
    for pointer in root.glob(f"*/{DEFAULT_CHANNEL}.json"):
        ref = _legacy_ref_from_pointer(pointer, repo_root=repo)
        if ref is not None:
            refs.append(ref)
    refs.sort(key=lambda ref: ref.mtime, reverse=True)
    return refs


def resolve_legacy_model(
    runs_dir: str | Path, *, repo_root: str | Path
) -> ModelRef | None:
    """Newest valid legacy champion pointer, or None."""

    refs = resolve_legacy_models(runs_dir, repo_root=repo_root)
    return refs[0] if refs else None


def resolve_model(
    artifacts_dir: str | Path,
    runs_dir: str | Path,
    *,
    repo_root: str | Path,
    channel: str = DEFAULT_CHANNEL,
    verify: bool = False,
) -> ModelRef | None:
    """Manifest-first model resolution with legacy fallback."""

    manifest_ref = resolve_manifest_model(artifacts_dir, channel=channel, verify=verify)
    if manifest_ref is not None:
        return manifest_ref
    return resolve_legacy_model(runs_dir, repo_root=repo_root)


def _all_bundle_dirs(root: Path) -> Iterator[Path]:
    """Every directory under the store's bundle roots holding a manifest.json."""

    bases = [root]
    if root.name != "artifacts":
        bases.append(root / "artifacts")
    seen: set[Path] = set()
    for base in bases:
        for dirname in ("models", "artifacts"):
            directory = base / dirname
            if not directory.is_dir():
                continue
            try:
                children = sorted(directory.iterdir())
            except OSError as exc:
                log.warning("registry: skipping unreadable bundle root %s (%s)", directory, exc)
                continue
            for child in children:
                candidate = child / "manifest.json"
                try:
                    resolved = candidate.resolve()
                except OSError as exc:
                    log.warning("registry: skipping unreadable bundle %s (%s)", child, exc)
                    continue
                if resolved in seen:
                    continue
                seen.add(resolved)
                try:
                    is_file = candidate.is_file()
                except OSError:
                    is_file = False
                if is_file:
                    yield child


def resolve_manifest_models(
    artifacts_dir: str | Path,
    *,
    channel: str = DEFAULT_CHANNEL,
    verify: bool = False,
) -> list[ModelRef]:
    """Every servable model bundle in the store, newest manifest first.

    Enumeration endpoint for listings (e.g. ``/api/checkpoints``): unlike
    :func:`resolve_manifest_model` this does not follow the channel — it lists
    all published history. Invalid or tampered bundles are skipped (or
    rejected under ``verify=True``).
    """

    root = Path(artifacts_dir)
    refs: list[ModelRef] = []
    for bundle_dir in _all_bundle_dirs(root):
        manifest = _load_manifest(bundle_dir)
        if manifest is None or manifest.kind != MODEL_ARTIFACT_KIND:
            continue
        if verify:
            try:
                verify_bundle(manifest, bundle_dir)
            except (OSError, ValueError):
                continue
        ref = _manifest_ref(manifest, bundle_dir, channel_mtime=manifest.created_at)
        if ref is not None:
            refs.append(ref)
    refs.sort(
        key=lambda ref: ref.manifest.created_at if ref.manifest is not None else 0.0,
        reverse=True,
    )
    return refs


@dataclass(frozen=True)
class OnnxExportRef:
    """One worker-visible ONNX export (from a ``latest.json`` pointer)."""

    weight_version: int
    path: Path
    sha256: str
    exported_at: float

    @property
    def model_id(self) -> str:
        return f"onnx:v{self.weight_version}"


def resolve_onnx_export(
    models_dir: str | Path | None,
    *,
    verify: bool = False,
) -> OnnxExportRef | None:
    """The worker ONNX export channel, adapted for listings; None when absent.

    Phase B compatibility reader (plan §4/§9): the worker fleet's
    ``latest.json`` is the strongest existing channel (filename, SHA-256,
    weight version); this makes it visible to the registry without importing
    trainer internals. ``verify=True`` checks the file hash before returning.
    """

    if models_dir is None:
        return None
    from training.engine.publishing import read_onnx_pointer

    try:
        pointer = read_onnx_pointer(models_dir)
    except OSError as exc:
        log.warning("onnx pointer unreadable in %s: %s", models_dir, exc)
        return None
    if pointer is None:
        return None
    try:
        pointer.path.resolve().relative_to(Path(models_dir).resolve())
    except (OSError, ValueError):
        log.warning("onnx pointer path escapes models dir: %s", pointer.path)
        return None
    ref = OnnxExportRef(
        weight_version=pointer.weight_version,
        path=pointer.path,
        sha256=pointer.sha256,
        exported_at=pointer.exported_at,
    )
    if verify:
        try:
            if not pointer.path.is_file():
                log.warning("onnx pointer names a missing file: %s", pointer.path)
                return None
            if _sha256_file(pointer.path) != pointer.sha256:
                log.warning("onnx export hash mismatch: %s", pointer.path)
                return None
        except OSError as exc:
            log.warning("onnx export unreadable: %s (%s)", pointer.path, exc)
            return None
    return ref


def resolve_model_by_id(
    model_id: str,
    artifacts_dir: str | Path,
    runs_dir: str | Path,
    *,
    repo_root: str | Path,
    verify: bool = False,
) -> ModelRef | None:
    """Resolve one pinned model identity, independent of the current channel."""

    if not isinstance(model_id, str) or not model_id:
        return None
    if model_id.startswith(_LEGACY_PREFIX):
        for ref in resolve_legacy_models(runs_dir, repo_root=repo_root):
            if ref.model_id == model_id:
                return ref
        return None
    root = Path(artifacts_dir)
    for bundle_dir in _bundle_dirs(root, model_id):
        manifest = _load_manifest(bundle_dir)
        if manifest is None or manifest.artifact_id != model_id:
            continue
        if verify:
            try:
                verify_bundle(manifest, bundle_dir)
            except (OSError, ValueError):
                return None
        return _manifest_ref(manifest, bundle_dir, channel_mtime=manifest.created_at)
    return None