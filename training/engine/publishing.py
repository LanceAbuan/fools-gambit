"""Trainer-side champion manifest publication (plan §9 migration step 1).

Additive migration: when the live pipeline publishes a champion pointer
(``runs/<regime>/champion.json``), the same checkpoint is additionally written
into the content-addressed artifact store as an immutable, verified bundle and
the channel pointer advances atomically. Today's files keep being emitted —
the legacy pointers stay authoritative until serving is fully cut over.

Publishing is best-effort by design: a manifest failure must never break a
training run. The strict core raises; :func:`publish_champion_manifest_best_effort`
logs and returns ``None``.

This module is CPU-only and stdlib-only: no torch, no live-pipeline imports.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from training.durability import fsync_directory

from .artifacts import ArtifactManifest, ArtifactStore

log = logging.getLogger(__name__)

CHANNEL_SCHEMA_VERSION = 1
DEFAULT_CHANNEL = "champion"
_WRITE_LOCK = threading.Lock()
CHECKPOINT_NAME = "model.pt"

_REPO_ROOT = Path(__file__).resolve().parents[2]


def default_artifacts_root() -> Path:
    """The shared artifact-store root (same env knob as the server)."""

    override = os.environ.get("FSG_ARTIFACTS")
    return Path(override) if override else _REPO_ROOT / "artifacts"


def default_channel() -> str:
    """The published channel name (same env knob as the server)."""

    return os.environ.get("FSG_ARTIFACT_CHANNEL") or DEFAULT_CHANNEL


def _channel_payload(
    manifest: ArtifactManifest,
    *,
    generation: int | None,
    tag: str,
    elo: float,
    run_id: str,
) -> dict[str, Any]:
    """Versioned channel document (plan §9 target shape).

    The serving registry accepts bare ids or JSON objects; the JSON form
    carries the promotion provenance the plan requires.
    """

    return {
        "schema_version": CHANNEL_SCHEMA_VERSION,
        "model_id": manifest.artifact_id,
        "generation": generation,
        "tag": tag,
        "elo": elo,
        "run_id": run_id,
        "manifest_sha256": manifest.artifact_id,
        "promoted_at": time.time(),
    }


def _read_channel_payload(path: Path) -> dict[str, Any] | None:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return None
    try:
        payload = json.loads(text)
    except ValueError:
        # ArtifactStore.publish writes a bare artifact id; treat it as a
        # minimal channel document so both writers share one reader.
        stripped = text.strip()
        return {"model_id": stripped} if stripped else None
    return payload if isinstance(payload, dict) else None


def _read_channel_generation(path: Path) -> int | None:
    payload = _read_channel_payload(path)
    if payload is None:
        return None
    generation = payload.get("generation")
    if isinstance(generation, bool) or not isinstance(generation, int):
        return None
    return generation


def _read_channel_run_id(path: Path) -> str | None:
    payload = _read_channel_payload(path)
    if payload is None:
        return None
    run_id = payload.get("run_id")
    return run_id if isinstance(run_id, str) else None


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Sibling temp file, flush+fsync, ``os.replace`` — the pipeline protocol."""

    path.parent.mkdir(parents=True, exist_ok=True)
    # pid + thread id: two threads in one process must not share a temp
    # file (truncate/interleave each other's channel JSON).
    tmp = path.with_name(
        f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    )
    try:
        # Windows refuses concurrent os.replace onto one target even with
        # distinct temp files; serialize same-process writers.
        with _WRITE_LOCK:
            with tmp.open("w", encoding="utf-8", newline="\n") as handle:
                handle.write(json.dumps(dict(payload), sort_keys=True) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp, path)
            fsync_directory(path.parent)
    finally:
        tmp.unlink(missing_ok=True)


def publish_champion_manifest(
    root: str | Path,
    checkpoint_path: str | Path,
    *,
    tag: str,
    elo: float,
    regime: str,
    run_id: str,
    model_config: Mapping[str, Any],
    glicko: Mapping[str, Any] | None = None,
    generation: int | None = None,
    channel: str = DEFAULT_CHANNEL,
    clock: Callable[[], float] | None = None,
) -> str | None:
    """Publish one champion checkpoint as an immutable manifest bundle.

    Writes the checkpoint bytes into the content-addressed store (identical
    content deduplicates to the same artifact id), then atomically advances
    the channel with a versioned JSON pointer. Monotonic within a run: an
    older ``generation`` from the same ``run_id`` never overwrites a newer
    channel. A different run starts a new lineage and takes over the
    channel (its generation restarts at 0). ``clock`` injects the manifest
    timestamp (deterministic tests).

    Returns the published ``model_id``, or ``None`` when an older
    same-run generation was refused.
    """

    checkpoint = Path(checkpoint_path)
    payload = checkpoint.read_bytes()

    try:
        source = str(checkpoint.resolve().relative_to(_REPO_ROOT))
    except ValueError:
        source = str(checkpoint.resolve())

    metadata: dict[str, Any] = {
        "tag": tag,
        "elo": float(elo),
        "regime": regime,
        "run_id": run_id,
        "model_config": dict(model_config),
        "checkpoint_file": CHECKPOINT_NAME,
        "source_checkpoint": source,
    }
    if glicko is not None:
        metadata["glicko"] = dict(glicko)
    if generation is not None:
        metadata["generation"] = int(generation)

    store = ArtifactStore(root)
    manifest = store.write(
        {CHECKPOINT_NAME: payload}, kind="model", metadata=metadata, clock=clock
    )

    channel_path = store.channel_path(channel)
    existing = _read_channel_generation(channel_path)
    existing_run = _read_channel_run_id(channel_path)
    if (
        generation is not None
        and existing is not None
        and generation < existing
        and (existing_run is None or existing_run == run_id)
    ):
        # Same lineage, older generation: a delayed writer must not move
        # the channel backward. A different run is a new lineage (its
        # generation restarts at 0) and must be allowed to take over.
        log.info(
            "channel %s stays at generation %s (refusing older %s from run %s)",
            channel,
            existing,
            generation,
            run_id,
        )
        return None

    _atomic_write_json(
        channel_path,
        _channel_payload(
            manifest,
            generation=generation,
            tag=tag,
            elo=elo,
            run_id=run_id,
        ),
    )
    log.info(
        "published manifest %s to channel %s (generation %s)",
        manifest.artifact_id[:12],
        channel,
        generation,
    )
    return manifest.artifact_id


def publish_champion_manifest_best_effort(
    root: str | Path,
    checkpoint_path: str | Path,
    **kwargs: Any,
) -> str | None:
    """Best-effort wrapper: log failures, never raise, return the id or None."""

    try:
        return publish_champion_manifest(root, checkpoint_path, **kwargs)
    except Exception:
        log.warning("manifest publication failed (non-fatal)", exc_info=True)
        return None


# -- ONNX export channel (plan §4 Phase B compatibility reader) ---------------


@dataclass(frozen=True)
class OnnxPointer:
    """One published ONNX export, as recorded by the worker's ``latest.json``.

    Mirrors the worker fleet's pointer contract (filename-only path resolved
    against the models dir, SHA-256, weight version, export timestamp) so the
    registry can see worker-visible exports without importing trainer
    internals.
    """

    weight_version: int
    path: Path
    sha256: str
    exported_at: float


def read_onnx_pointer(models_dir: str | Path) -> OnnxPointer | None:
    """Read a worker ``latest.json`` export pointer; None when absent/unusable.

    Compatibility reader (plan §4 Phase B): BOM-tolerant (PowerShell/editors
    write one happily), filename-only paths resolve against ``models_dir``.
    A corrupt pointer yields ``None`` rather than an exception — callers use
    it for listings, where one bad pointer must not hide the other channels.
    """

    pointer_path = Path(models_dir) / "latest.json"
    if not pointer_path.is_file():
        return None
    try:
        data = json.loads(pointer_path.read_text(encoding="utf-8-sig"))
        if not isinstance(data, dict):
            raise TypeError("pointer must be a JSON object")
        weight_version = int(data["weight_version"])
        root = Path(models_dir).resolve()
        raw_path = Path(str(data["path"]))
        candidate = (raw_path if raw_path.is_absolute() else root / raw_path).resolve()
        candidate.relative_to(root)  # reject absolute/.. path escape
        model_path = candidate
        return OnnxPointer(
            weight_version=weight_version,
            path=model_path,
            sha256=str(data["sha256"]),
            exported_at=float(data.get("exported_at", 0.0)),
        )
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        log.warning("ignoring corrupt onnx pointer %s: %s", pointer_path, exc)
        return None
