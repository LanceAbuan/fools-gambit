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
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from .artifacts import ArtifactManifest, ArtifactStore

log = logging.getLogger(__name__)

CHANNEL_SCHEMA_VERSION = 1
DEFAULT_CHANNEL = "champion"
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
        "manifest_sha256": manifest.artifact_id,
        "promoted_at": time.time(),
    }


def _read_channel_generation(path: Path) -> int | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    generation = payload.get("generation")
    if isinstance(generation, bool) or not isinstance(generation, int):
        return None
    return generation


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Sibling temp file, flush+fsync, ``os.replace`` — the pipeline protocol."""

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with tmp.open("w", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(dict(payload), sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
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
) -> str:
    """Publish one champion checkpoint as an immutable manifest bundle.

    Writes the checkpoint bytes into the content-addressed store (identical
    content deduplicates to the same artifact id), then atomically advances
    the channel with a versioned JSON pointer. Monotonic: an older
    ``generation`` never overwrites a newer channel. ``clock`` injects the
    manifest timestamp (deterministic tests).

    Returns the published ``model_id``.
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
    if (
        generation is not None
        and existing is not None
        and generation < existing
    ):
        log.info(
            "channel %s stays at generation %s (refusing older %s)",
            channel,
            existing,
            generation,
        )
        return manifest.artifact_id

    _atomic_write_json(
        channel_path,
        _channel_payload(manifest, generation=generation, tag=tag, elo=elo),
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
