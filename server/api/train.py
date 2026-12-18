"""Training telemetry + admin-gated training controls — §14.0 pinned contract.

Metrics read from files the WP-C pipeline writes (`data/metrics.json`);
per-regime Elo is replayed from the trainer's own arena ledger
(`data/arena.jsonl`, :mod:`server.arena`) so it agrees with the trainer by
construction. ``/api/checkpoints`` is registry-backed (plan §9 step 3): it
lists published manifest bundles plus legacy champion pointers. Control
endpoints stay 503 until the training service attaches. ADMIN_TOKEN guards
destructive calls.
"""
from __future__ import annotations

import json
import logging
import math
import threading
import time
from typing import Any

from fastapi import APIRouter, Depends, HTTPException

from .. import arena, config, journal, stockfish_elo, trainer
from ..model_registry import (
    resolve_legacy_models,
    resolve_manifest_model,
    resolve_manifest_models,
    resolve_onnx_export,
)
from .auth import require_admin

router = APIRouter()
log = logging.getLogger(__name__)

# gate_in_progress hint tuning (see _gate_hint). LIVE_QUIET_SECONDS is measured
# from the trainer's real journal cadence (~2.4 lines/s while self-play runs,
# ~2 s training phase): a live trainer that has written nothing for 3 minutes
# is not in a training phase. Arena gates write nothing at all for 40-80 min.
LIVE_QUIET_SECONDS = 180.0


def _gate_hint(
    now: float,
    last_arena_ts: float | None,
    last_journal_ts: float | None,
    *,
    alive: bool,
) -> bool:
    """Approximate "a gate is probably running" — a hint, not a state.

    Measured trainer behavior (production run ``second-light``, 2026-11-21):
    the journal streams ``live`` frames at ~2.4 lines/s through self-play and
    the short training phase, then writes NOTHING for the entire arena gate
    (gates are not broadcast move by move), and resumes with the iteration line
    when the gate result lands — a 40-80 min silence. The server therefore
    cannot see a gate start, and journal freshness cannot prove liveness during
    the one window this hint exists for; before this rule it made
    ``gate_in_progress`` structurally false during every gate.

    The honest rule: a trainer PROCESS is alive (:func:`server.trainer.trainer_alive`),
    the ledger already has a row (so past results are meaningful), and the
    journal has been silent longer than LIVE_QUIET_SECONDS. No arena-quiet
    requirement: a gate lasts 40-80 min, and demanding a 10 min arena silence
    on top of a 3 min journal silence only delays the hint by 10 min exactly
    when the page is opened right behind a fresh result.

    Known false positive: a trainer alive but hung/stalled past 3 min reads as
    mid-gate. The clean fix remains a trainer-owned flag in metrics.json, which
    overrides this key the moment it exists (see :func:`metrics_snapshot`).
    """
    if not alive:
        return False  # no trainer process: never claim a gate
    if last_arena_ts is None:
        return False  # no ledger yet: nothing to be quiet about
    if last_journal_ts is None:
        return False  # journal never written: no quiet stretch to measure
    return (now - last_journal_ts) > LIVE_QUIET_SECONDS


def metrics_snapshot() -> dict[str, Any]:
    """Metrics feed: file snapshot + ledger-replayed per-regime Elo map.

    Pinned keys (elo, loss, win_rate, games_played) come from the trainer's
    metrics.json; everything else in the file (checkpoints map, champion tag,
    U9's future champion_glicko/glicko keys) passes through additively, and
    absent keys are simply absent. `elo_by_regime` is the additive FS-2 key,
    now sourced from the ledger replay (see :mod:`server.arena`).

    Gate-visibility keys (additive, derived server-side when the trainer
    doesn't provide them — a trainer-owned key always wins via setdefault):
    ``last_arena_ts`` (newest ledger row: when the last gate result landed),
    ``last_journal_ts`` (newest train_log event: trainer last seen),
    ``trainer_alive`` (a trainer process is running — see
    :mod:`server.trainer`), and ``gate_in_progress`` (the
    :func:`_gate_hint` approximation). A page opened mid-gate can show
    "gate running — last result X min ago" instead of an
    honest-looking-but-wrong empty state.
    """
    defaults: dict[str, Any] = {
        "elo": None,
        "loss": None,
        "win_rate": None,
        "games_played": 0,
        "elo_by_regime": {},
    }
    try:
        data = json.loads(config.METRICS_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = None
    if isinstance(data, dict):
        snapshot = {**defaults, **data}
        # A readable file is available by default, but a trainer-owned
        # explicit retraction (available: false / source: ...) wins.
        snapshot.setdefault("available", True)
        snapshot.setdefault("source", "metrics_file")
        if snapshot.get("available") is False:
            # Do not let the compatibility defaults fabricate a real-looking
            # zero-valued run when the trainer explicitly retracted metrics.
            for key in ("elo", "loss", "win_rate", "games_played"):
                if key not in data:
                    snapshot[key] = None
    else:
        # No run has written metrics yet. Do not present a fully shaped,
        # zero-valued snapshot as if it were a real training run.
        snapshot = {
            **defaults,
            "games_played": None,
            "available": False,
            "source": "unavailable",
        }
    # Never raises: the arena module serves the last known map on failure.
    snapshot["elo_by_regime"] = arena.elo_by_regime()
    last_arena = arena.last_arena_ts()
    last_journal = journal.latest_event_ts()
    # Run id preference: a trainer-owned metrics key, else the journal's newest
    # event (the run actually writing). Used to scope the process match.
    run_id = snapshot.get("run_id")
    if not isinstance(run_id, str) or not run_id:
        run_id = journal.latest_run_id()
    alive = trainer.trainer_alive(run_id)
    snapshot.setdefault("last_arena_ts", last_arena)
    snapshot.setdefault("last_journal_ts", last_journal)
    snapshot.setdefault("trainer_alive", alive)
    snapshot.setdefault("gate_in_progress", _gate_hint(
        time.time(), last_arena, last_journal, alive=alive,
    ))
    # Additive Stockfish-anchored Elo feed; the module never raises, but keep
    # metrics up even if an unexpected failure slips through.
    try:
        snapshot["stockfish_elo"] = stockfish_elo.summary()
    except Exception:
        log.warning("stockfish elo summary failed; metrics served without it", exc_info=True)
        snapshot["stockfish_elo"] = {
            "available": False,
            "status": "error",
            "elo": None,
            "ci95": None,
            "bound": None,
            "games": 0,
            "score_rate": None,
            "checkpoint": None,
            "updated_at": None,
            "note": "stockfish elo summary failed",
        }
    return snapshot


def _checkpoint_sort_ts(entry: dict[str, Any]) -> float:
    """Finite numeric ``updated_at`` for checkpoint sorting (NaN/Inf -> 0)."""
    value = entry.get("updated_at")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        number = float(value)
        if math.isfinite(number):
            return number
    return 0.0


_CHECKPOINTS_CACHE_TTL_S = 1800.0
_CHECKPOINTS_CACHE_LOCK = threading.Lock()
_CHECKPOINTS_CACHE: dict[str, Any] = {"key": None, "at": 0.0, "entries": None}


def _checkpoint_cache_key() -> tuple[object, ...]:
    """Cheap invalidation key: config paths + directory/pointer mtimes."""
    parts: list[object] = [
        str(config.ARTIFACTS_DIR),
        str(config.RUNS_DIR),
        str(config.ONNX_MODELS_DIR),
        config.ARTIFACT_CHANNEL,
    ]
    for path in (
        config.ARTIFACTS_DIR,
        config.ARTIFACTS_DIR / "artifacts",
        config.ARTIFACTS_DIR / "models",
        config.ARTIFACTS_DIR / "channels",
        config.ARTIFACTS_DIR / "channels" / config.ARTIFACT_CHANNEL,
        config.RUNS_DIR,
    ):
        try:
            parts.append(path.stat().st_mtime_ns)
        except OSError:
            parts.append(None)
    try:
        pointers = sorted(config.RUNS_DIR.glob("*/champion.json"))
    except OSError:
        pointers = []
    for pointer in pointers:
        try:
            parts.append((str(pointer), pointer.stat().st_mtime_ns))
        except OSError:
            parts.append((str(pointer), None))
    if config.ONNX_MODELS_DIR is not None:
        try:
            parts.append((config.ONNX_MODELS_DIR / "latest.json").stat().st_mtime_ns)
        except OSError:
            parts.append(None)
    return tuple(parts)


def _checkpoints() -> list[dict[str, Any]]:
    """Registry-backed checkpoint listing (plan §9 step 3).

    The pipeline writes ``runs/<regime>/<run>/checkpoints`` and (since manifest
    publication) content-addressed bundles — the legacy ``data/checkpoints``
    directory is structurally empty. This lists every servable model known to
    the registry: published manifest bundles plus legacy champion pointers,
    newest first, with the channel heads flagged. Repeated generations of the
    same checkpoint tag are collapsed to the newest entry, and a short TTL
    cache avoids rescanning thousands of bundles on every page visit.
    """
    global _CHECKPOINTS_CACHE
    key = _checkpoint_cache_key()
    now = time.monotonic()
    with _CHECKPOINTS_CACHE_LOCK:
        cached = _CHECKPOINTS_CACHE
        if (
            cached.get("key") == key
            and cached.get("entries") is not None
            and now - float(cached.get("at", 0.0)) < _CHECKPOINTS_CACHE_TTL_S
        ):
            return list(cached["entries"])

    entries: dict[str, dict[str, Any]] = {}

    manifest_refs = resolve_manifest_models(config.ARTIFACTS_DIR, channel=config.ARTIFACT_CHANNEL)
    channel_ref = resolve_manifest_model(
        config.ARTIFACTS_DIR, channel=config.ARTIFACT_CHANNEL
    )
    for ref in manifest_refs:
        entries[ref.model_id] = {
            "model_id": ref.model_id,
            "name": ref.tag,
            "tag": ref.tag,
            "source": ref.source,
            "elo": ref.elo,
            "regime": ref.regime,
            "generation": ref.generation,
            "checkpoint": str(ref.checkpoint_path),
            "updated_at": ref.manifest.created_at if ref.manifest is not None else ref.mtime,
            "is_channel_head": channel_ref is not None and ref.model_id == channel_ref.model_id,
        }

    legacy_refs = resolve_legacy_models(config.RUNS_DIR, repo_root=config.ROOT)
    legacy_head = legacy_refs[0] if legacy_refs else None
    for ref in legacy_refs:
        entries.setdefault(
            ref.model_id,
            {
                "model_id": ref.model_id,
                "name": ref.tag,
                "tag": ref.tag,
                "source": ref.source,
                "elo": ref.elo,
                "regime": ref.regime,
                "generation": ref.generation,
                "checkpoint": str(ref.checkpoint_path),
                "updated_at": ref.mtime,
                "is_channel_head": legacy_head is not None
                and ref.model_id == legacy_head.model_id,
            },
        )

    # Worker ONNX export channel — listed only when explicitly configured
    # (the server never guesses trainer paths).
    onnx = resolve_onnx_export(config.ONNX_MODELS_DIR)
    if onnx is not None:
        try:
            exported_at = float(onnx.exported_at)
        except (TypeError, ValueError):
            exported_at = 0.0
        if not math.isfinite(exported_at):
            exported_at = 0.0
        entries.setdefault(
            onnx.model_id,
            {
                "model_id": onnx.model_id,
                "name": f"onnx-v{onnx.weight_version}",
                "tag": f"onnx-v{onnx.weight_version}",
                "source": "onnx",
                "elo": None,
                "regime": None,
                "generation": onnx.weight_version,
                "checkpoint": str(onnx.path),
                "updated_at": exported_at,
                "is_channel_head": True,
            },
        )

    ordered = sorted(entries.values(), key=_checkpoint_sort_ts, reverse=True)
    # The artifact store keeps every published bundle, so hundreds of
    # generations can share one checkpoint tag. Keep the newest row per tag.
    collapsed: list[dict[str, Any]] = []
    seen_tags: set[str] = set()
    for entry in ordered:
        tag = str(entry.get("tag") or entry.get("name") or entry.get("model_id") or "")
        normalized = tag.strip().lower().removesuffix(".pt")
        if normalized and normalized in seen_tags:
            continue
        if normalized:
            seen_tags.add(normalized)
        collapsed.append(entry)
    with _CHECKPOINTS_CACHE_LOCK:
        _CHECKPOINTS_CACHE = {"key": key, "at": now, "entries": collapsed}
    return list(collapsed)


@router.get("/metrics")
def metrics() -> dict[str, Any]:
    return metrics_snapshot()


@router.get("/checkpoints")
def checkpoints() -> dict[str, list[dict[str, Any]]]:
    return {"checkpoints": _checkpoints()}


@router.post("/train/start", dependencies=[Depends(require_admin)])
async def train_start() -> dict:
    raise HTTPException(status_code=503, detail="training service not attached (WP-C)")


@router.post("/train/stop", dependencies=[Depends(require_admin)])
async def train_stop() -> dict:
    raise HTTPException(status_code=503, detail="training service not attached (WP-C)")


@router.post("/train/reset", dependencies=[Depends(require_admin)])
async def train_reset() -> dict:
    raise HTTPException(status_code=503, detail="training service not attached (WP-C)")
