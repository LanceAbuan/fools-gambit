"""Atomic trainer heartbeat for watchdog liveness (OPS-001).

The watchdog must distinguish a healthy GPU-bound gate from a hung process.
Log silence and CPU time are both unreliable proxies; an explicit heartbeat
written at stage boundaries and after every arena game is not. The file is
replaced atomically so a reader sees either the previous or the new payload,
never a torn write.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

HEARTBEAT_FILENAME = "trainer_heartbeat.json"


def write_heartbeat(
    path: Path | str,
    *,
    run_id: str,
    stage: str,
    iteration: int,
    step: int = 0,
    games: int = 0,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write one heartbeat payload atomically and return it."""
    payload: dict[str, Any] = {
        "ts": time.time(),
        "run_id": run_id,
        "stage": stage,
        "iteration": int(iteration),
        "step": int(step),
        "games": int(games),
    }
    if extra:
        payload.update(extra)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    tmp.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
    os.replace(tmp, target)
    return payload


def read_heartbeat(path: Path | str) -> dict[str, Any] | None:
    """Read a heartbeat; None when absent, unreadable, or not an object."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def heartbeat_age_seconds(payload: dict[str, Any] | None, *, now: float | None = None) -> float:
    """Age of ``payload`` in seconds; ``inf`` when it has no usable timestamp."""
    if not isinstance(payload, dict):
        return float("inf")
    try:
        ts = float(payload.get("ts"))
    except (TypeError, ValueError):
        return float("inf")
    return max(0.0, (time.time() if now is None else now) - ts)