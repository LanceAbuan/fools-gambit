"""Bridge recorded pipeline journal output into shadow fixtures (Phase E).

The shadow runner (``training.engine.shadow``) replays engine-native
fixtures; this module maps the trainer's journal (``train_log.jsonl``
events + checkpoint files) into that fixture shape so a real run can be
re-expressed as a shadow run:

- ``iteration`` events give per-iteration game counts (the recorded batch
  size);
- the iteration's ``game_end`` events (journal order) are content-digested
  as the batch digest;
- the iteration's ``metrics`` event becomes a synthetic optimize artifact;
- the iteration's ``arena`` checkpoint tag, hashed from the checkpoint
  file bytes, becomes the publish artifact.

That makes a recorded run's iteration/artifact structure replayable
through the engine state machine (plan Phase E: "compare event streams
and outputs with the current pipeline on fixtures"). Pure: no torch, no
pipeline imports.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping
from typing import Any

from .engine.orchestrator import OrchestratorError
from .engine.shadow import ShadowFixture, ShadowIteration

__all__ = [
    "digest_bytes",
    "digest_payload",
    "fixture_from_journal",
]


def _canonical(payload: object) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def digest_bytes(data: bytes) -> str:
    """Content address for raw bytes (checkpoint files)."""

    return f"sha256:{hashlib.sha256(data).hexdigest()}"


def digest_payload(payload: object) -> str:
    """Content address for a JSON-serializable payload (journal events)."""

    return f"sha256:{hashlib.sha256(_canonical(payload).encode('utf-8')).hexdigest()}"


def fixture_from_journal(
    run_id: str,
    events: Iterable[Mapping[str, Any]],
    *,
    checkpoint_bytes: Mapping[str, bytes] | None = None,
) -> ShadowFixture:
    """Map recorded journal events to a shadow fixture.

    ``checkpoint_bytes`` maps checkpoint tag -> raw ``.pt`` bytes; when a
    tag is missing the iteration's publish artifact is ``None``.
    """

    rows = [
        dict(event)
        for event in events
        if event.get("run_id") == run_id and event.get("source") != "feeder"
    ]
    iteration_rows = sorted(
        (row for row in rows if row.get("kind") == "iteration"),
        key=lambda row: int(row["iteration"]),
    )
    if not iteration_rows:
        raise OrchestratorError("journal has no iteration events")
    # Failed parallel-game slots emit game_end with result="*" and plies=0;
    # the iteration's `games` count only includes successes, so those failed
    # sentinels must not advance the batch cursor or enter the games digest.
    game_ends = [
        row
        for row in rows
        if row.get("kind") == "game_end"
        and row.get("result") != "*"
        and not (
            row.get("plies") is not None and int(row.get("plies") or 0) <= 0
        )
    ]
    metrics = {
        int(row["iteration"]): row for row in rows if row.get("kind") == "metrics"
    }
    arena = {
        int(row["iteration"]): row for row in rows if row.get("kind") == "arena"
    }
    checkpoints = dict(checkpoint_bytes or {})

    iterations: list[ShadowIteration] = []
    cursor = 0
    for row in iteration_rows:
        index = int(row["iteration"])
        games = int(row.get("games", 0))
        batch = game_ends[cursor : cursor + games]
        cursor += games
        train = metrics.get(index)
        checkpoint_tag = arena.get(index, {}).get("checkpoint")
        checkpoint_artifact = None
        if isinstance(checkpoint_tag, str) and checkpoint_tag in checkpoints:
            checkpoint_artifact = digest_bytes(checkpoints[checkpoint_tag])
        iterations.append(
            ShadowIteration(
                games=games,
                games_digest=digest_payload(batch),
                train_artifact=digest_payload(train) if train is not None else None,
                checkpoint_artifact=checkpoint_artifact,
                eval_payload={},
            )
        )
    return ShadowFixture(run_id=run_id, iterations=tuple(iterations))