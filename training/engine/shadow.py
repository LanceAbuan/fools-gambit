"""Shadow-mode orchestration over recorded game batches (plan Phase E).

The coordinator in :mod:`training.engine.orchestrator` is the target state
machine for a run: ``COLLECT -> COMMIT_DATA -> OPTIMIZE -> PUBLISH ->
EVALUATE -> COMMIT_STATE`` per iteration, idempotent and keyed by
``(run_id, iteration, attempt, phase)``. This module drives that machine
from a *recorded batch fixture* — per-iteration game counts/digests and
synthetic artifact ids — and returns the deterministic event stream
(``EventRecord`` envelopes) plus the final ``RunState``.

It is shadow-mode: no torch, no pipeline imports, no live training. The
clock and artifact ids are injected, so a fixture replays to byte-identical
events and state. Phase E parity against real smoke-run journal output is
the next slice; this one proves the shadow driver itself.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

from .events import EVENT_SCHEMA_VERSION, EventRecord
from .orchestrator import (
    OrchestratorError,
    RunEvent,
    RunPhase,
    RunState,
    RunStateMachine,
    TransitionKey,
)

__all__ = [
    "SHADOW_PHASES",
    "ShadowFixture",
    "ShadowIteration",
    "ShadowRun",
    "run_shadow",
]

SHADOW_PHASES: tuple[RunPhase, ...] = (
    RunPhase.COLLECT,
    RunPhase.COMMIT_DATA,
    RunPhase.OPTIMIZE,
    RunPhase.PUBLISH,
    RunPhase.EVALUATE,
    RunPhase.COMMIT_STATE,
)


def _text(name: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise OrchestratorError(f"{name} must be a non-empty string")
    return value


@dataclass(frozen=True, slots=True)
class ShadowIteration:
    """One recorded iteration: the game batch and synthetic artifacts."""

    games: int
    games_digest: str
    train_artifact: str | None = None
    checkpoint_artifact: str | None = None
    eval_payload: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if isinstance(self.games, bool) or not isinstance(self.games, int) or self.games < 0:
            raise OrchestratorError("games must be a non-negative integer")
        _text("games_digest", self.games_digest)
        for name in ("train_artifact", "checkpoint_artifact"):
            value = getattr(self, name)
            if value is not None:
                _text(name, value)
        if not isinstance(self.eval_payload, Mapping):
            raise OrchestratorError("eval_payload must be a JSON object")
        object.__setattr__(self, "eval_payload", dict(self.eval_payload))


@dataclass(frozen=True, slots=True)
class ShadowFixture:
    """A recorded run: per-iteration batches to replay through the machine."""

    run_id: str
    iterations: tuple[ShadowIteration, ...]

    def __post_init__(self) -> None:
        _text("run_id", self.run_id)
        object.__setattr__(self, "iterations", tuple(self.iterations))
        for item in self.iterations:
            if not isinstance(item, ShadowIteration):
                raise OrchestratorError("iterations must contain ShadowIteration records")

    def to_dict(self) -> dict[str, object]:
        return {
            "run_id": self.run_id,
            "iterations": [
                {
                    "games": item.games,
                    "games_digest": item.games_digest,
                    "train_artifact": item.train_artifact,
                    "checkpoint_artifact": item.checkpoint_artifact,
                    "eval": dict(item.eval_payload),
                }
                for item in self.iterations
            ],
        }

    @classmethod
    def from_dict(cls, data: object) -> ShadowFixture:
        if not isinstance(data, dict) or set(data) != {"run_id", "iterations"}:
            raise OrchestratorError("fixture must be an object with run_id and iterations")
        raw_iterations = data["iterations"]
        if not isinstance(raw_iterations, list):
            raise OrchestratorError("fixture iterations must be a list")
        iterations = []
        for raw in raw_iterations:
            if not isinstance(raw, dict) or set(raw) - {
                "games", "games_digest", "train_artifact", "checkpoint_artifact", "eval"
            }:
                raise OrchestratorError("invalid iteration fields")
            if "games" not in raw or "games_digest" not in raw:
                raise OrchestratorError("iteration needs games and games_digest")
            iterations.append(
                ShadowIteration(
                    games=raw["games"],
                    games_digest=raw["games_digest"],
                    train_artifact=raw.get("train_artifact"),
                    checkpoint_artifact=raw.get("checkpoint_artifact"),
                    eval_payload=raw.get("eval", {}),
                )
            )
        return cls(run_id=data["run_id"], iterations=tuple(iterations))


@dataclass(frozen=True, slots=True)
class ShadowRun:
    """The deterministic output of one shadow replay."""

    events: tuple[EventRecord, ...]
    state: RunState

    @property
    def phase_sequence(self) -> tuple[RunPhase, ...]:
        return tuple(record.key.phase for record in self.state.history)


def run_shadow(
    fixture: ShadowFixture,
    *,
    clock: Callable[[], int | float],
    max_iterations: int | None = None,
) -> ShadowRun:
    """Drive the orchestrator over ``fixture``; deterministic given ``clock``."""

    machine = RunStateMachine(max_iterations=max_iterations)
    state = machine.initial(fixture.run_id)
    events: list[EventRecord] = []
    seq = 1
    for iteration, batch in enumerate(fixture.iterations):
        if state.terminal:
            break
        for phase in SHADOW_PHASES:
            payload: dict[str, object] = {}
            artifact_id: str | None = None
            if phase is RunPhase.COLLECT:
                payload = {"games": batch.games, "games_digest": batch.games_digest}
            elif phase is RunPhase.OPTIMIZE:
                artifact_id = batch.train_artifact
            elif phase is RunPhase.PUBLISH:
                artifact_id = batch.checkpoint_artifact
            elif phase is RunPhase.EVALUATE:
                payload = dict(batch.eval_payload)
            event = RunEvent(
                key=TransitionKey(
                    run_id=fixture.run_id,
                    iteration=iteration,
                    attempt=0,
                    phase=phase,
                ),
                payload=payload,
                artifact_id=artifact_id,
            )
            state = machine.apply(state, event)
            events.append(
                EventRecord(
                    schema_version=EVENT_SCHEMA_VERSION,
                    run_id=fixture.run_id,
                    seq=seq,
                    kind=f"run.{event.action}",
                    ts=clock(),
                    payload=event.to_dict(),
                )
            )
            seq += 1
    return ShadowRun(events=tuple(events), state=state)