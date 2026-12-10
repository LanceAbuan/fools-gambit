"""Pure, event-sourced run orchestration contracts (CPU-only).

The coordinator is a small state machine over the phases identified in the
training-engine redesign:

``COLLECT -> COMMIT_DATA -> OPTIMIZE -> PUBLISH -> EVALUATE -> COMMIT_STATE``

Transitions are idempotent and keyed by ``(run_id, iteration, attempt, phase)``.
Replaying the same event twice is a no-op; reusing a key with different content
is an error. The module has no NumPy, PyTorch, filesystem, or live-pipeline
dependency. Event-log and artifact fixtures are exercised in tests.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from types import MappingProxyType
from typing import Literal

from .events import EVENT_SCHEMA_VERSION, EventRecord

ORCHESTRATOR_SCHEMA_VERSION = 1
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class OrchestratorError(ValueError):
    """Base class for orchestration contract errors."""


class TransitionError(OrchestratorError):
    """Raised when an event is not valid for the current run state."""


class IdempotencyError(OrchestratorError):
    """Raised when a transition key is reused with different content."""


class RunPhase(StrEnum):
    COLLECT = "collect"
    COMMIT_DATA = "commit_data"
    OPTIMIZE = "optimize"
    PUBLISH = "publish"
    EVALUATE = "evaluate"
    COMMIT_STATE = "commit_state"
    COMPLETED = "completed"
    FAILED = "failed"


_NEXT_PHASE = {
    RunPhase.COLLECT: RunPhase.COMMIT_DATA,
    RunPhase.COMMIT_DATA: RunPhase.OPTIMIZE,
    RunPhase.OPTIMIZE: RunPhase.PUBLISH,
    RunPhase.PUBLISH: RunPhase.EVALUATE,
    RunPhase.EVALUATE: RunPhase.COMMIT_STATE,
}
_TERMINAL = frozenset({RunPhase.COMPLETED, RunPhase.FAILED})
_ACTION = frozenset({"complete", "retry", "fail"})


def _require(condition: bool, message: str, error: type[Exception] = OrchestratorError) -> None:
    if not condition:
        raise error(message)


def _text(name: str, value: object) -> str:
    _require(isinstance(value, str) and bool(value.strip()), f"{name} must be a non-empty string")
    return value


def _canonical_json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _hash(payload: object) -> str:
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def _json_copy(value: object) -> object:
    try:
        return json.loads(_canonical_json(value))
    except (TypeError, ValueError, RecursionError) as exc:
        raise OrchestratorError(f"payload is not JSON-serializable: {exc}") from exc


def _phase(value: object) -> RunPhase:
    try:
        return RunPhase(value)
    except (TypeError, ValueError) as exc:
        raise OrchestratorError(f"invalid run phase: {value!r}") from exc


@dataclass(frozen=True, slots=True)
class TransitionKey:
    """Identity of one attempted phase transition."""

    run_id: str
    iteration: int
    attempt: int
    phase: RunPhase

    def __post_init__(self) -> None:
        _text("run_id", self.run_id)
        for name in ("iteration", "attempt"):
            value = getattr(self, name)
            _require(
                isinstance(value, int) and not isinstance(value, bool) and value >= 0,
                f"{name} must be a non-negative integer",
            )
        object.__setattr__(self, "phase", _phase(self.phase))

    def to_dict(self) -> dict[str, object]:
        return {
            "run_id": self.run_id,
            "iteration": self.iteration,
            "attempt": self.attempt,
            "phase": self.phase.value,
        }

    @classmethod
    def from_dict(cls, data: object) -> TransitionKey:
        _require(isinstance(data, dict), "transition key must be an object")
        required = {"run_id", "iteration", "attempt", "phase"}
        _require(set(data) == required, f"transition key fields must be {sorted(required)}")
        return cls(
            run_id=data["run_id"],
            iteration=data["iteration"],
            attempt=data["attempt"],
            phase=_phase(data["phase"]),
        )


@dataclass(frozen=True, slots=True)
class RunEvent:
    """One transition request, with an idempotency key and JSON payload."""

    key: TransitionKey
    action: Literal["complete", "retry", "fail"] = "complete"
    payload: object = field(default_factory=dict)
    artifact_id: str | None = None

    def __post_init__(self) -> None:
        _require(isinstance(self.key, TransitionKey), "key must be a TransitionKey")
        _require(
            isinstance(self.action, str) and self.action in _ACTION,
            "action must be complete, retry, or fail",
        )
        _require(isinstance(self.payload, Mapping), "payload must be a JSON object")
        copied = _json_copy(dict(self.payload))
        _require(isinstance(copied, dict), "payload must be a JSON object")
        object.__setattr__(self, "payload", MappingProxyType(copied))
        if self.artifact_id is not None:
            _text("artifact_id", self.artifact_id)

    @property
    def fingerprint(self) -> str:
        return _hash(
            {
                "key": self.key.to_dict(),
                "action": self.action,
                "payload": dict(self.payload),
                "artifact_id": self.artifact_id,
            }
        )

    @property
    def event_id(self) -> str:
        return self.fingerprint

    @property
    def payload_dict(self) -> dict[str, object]:
        return dict(self.payload)

    def to_dict(self) -> dict[str, object]:
        return {
            "key": self.key.to_dict(),
            "action": self.action,
            "payload": dict(self.payload),
            "artifact_id": self.artifact_id,
        }

    @classmethod
    def from_dict(cls, data: object) -> RunEvent:
        _require(isinstance(data, dict), "run event must be an object")
        required = {"key"}
        optional = required | {"action", "payload", "artifact_id"}
        _require(required <= set(data) <= optional, "invalid run event fields")
        return cls(
            key=TransitionKey.from_dict(data["key"]),
            action=data.get("action", "complete"),
            payload=data.get("payload", {}),
            artifact_id=data.get("artifact_id"),
        )

    def to_event_record(self, seq: int, ts: float) -> EventRecord:
        return EventRecord(
            schema_version=EVENT_SCHEMA_VERSION,
            run_id=self.key.run_id,
            seq=seq,
            kind=f"run.{self.action}",
            ts=ts,
            payload=self.to_dict(),
        )

    @classmethod
    def from_event_record(cls, record: EventRecord) -> RunEvent:
        _require(isinstance(record, EventRecord), "record must be an EventRecord")
        _require(record.kind in {f"run.{action}" for action in _ACTION}, "not a run event")
        event = cls.from_dict(record.payload)
        _require(event.key.run_id == record.run_id, "event run_id does not match record")
        _require(record.kind == f"run.{event.action}", "event action does not match record kind")
        return event


@dataclass(frozen=True, slots=True)
class ArtifactBinding:
    name: str
    artifact_id: str

    def __post_init__(self) -> None:
        _text("name", self.name)
        _text("artifact_id", self.artifact_id)

    def to_dict(self) -> dict[str, str]:
        return {"name": self.name, "artifact_id": self.artifact_id}

    @classmethod
    def from_dict(cls, data: object) -> ArtifactBinding:
        _require(isinstance(data, dict), "artifact binding must be an object")
        _require(set(data) == {"name", "artifact_id"}, "invalid artifact binding fields")
        return cls(name=data["name"], artifact_id=data["artifact_id"])


@dataclass(frozen=True, slots=True)
class AppliedTransition:
    key: TransitionKey
    fingerprint: str

    def __post_init__(self) -> None:
        _require(isinstance(self.key, TransitionKey), "key must be a TransitionKey")
        _require(
            isinstance(self.fingerprint, str) and _SHA256_RE.fullmatch(self.fingerprint) is not None,
            "fingerprint must be a SHA-256 hex digest",
        )

    def to_dict(self) -> dict[str, object]:
        return {"key": self.key.to_dict(), "fingerprint": self.fingerprint}

    @classmethod
    def from_dict(cls, data: object) -> AppliedTransition:
        _require(isinstance(data, dict), "applied transition must be an object")
        _require(set(data) == {"key", "fingerprint"}, "invalid applied transition fields")
        return cls(key=TransitionKey.from_dict(data["key"]), fingerprint=data["fingerprint"])


@dataclass(frozen=True, slots=True)
class TransitionRecord:
    key: TransitionKey
    action: str
    event_id: str
    from_phase: RunPhase
    to_phase: RunPhase
    payload: object = field(default_factory=dict)
    artifact_id: str | None = None

    def __post_init__(self) -> None:
        _require(isinstance(self.key, TransitionKey), "key must be a TransitionKey")
        _require(isinstance(self.action, str) and self.action in _ACTION, "invalid action")
        _require(
            isinstance(self.event_id, str) and _SHA256_RE.fullmatch(self.event_id) is not None,
            "event_id must be a SHA-256 hex digest",
        )
        object.__setattr__(self, "from_phase", _phase(self.from_phase))
        object.__setattr__(self, "to_phase", _phase(self.to_phase))
        _require(isinstance(self.payload, Mapping), "payload must be a JSON object")
        copied = _json_copy(dict(self.payload))
        _require(isinstance(copied, dict), "payload must be a JSON object")
        object.__setattr__(self, "payload", MappingProxyType(copied))
        if self.artifact_id is not None:
            _text("artifact_id", self.artifact_id)

    def to_dict(self) -> dict[str, object]:
        return {
            "key": self.key.to_dict(),
            "action": self.action,
            "event_id": self.event_id,
            "from_phase": self.from_phase.value,
            "to_phase": self.to_phase.value,
            "payload": dict(self.payload),
            "artifact_id": self.artifact_id,
        }

    @classmethod
    def from_dict(cls, data: object) -> TransitionRecord:
        _require(isinstance(data, dict), "transition record must be an object")
        required = {"key", "action", "event_id", "from_phase", "to_phase", "payload", "artifact_id"}
        _require(set(data) == required, "invalid transition record fields")
        return cls(
            key=TransitionKey.from_dict(data["key"]),
            action=data["action"],
            event_id=data["event_id"],
            from_phase=_phase(data["from_phase"]),
            to_phase=_phase(data["to_phase"]),
            payload=data["payload"],
            artifact_id=data["artifact_id"],
        )


@dataclass(frozen=True, slots=True)
class RunState:
    """Immutable state reconstructed by replaying transition events."""

    run_id: str
    iteration: int = 0
    attempt: int = 0
    phase: RunPhase = RunPhase.COLLECT
    applied: tuple[AppliedTransition, ...] = ()
    artifacts: tuple[ArtifactBinding, ...] = ()
    history: tuple[TransitionRecord, ...] = ()
    schema_version: int = ORCHESTRATOR_SCHEMA_VERSION

    def __post_init__(self) -> None:
        _text("run_id", self.run_id)
        _require(
            isinstance(self.schema_version, int)
            and not isinstance(self.schema_version, bool)
            and self.schema_version >= 1,
            "schema_version must be a positive integer",
        )
        for name in ("iteration", "attempt"):
            value = getattr(self, name)
            _require(
                isinstance(value, int) and not isinstance(value, bool) and value >= 0,
                f"{name} must be a non-negative integer",
            )
        object.__setattr__(self, "phase", _phase(self.phase))
        object.__setattr__(self, "applied", tuple(self.applied))
        object.__setattr__(self, "artifacts", tuple(self.artifacts))
        object.__setattr__(self, "history", tuple(self.history))
        for item in self.applied:
            _require(isinstance(item, AppliedTransition), "invalid applied transition")
        for item in self.artifacts:
            _require(isinstance(item, ArtifactBinding), "invalid artifact binding")
        for item in self.history:
            _require(isinstance(item, TransitionRecord), "invalid transition record")
        for item in self.applied:
            _require(item.key.run_id == self.run_id, "applied transition belongs to another run")
        for item in self.history:
            _require(item.key.run_id == self.run_id, "history belongs to another run")
        keys = [item.key for item in self.applied]
        _require(len(keys) == len(set(keys)), "duplicate applied transition keys")

    @property
    def terminal(self) -> bool:
        return self.phase in _TERMINAL

    def artifact_for(self, name: str) -> str | None:
        for binding in reversed(self.artifacts):
            if binding.name == name:
                return binding.artifact_id
        return None

    def to_dict(self) -> dict[str, object]:
        return {
            "run_id": self.run_id,
            "iteration": self.iteration,
            "attempt": self.attempt,
            "phase": self.phase.value,
            "applied": [item.to_dict() for item in self.applied],
            "artifacts": [item.to_dict() for item in self.artifacts],
            "history": [item.to_dict() for item in self.history],
            "schema_version": self.schema_version,
        }

    @classmethod
    def from_dict(cls, data: object) -> RunState:
        _require(isinstance(data, dict), "run state must be an object")
        required = {"run_id", "iteration", "attempt", "phase", "applied", "artifacts", "history"}
        optional = required | {"schema_version"}
        _require(required <= set(data) <= optional, "invalid run state fields")
        return cls(
            run_id=data["run_id"],
            iteration=data["iteration"],
            attempt=data["attempt"],
            phase=_phase(data["phase"]),
            applied=tuple(AppliedTransition.from_dict(item) for item in data["applied"]),
            artifacts=tuple(ArtifactBinding.from_dict(item) for item in data["artifacts"]),
            history=tuple(TransitionRecord.from_dict(item) for item in data["history"]),
            schema_version=data.get("schema_version", ORCHESTRATOR_SCHEMA_VERSION),
        )


class RunStateMachine:
    """Pure transition function for one run."""

    def __init__(self, max_iterations: int | None = None) -> None:
        if max_iterations is not None:
            _require(
                isinstance(max_iterations, int)
                and not isinstance(max_iterations, bool)
                and max_iterations >= 1,
                "max_iterations must be a positive integer or None",
            )
        self.max_iterations = max_iterations

    def initial(self, run_id: str) -> RunState:
        return RunState(run_id=run_id)

    def apply(self, state: RunState, event: RunEvent) -> RunState:
        _require(isinstance(state, RunState), "state must be a RunState")
        _require(isinstance(event, RunEvent), "event must be a RunEvent")
        _require(event.key.run_id == state.run_id, "event belongs to a different run")

        for applied in state.applied:
            if applied.key == event.key:
                if applied.fingerprint == event.fingerprint:
                    return state
                raise IdempotencyError("transition key reused with different content")

        _require(not state.terminal, f"run is already {state.phase.value}", TransitionError)
        _require(
            event.key.iteration == state.iteration
            and event.key.attempt == state.attempt
            and event.key.phase == state.phase,
            "event is not valid for the current phase/iteration/attempt",
            TransitionError,
        )

        from_phase = state.phase
        to_phase, iteration, attempt = self._advance(
            from_phase, state.iteration, state.attempt, event.action
        )

        record = TransitionRecord(
            key=event.key,
            action=event.action,
            event_id=event.event_id,
            from_phase=from_phase,
            to_phase=to_phase,
            payload=event.payload,
            artifact_id=event.artifact_id,
        )
        applied = (*state.applied, AppliedTransition(event.key, event.fingerprint))
        history = (*state.history, record)
        artifacts = state.artifacts
        if event.artifact_id is not None:
            if "artifact_name" in event.payload:
                name = event.payload["artifact_name"]
                _text("artifact_name", name)
            else:
                name = f"{event.key.iteration}:{event.key.phase.value}"
            artifacts = tuple(binding for binding in artifacts if binding.name != name)
            artifacts = (*artifacts, ArtifactBinding(name=name, artifact_id=event.artifact_id))
        return RunState(
            run_id=state.run_id,
            iteration=iteration,
            attempt=attempt,
            phase=to_phase,
            applied=applied,
            artifacts=artifacts,
            history=history,
            schema_version=state.schema_version,
        )

    def _advance(
        self,
        phase: RunPhase,
        iteration: int,
        attempt: int,
        action: str,
    ) -> tuple[RunPhase, int, int]:
        """Pure phase/iteration/attempt transition (shared by apply/replay)."""

        if action == "retry":
            return phase, iteration, attempt + 1
        if action == "fail":
            return RunPhase.FAILED, iteration, attempt
        if phase is RunPhase.COMMIT_STATE:
            if self.max_iterations is not None and iteration + 1 >= self.max_iterations:
                return RunPhase.COMPLETED, iteration, attempt
            return RunPhase.COLLECT, iteration + 1, 0
        return _NEXT_PHASE[phase], iteration, attempt

    def transition(self, state: RunState, event: RunEvent) -> RunState:
        """Alias for :meth:`apply`, for callers that prefer transition language."""

        return self.apply(state, event)

    def replay(self, run_id: str, events: Iterable[RunEvent | EventRecord] | None) -> RunState:
        """Replay events to the final state.

        Uses a mutable accumulator instead of constructing (and fully
        re-validating) a RunState per event, which made replay quadratic in
        the event count. The returned state is identical to repeated
        :meth:`apply` calls; a single RunState validation runs at the end.
        """

        state = self.initial(run_id)
        if events is None:
            return state
        _require(isinstance(events, Iterable), "events must be iterable")

        phase = state.phase
        iteration = state.iteration
        attempt = state.attempt
        applied: dict[TransitionKey, str] = {}
        applied_order: list[AppliedTransition] = []
        artifacts: list[ArtifactBinding] = list(state.artifacts)
        history: list[TransitionRecord] = []

        for event in events:
            if isinstance(event, EventRecord):
                event = RunEvent.from_event_record(event)
            _require(isinstance(event, RunEvent), "event must be a RunEvent")
            _require(event.key.run_id == run_id, "event belongs to a different run")

            known = applied.get(event.key)
            if known is not None:
                if known == event.fingerprint:
                    continue
                raise IdempotencyError("transition key reused with different content")

            _require(phase not in _TERMINAL, f"run is already {phase.value}", TransitionError)
            _require(
                event.key.iteration == iteration
                and event.key.attempt == attempt
                and event.key.phase == phase,
                "event is not valid for the current phase/iteration/attempt",
                TransitionError,
            )

            from_phase = phase
            phase, iteration, attempt = self._advance(
                phase, iteration, attempt, event.action
            )
            history.append(
                TransitionRecord(
                    key=event.key,
                    action=event.action,
                    event_id=event.event_id,
                    from_phase=from_phase,
                    to_phase=phase,
                    payload=event.payload,
                    artifact_id=event.artifact_id,
                )
            )
            applied[event.key] = event.fingerprint
            applied_order.append(AppliedTransition(event.key, event.fingerprint))

            if event.artifact_id is not None:
                if "artifact_name" in event.payload:
                    name = event.payload["artifact_name"]
                    _text("artifact_name", name)
                else:
                    name = f"{event.key.iteration}:{event.key.phase.value}"
                artifacts = [binding for binding in artifacts if binding.name != name]
                artifacts.append(
                    ArtifactBinding(name=name, artifact_id=event.artifact_id)
                )

        return RunState(
            run_id=run_id,
            iteration=iteration,
            attempt=attempt,
            phase=phase,
            applied=tuple(applied_order),
            artifacts=tuple(artifacts),
            history=tuple(history),
            schema_version=state.schema_version,
        )


def replay_event_records(
    run_id: str, records: Iterable[EventRecord], *, max_iterations: int | None = None
) -> RunState:
    """Replay EventRecord envelopes, ignoring non-run records."""

    _require(isinstance(records, Iterable), "records must be iterable")
    events = [
        RunEvent.from_event_record(record)
        for record in records
        if isinstance(record, EventRecord) and record.kind in {f"run.{action}" for action in _ACTION}
    ]
    return RunStateMachine(max_iterations=max_iterations).replay(run_id, events)