"""CPU-only contract tests for the pure run orchestrator."""

from __future__ import annotations

import pytest

from training.engine.artifacts import ArtifactStore
from training.engine.events import EventLog, EventRecord, read_events
from training.engine.orchestrator import (
    IdempotencyError,
    OrchestratorError,
    RunEvent,
    RunPhase,
    RunState,
    RunStateMachine,
    TransitionError,
    TransitionKey,
    replay_event_records,
)


def key(phase: RunPhase, *, iteration: int = 0, attempt: int = 0, run_id: str = "run-1") -> TransitionKey:
    return TransitionKey(run_id=run_id, iteration=iteration, attempt=attempt, phase=phase)


def event(
    phase: RunPhase,
    *,
    iteration: int = 0,
    attempt: int = 0,
    run_id: str = "run-1",
    action: str = "complete",
    payload: dict[str, object] | None = None,
    artifact_id: str | None = None,
) -> RunEvent:
    return RunEvent(
        key=key(phase, iteration=iteration, attempt=attempt, run_id=run_id),
        action=action,
        payload=payload or {},
        artifact_id=artifact_id,
    )


def complete_iteration(machine: RunStateMachine, state: RunState, iteration: int = 0) -> RunState:
    for phase in (
        RunPhase.COLLECT,
        RunPhase.COMMIT_DATA,
        RunPhase.OPTIMIZE,
        RunPhase.PUBLISH,
        RunPhase.EVALUATE,
        RunPhase.COMMIT_STATE,
    ):
        state = machine.apply(state, event(phase, iteration=iteration))
    return state


def test_initial_state_is_collect_at_origin():
    state = RunStateMachine().initial("run-1")
    assert state.run_id == "run-1"
    assert state.phase is RunPhase.COLLECT
    assert state.iteration == 0
    assert state.attempt == 0
    assert state.terminal is False
    assert state.history == ()
    assert state.artifacts == ()


def test_full_iteration_advances_through_every_phase_and_increments_iteration():
    machine = RunStateMachine()
    state = complete_iteration(machine, machine.initial("run-1"))
    assert state.phase is RunPhase.COLLECT
    assert state.iteration == 1
    assert state.attempt == 0
    assert [record.from_phase for record in state.history] == [
        RunPhase.COLLECT,
        RunPhase.COMMIT_DATA,
        RunPhase.OPTIMIZE,
        RunPhase.PUBLISH,
        RunPhase.EVALUATE,
        RunPhase.COMMIT_STATE,
    ]
    assert [record.to_phase for record in state.history] == [
        RunPhase.COMMIT_DATA,
        RunPhase.OPTIMIZE,
        RunPhase.PUBLISH,
        RunPhase.EVALUATE,
        RunPhase.COMMIT_STATE,
        RunPhase.COLLECT,
    ]


def test_max_iterations_completes_run():
    machine = RunStateMachine(max_iterations=1)
    state = complete_iteration(machine, machine.initial("run-1"))
    assert state.phase is RunPhase.COMPLETED
    assert state.iteration == 0
    assert state.terminal is True


def test_transition_is_idempotent_and_replay_skips_duplicates():
    machine = RunStateMachine()
    first = event(RunPhase.COLLECT, payload={"games": 4})
    state = machine.apply(machine.initial("run-1"), first)
    assert machine.apply(state, first) is state
    replayed = machine.replay("run-1", [first, first])
    assert replayed == state


def test_reusing_key_with_different_content_is_rejected():
    machine = RunStateMachine()
    original = event(RunPhase.COLLECT, payload={"games": 4})
    state = machine.apply(machine.initial("run-1"), original)
    conflict = event(RunPhase.COLLECT, payload={"games": 5})
    with pytest.raises(IdempotencyError, match="different content"):
        machine.apply(state, conflict)


def test_out_of_order_and_wrong_run_events_are_rejected():
    machine = RunStateMachine()
    state = machine.initial("run-1")
    with pytest.raises(TransitionError, match="current phase"):
        machine.apply(state, event(RunPhase.OPTIMIZE))
    with pytest.raises(OrchestratorError, match="different run"):
        machine.apply(state, event(RunPhase.COLLECT, run_id="run-2"))


def test_retry_increments_attempt_and_requires_new_attempt_to_advance():
    machine = RunStateMachine()
    state = machine.apply(machine.initial("run-1"), event(RunPhase.COLLECT, action="retry"))
    assert state.phase is RunPhase.COLLECT
    assert state.attempt == 1
    with pytest.raises(IdempotencyError):
        machine.apply(state, event(RunPhase.COLLECT, attempt=0))
    state = machine.apply(state, event(RunPhase.COLLECT, attempt=1))
    assert state.phase is RunPhase.COMMIT_DATA
    assert state.attempt == 1


def test_fail_is_terminal_and_idempotent():
    machine = RunStateMachine()
    failed = event(RunPhase.COLLECT, action="fail", payload={"error": "boom"})
    state = machine.apply(machine.initial("run-1"), failed)
    assert state.phase is RunPhase.FAILED
    assert state.terminal is True
    assert machine.apply(state, failed) is state
    with pytest.raises(IdempotencyError):
        machine.apply(state, event(RunPhase.COLLECT))
    with pytest.raises(TransitionError, match="already failed"):
        machine.apply(state, event(RunPhase.COMMIT_DATA))


def test_artifact_binding_uses_payload_name_and_survives_replay():
    machine = RunStateMachine()
    artifact_id = "a" * 64
    published = event(
        RunPhase.PUBLISH,
        payload={"artifact_name": "candidate-model", "weight_version": 7},
        artifact_id=artifact_id,
    )
    state = machine.apply(machine.initial("run-1"), event(RunPhase.COLLECT))
    state = machine.apply(state, event(RunPhase.COMMIT_DATA))
    state = machine.apply(state, event(RunPhase.OPTIMIZE))
    state = machine.apply(state, published)
    assert state.artifact_for("candidate-model") == artifact_id
    assert state.artifact_for("missing") is None
    assert state.history[-1].artifact_id == artifact_id


def test_state_round_trip_is_lossless():
    machine = RunStateMachine()
    state = complete_iteration(machine, machine.initial("run-1"))
    restored = RunState.from_dict(state.to_dict())
    assert restored == state


def test_event_record_round_trip_and_log_replay(tmp_path):
    path = tmp_path / "events.jsonl"
    events = [
        event(RunPhase.COLLECT, payload={"games": 2}),
        event(RunPhase.COMMIT_DATA),
        event(RunPhase.OPTIMIZE),
    ]
    with EventLog(path, "run-1", clock=lambda: 10.0) as log:
        for item in events:
            log.append(f"run.{item.action}", item.to_dict())
        log.append("unrelated", {"ignored": True})

    records = list(read_events(path))
    assert RunEvent.from_event_record(records[0]) == events[0]
    state = replay_event_records("run-1", records)
    assert state.phase is RunPhase.PUBLISH
    assert state.iteration == 0
    assert len(state.history) == 3


def test_synthetic_artifact_fixture_binds_to_state(tmp_path):
    store = ArtifactStore(tmp_path / "artifacts")
    manifest = store.write({"weights.bin": b"tiny"}, kind="model", clock=lambda: 1.0)
    machine = RunStateMachine()
    state = machine.initial("run-1")
    for phase in (RunPhase.COLLECT, RunPhase.COMMIT_DATA, RunPhase.OPTIMIZE):
        state = machine.apply(state, event(phase))
    state = machine.apply(
        state,
        event(
            RunPhase.PUBLISH,
            payload={"artifact_name": "candidate"},
            artifact_id=manifest.artifact_id,
        ),
    )
    assert state.artifact_for("candidate") == manifest.artifact_id
    assert store.verify(manifest) is True


def test_replay_accepts_generator_and_ignores_non_run_records():
    events = [event(RunPhase.COLLECT), event(RunPhase.COMMIT_DATA)]
    state = RunStateMachine().replay("run-1", (item for item in events))
    assert state.phase is RunPhase.OPTIMIZE
    records = [
        EventRecord("1", "run-1", 1, "other", 0.0, {}),
        events[0].to_event_record(2, 1.0),
        events[1].to_event_record(3, 2.0),
    ]
    assert replay_event_records("run-1", records).phase is RunPhase.OPTIMIZE


def test_event_from_dict_defaults_optional_fields():
    event = RunEvent.from_dict({"key": key("collect").to_dict()})
    assert event.action == "complete"
    assert event.payload_dict == {}
    assert event.artifact_id is None


def test_schema_version_survives_transitions():
    machine = RunStateMachine()
    state = RunState(run_id="run-1", schema_version=7)
    state = machine.apply(state, event(RunPhase.COLLECT))
    assert state.schema_version == 7
    assert RunState.from_dict(state.to_dict()).schema_version == 7


def test_transition_alias_matches_apply():
    machine = RunStateMachine()
    state = machine.initial("run-1")
    request = event(RunPhase.COLLECT)
    assert machine.transition(state, request) == machine.apply(state, request)


def test_non_string_artifact_name_is_rejected():
    machine = RunStateMachine()
    state = machine.initial("run-1")
    for phase in (RunPhase.COLLECT, RunPhase.COMMIT_DATA, RunPhase.OPTIMIZE):
        state = machine.apply(state, event(phase))
    with pytest.raises(OrchestratorError):
        machine.apply(
            state,
            event(RunPhase.PUBLISH, payload={"artifact_name": 7}, artifact_id="a" * 64),
        )


def test_invalid_events_and_state_are_rejected():
    with pytest.raises(OrchestratorError):
        RunStateMachine(max_iterations=0)
    with pytest.raises(OrchestratorError):
        RunEvent(key("collect"), payload=[])
    with pytest.raises(OrchestratorError):
        RunEvent(key("collect"), action="unknown")
    with pytest.raises(OrchestratorError):
        TransitionKey("run", -1, 0, RunPhase.COLLECT)
    with pytest.raises(OrchestratorError):
        TransitionKey("run", 0, 0, "not-a-phase")

def test_replay_matches_repeated_apply_over_long_chain():
    machine = RunStateMachine(max_iterations=25)
    phases = (
        RunPhase.COLLECT,
        RunPhase.COMMIT_DATA,
        RunPhase.OPTIMIZE,
        RunPhase.PUBLISH,
        RunPhase.EVALUATE,
        RunPhase.COMMIT_STATE,
    )
    events = []
    for iteration in range(25):
        for phase in phases:
            publish = phase is RunPhase.PUBLISH
            events.append(
                event(
                    phase,
                    iteration=iteration,
                    payload={"artifact_name": f"art-{iteration}"} if publish else None,
                    artifact_id=f"{iteration:064x}" if publish else None,
                )
            )
    # Duplicate delivery of the last event must be an idempotent no-op.
    events.append(events[-1])

    state = machine.initial("run-1")
    for item in events:
        state = machine.apply(state, item)
    replayed = machine.replay("run-1", events)

    assert replayed.to_dict() == state.to_dict()
    assert len(replayed.history) == 150
    assert replayed.artifact_for("art-24") == f"{24:064x}"
