"""CPU-only tests for shadow-mode orchestration (plan Phase E).

The shadow runner replays a recorded batch fixture through the engine
state machine; tests pin the phase sequence, deterministic event stream,
idempotent replay, and artifact bindings. No torch, no pipeline.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from training.engine.events import read_events
from training.engine.orchestrator import (
    OrchestratorError,
    RunEvent,
    RunPhase,
    RunStateMachine,
    replay_event_records,
)
from training.engine.shadow import (
    SHADOW_PHASES,
    ShadowFixture,
    ShadowIteration,
    run_shadow,
)

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "shadow_batch.json"


def load_fixture() -> ShadowFixture:
    return ShadowFixture.from_dict(json.loads(FIXTURE_PATH.read_text(encoding="utf-8")))


def clock():
    ticks = iter(range(1000, 5000))
    return lambda: next(ticks)


def test_fixture_roundtrip():
    fixture = load_fixture()
    assert fixture.run_id == "shadow-fixture-1"
    assert len(fixture.iterations) == 2
    assert ShadowFixture.from_dict(json.loads(json.dumps(fixture.to_dict()))) == fixture
    assert fixture.to_dict()["iterations"][0]["eval"] == {"policy_ce": 1.5, "eval_n": 16}


def test_shadow_phase_sequence_and_completion():
    fixture = load_fixture()
    run = run_shadow(fixture, clock=clock(), max_iterations=2)
    assert run.phase_sequence == SHADOW_PHASES * 2
    assert run.state.phase is RunPhase.COMPLETED
    assert run.state.terminal is True
    assert run.state.iteration == 1
    assert len(run.events) == 12
    assert [event.seq for event in run.events] == list(range(1, 13))


def test_shadow_is_deterministic_with_injected_clock():
    fixture = load_fixture()
    first = run_shadow(fixture, clock=clock(), max_iterations=2)
    second = run_shadow(fixture, clock=clock(), max_iterations=2)
    assert [event.to_dict() for event in first.events] == [event.to_dict() for event in second.events]
    assert first.state.to_dict() == second.state.to_dict()
    assert [event.ts for event in first.events] == list(range(1000, 1012))


def test_shadow_replay_matches_direct_run():
    fixture = load_fixture()
    direct = run_shadow(fixture, clock=clock(), max_iterations=2)
    replayed = replay_event_records(
        fixture.run_id, list(direct.events), max_iterations=2
    )
    assert replayed.to_dict() == direct.state.to_dict()


def test_shadow_events_are_idempotent_on_reapply():
    fixture = load_fixture()
    run = run_shadow(fixture, clock=clock(), max_iterations=2)
    machine = RunStateMachine(max_iterations=2)
    state = machine.initial(fixture.run_id)
    events = [RunEvent.from_dict(event.payload) for event in run.events]
    for event in events:
        state = machine.apply(state, event)
    for event in events:  # exact replay must be a no-op
        state = machine.apply(state, event)
    assert state.to_dict() == run.state.to_dict()


def test_shadow_binds_synthetic_artifacts():
    fixture = load_fixture()
    run = run_shadow(fixture, clock=clock(), max_iterations=2)
    assert run.state.artifact_for("0:optimize") == f"sha256:{'b' * 64}"
    assert run.state.artifact_for("0:publish") == f"sha256:{'c' * 64}"
    assert run.state.artifact_for("1:optimize") is None
    assert run.state.artifact_for("1:publish") == f"sha256:{'e' * 64}"


def test_shadow_without_max_iterations_stops_at_fixture_end():
    fixture = load_fixture()
    run = run_shadow(fixture, clock=clock())
    assert run.state.phase is RunPhase.COLLECT
    assert run.state.iteration == 2
    assert len(run.events) == 12


def test_fixture_validation_rejects_bad_input():
    with pytest.raises(OrchestratorError):
        ShadowFixture.from_dict({"run_id": "x"})
    with pytest.raises(OrchestratorError):
        ShadowFixture.from_dict({"run_id": "x", "iterations": [{"games": 1}]})
    with pytest.raises(OrchestratorError):
        ShadowFixture.from_dict(
            {"run_id": "x", "iterations": [{"games": -1, "games_digest": "d"}]}
        )
    with pytest.raises(OrchestratorError):
        ShadowIteration(games=1, games_digest="d", eval_payload=[1, 2])


def test_fixture_events_read_back_through_event_log(tmp_path):
    fixture = load_fixture()
    run = run_shadow(fixture, clock=clock(), max_iterations=2)
    log_path = tmp_path / "shadow.jsonl"
    log_path.write_text(
        "".join(json.dumps(event.to_dict()) + "\n" for event in run.events),
        encoding="utf-8",
    )
    records = list(read_events(log_path))
    assert [record.seq for record in records] == list(range(1, 13))
    assert records[0].kind == "run.complete"
    assert records[0].payload["key"]["phase"] == "collect"