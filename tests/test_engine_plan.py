"""CPU-only tests for opt-in run planning (Phase F, slice F-1)."""
from __future__ import annotations

import json

import pytest

from training.engine.orchestrator import OrchestratorError, RunPhase
from training.engine.plan import RunPlan, build_fixture
from training.engine.shadow import SHADOW_PHASES, run_shadow


def test_plan_roundtrip_and_validation():
    plan = RunPlan(run_id="plan-1", iterations=3, games_per_iteration=4, seed=7)
    assert RunPlan.from_dict(json.loads(json.dumps(plan.to_dict()))) == plan
    assert plan.digest.startswith("sha256:")
    with pytest.raises(OrchestratorError):
        RunPlan(run_id="", iterations=1, games_per_iteration=1, seed=0)
    with pytest.raises(OrchestratorError):
        RunPlan(run_id="x", iterations=0, games_per_iteration=1, seed=0)
    with pytest.raises(OrchestratorError):
        RunPlan(run_id="x", iterations=1, games_per_iteration=-1, seed=0)
    with pytest.raises(OrchestratorError):
        RunPlan(run_id="x", iterations=True, games_per_iteration=1, seed=0)
    with pytest.raises(OrchestratorError):
        RunPlan.from_dict({"run_id": "x", "iterations": 1})


def test_fixture_is_deterministic():
    plan = RunPlan(run_id="plan-1", iterations=2, games_per_iteration=3, seed=7)
    first = build_fixture(plan)
    second = build_fixture(plan)
    assert first == second
    assert first.to_dict() == second.to_dict()
    assert len(first.iterations) == 2
    assert all(item.games == 3 for item in first.iterations)
    assert all(item.games_digest.startswith("sha256:") for item in first.iterations)
    assert first.iterations[0].games_digest != first.iterations[1].games_digest


def test_fixture_changes_with_seed_and_run_id():
    base = RunPlan(run_id="plan-1", iterations=1, games_per_iteration=2, seed=7)
    other_seed = RunPlan(run_id="plan-1", iterations=1, games_per_iteration=2, seed=8)
    other_run = RunPlan(run_id="plan-2", iterations=1, games_per_iteration=2, seed=7)
    assert build_fixture(base) != build_fixture(other_seed)
    assert build_fixture(base) != build_fixture(other_run)


def test_plan_fixture_replays_to_completion():
    plan = RunPlan(run_id="plan-1", iterations=3, games_per_iteration=2, seed=1)
    fixture = build_fixture(plan)
    run = run_shadow(fixture, clock=lambda: 0.0, max_iterations=plan.iterations)
    assert run.state.phase is RunPhase.COMPLETED
    assert run.phase_sequence == SHADOW_PHASES * plan.iterations
    assert run.state.artifact_for("0:publish") == fixture.iterations[0].checkpoint_artifact
    assert run.state.artifact_for("2:optimize") == fixture.iterations[2].train_artifact
    assert len(run.events) == 18


def test_fixture_json_serializable():
    plan = RunPlan(run_id="plan-1", iterations=2, games_per_iteration=1, seed=0)
    fixture = build_fixture(plan)
    json.dumps({"plan": plan.to_dict(), "fixture": fixture.to_dict()}, sort_keys=True)