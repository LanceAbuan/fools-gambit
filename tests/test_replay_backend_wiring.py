"""Phase F slice F-3: replay backend selection + run-state RNG persistence."""
from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest
import torch

from training.pipeline import SMOKE_PROFILE, run_training
from training.regimes import create_run, get_regime
from training.replay_backend import EngineReplayBackend
from training.resume import load_latest_run_state, restore_run_state, save_run_state
from training.trainer import TrainingBuffer


def make_example(value: float, *, policy_size: int = 6):
    return {
        "board_tensor": [value, value + 0.5],
        "policy": [1.0 / policy_size] * policy_size,
        "value": value,
    }


def test_engine_replay_rng_roundtrip_through_run_state(tmp_path):
    paths = create_run(get_regime("scratch"), "rng-roundtrip", base_dir=tmp_path)
    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    backend = EngineReplayBackend(max_size=8, seed=5)
    backend.add(make_example(float(i)) for i in range(6))
    saved_rng = backend.rng_state()

    save_run_state(
        paths,
        iterations_completed=1,
        model=model,
        optimizer=optimizer,
        buffer=backend,
        play_rng=np.random.default_rng(0),
        steps=1,
        games_played=1,
        champion_tag=None,
        champion_elo=800.0,
        profile=SMOKE_PROFILE,
        replay_rng_state=saved_rng,
    )

    restored_backend = EngineReplayBackend(max_size=8, seed=999)
    model2 = torch.nn.Linear(2, 2)
    restore_run_state(
        load_latest_run_state(paths),
        model=model2,
        optimizer=torch.optim.Adam(model2.parameters(), lr=1e-3),
        buffer=restored_backend,
        play_rng=np.random.default_rng(1),
    )
    assert len(restored_backend) == len(backend)
    assert restored_backend.rng_state() == saved_rng
    restored_values = [item["value"] for item in restored_backend.buffer]
    assert restored_values == [float(i) for i in range(6)]
    actual = restored_backend.sample(4)
    assert actual is not None and actual[0].shape == (4, 2)


def test_engine_backend_ignores_missing_rng_state(tmp_path):
    """Old state files lack replay_rng_state; engine buffer keeps its seed."""
    paths = create_run(get_regime("scratch"), "legacy-state", base_dir=tmp_path)
    model = torch.nn.Linear(2, 2)
    legacy = TrainingBuffer(max_size=8)
    legacy.add(make_example(float(i)) for i in range(4))
    save_run_state(
        paths,
        iterations_completed=1,
        model=model,
        optimizer=torch.optim.Adam(model.parameters(), lr=1e-3),
        buffer=legacy,
        play_rng=np.random.default_rng(0),
        steps=1,
        games_played=1,
        champion_tag=None,
        champion_elo=800.0,
        profile=SMOKE_PROFILE,
    )

    restored_backend = EngineReplayBackend(max_size=8, seed=999)
    before = restored_backend.rng_state()
    model2 = torch.nn.Linear(2, 2)
    restore_run_state(
        load_latest_run_state(paths),
        model=model2,
        optimizer=torch.optim.Adam(model2.parameters(), lr=1e-3),
        buffer=restored_backend,
        play_rng=np.random.default_rng(1),
    )
    assert len(restored_backend) == 4
    assert restored_backend.rng_state() == before


def test_run_training_rejects_unknown_replay_backend():
    with pytest.raises(ValueError, match="replay_backend"):
        run_training(SMOKE_PROFILE, replay_backend="bogus")


def test_engine_backend_smoke_run_and_resume(tmp_path):
    runs = tmp_path / "runs"
    data = tmp_path / "data"
    first = run_training(
        SMOKE_PROFILE,
        run_id="engine-smoke",
        base_dir=runs,
        data_dir=data,
        replay_backend="engine",
    )
    assert len(first.checkpoints) == SMOKE_PROFILE.iterations
    paths = create_run(get_regime("scratch"), "engine-smoke", base_dir=runs)
    state = load_latest_run_state(paths)
    assert state["replay_rng_state"] is not None
    assert int(state["buffer_count"]) > 0

    resumed = run_training(
        replace(SMOKE_PROFILE, iterations=3),
        run_id="engine-smoke",
        base_dir=runs,
        data_dir=data,
        resume=True,
        replay_backend="engine",
    )
    assert len(resumed.checkpoints) == 1
    assert load_latest_run_state(paths)["iterations_completed"] == 3


def test_legacy_backend_remains_default(tmp_path):
    run_training(
        SMOKE_PROFILE,
        run_id="legacy-default",
        base_dir=tmp_path / "runs",
        data_dir=tmp_path / "data",
    )
    paths = create_run(get_regime("scratch"), "legacy-default", base_dir=tmp_path / "runs")
    state = load_latest_run_state(paths)
    assert state.get("replay_rng_state") is None

def test_resume_refuses_replay_backend_switch(tmp_path):
    """A run's replay stream is bound to its backend.

    Restoring an engine state into the legacy backend (or vice versa)
    silently drops or replaces the RNG stream; resume must refuse.
    """
    from dataclasses import replace

    from training.pipeline import SMOKE_PROFILE, run_training

    profile = replace(SMOKE_PROFILE, iterations=1)
    run_training(
        profile,
        run_id="backend-bind",
        base_dir=tmp_path / "runs",
        data_dir=tmp_path / "data",
        replay_backend="legacy",
    )
    with pytest.raises(ValueError, match="replay_backend"):
        run_training(
            profile,
            run_id="backend-bind",
            base_dir=tmp_path / "runs",
            data_dir=tmp_path / "data",
            resume=True,
            replay_backend="engine",
        )


def test_engine_run_records_backend_and_refuses_legacy_resume(tmp_path):
    """The reverse switch is refused too, and the backend is stamped in run.json."""
    profile = replace(SMOKE_PROFILE, iterations=1)
    run_training(
        profile,
        run_id="engine-bind",
        base_dir=tmp_path / "runs",
        data_dir=tmp_path / "data",
        replay_backend="engine",
    )
    meta_path = tmp_path / "runs" / "scratch" / "engine-bind" / "run.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["effective_profile"]["replay_backend"] == "engine"

    with pytest.raises(ValueError, match="replay_backend"):
        run_training(
            profile,
            run_id="engine-bind",
            base_dir=tmp_path / "runs",
            data_dir=tmp_path / "data",
            resume=True,
            replay_backend="legacy",
        )


def test_prebinding_engine_state_still_refuses_legacy_resume(tmp_path):
    """A pre-binding engine state (no key, but has RNG state) infers 'engine'."""
    profile = replace(SMOKE_PROFILE, iterations=1)
    run_training(
        profile,
        run_id="prebind-engine",
        base_dir=tmp_path / "runs",
        data_dir=tmp_path / "data",
        replay_backend="engine",
    )
    paths = create_run(get_regime("scratch"), "prebind-engine", base_dir=tmp_path / "runs")
    state_path = next(paths.state.glob("state-*.pt"))
    state = torch.load(state_path, map_location="cpu", weights_only=False)
    state.pop("replay_backend", None)
    assert state["replay_rng_state"] is not None
    torch.save(state, state_path)

    with pytest.raises(ValueError, match="replay_backend"):
        run_training(
            profile,
            run_id="prebind-engine",
            base_dir=tmp_path / "runs",
            data_dir=tmp_path / "data",
            resume=True,
            replay_backend="legacy",
        )
