"""Audit F-2 regression tests: compact state files + newest-2 pruning.

The old save_run_state pickled list(buffer.buffer): ~26 KB per example,
~2.6 GB per state file at night-profile fill, never pruned. Now the buffer
persists as an fp16 npz blob inside the single state file, and old state
files are pruned to the newest two. Planes (0/1) and game-outcome values are
exact in fp16, so resume-reproduces-fresh semantics are unchanged; policy
targets take ~1e-3 relative rounding, asserted (and thereby documented)
below.
"""
import importlib.util
import io
import json
import os
import pathlib
import sys
import zipfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pytest
import torch

from training.model import MODEL_TINY, GambitNet
from training.regimes import create_run, get_regime
from training.resume import load_latest_run_state, restore_run_state, save_run_state
from training.trainer import TrainingBuffer


def tiny_profile():
    from training.pipeline import TrainingProfile

    return TrainingProfile(
        name="smoke",
        model=MODEL_TINY,
        regime="scratch",
        iterations=1,
        games_per_iteration=1,
        max_plies=4,
        sims=2,
        train_steps=1,
        batch_size=4,
        min_examples=1,
        buffer_size=100,
        seed=0,
    )


def _one_hot_policy(index: int, value: float) -> np.ndarray:
    policy = np.zeros(4672, dtype=np.float32)
    policy[index] = value
    return policy


def _save(paths, step: int, buffer: TrainingBuffer) -> None:
    model = GambitNet(MODEL_TINY)
    save_run_state(
        paths,
        iterations_completed=step,
        model=model,
        optimizer=torch.optim.Adam(model.parameters(), lr=1e-3),
        buffer=buffer,
        play_rng=np.random.default_rng(step),
        steps=step,
        games_played=step,
        champion_tag=None,
        champion_elo=800.0,
        profile=tiny_profile(),
    )


def _restore_into(state, buffer: TrainingBuffer) -> None:
    fresh_model = GambitNet(MODEL_TINY)
    restore_run_state(
        state,
        model=fresh_model,
        optimizer=torch.optim.Adam(fresh_model.parameters(), lr=1e-3),
        buffer=buffer,
        play_rng=np.random.default_rng(99),
    )


class TestStateVerification:
    def test_failed_verification_preserves_previous_state(self, tmp_path, monkeypatch):
        """PERF-006: a bad temp state never replaces the last valid resume point."""
        paths = create_run(get_regime("scratch"), "verify", base_dir=tmp_path)
        buffer = TrainingBuffer(max_size=100)
        _save(paths, 1, buffer)
        first = paths.state / "state-000001.pt"
        assert first.exists()

        def bad_testzip(self):
            return "corrupt-member"

        monkeypatch.setattr(zipfile.ZipFile, "testzip", bad_testzip)
        with pytest.raises(OSError, match="corrupt state member"):
            _save(paths, 2, buffer)
        assert first.exists()
        assert not (paths.state / "state-000002.pt").exists()
        assert not (paths.state / "state-000002.pt.tmp").exists()


class TestNpzRoundtrip:
    def test_exact_for_fp16_exact_values(self, tmp_path):
        paths = create_run(get_regime("scratch"), "npz-rt", base_dir=tmp_path)
        buffer = TrainingBuffer(max_size=100)
        planes = np.zeros((29, 8, 8), dtype=np.float32)
        planes[0, 0, 0] = 1.0
        examples = [
            {"board_tensor": planes, "policy": _one_hot_policy(7, 1.0), "value": 1.0},
            {"board_tensor": -planes, "policy": _one_hot_policy(11, 0.5), "value": -1.0},
            {"board_tensor": planes * 0.5, "policy": _one_hot_policy(3, 0.25), "value": 0.0},
        ]
        buffer.add(examples)
        _save(paths, 5, buffer)
        state = load_latest_run_state(paths)
        assert state is not None
        restored = TrainingBuffer(max_size=100)
        _restore_into(state, restored)
        assert len(restored.buffer) == 3
        for got, want in zip(restored.buffer, examples):
            np.testing.assert_array_equal(got["board_tensor"], want["board_tensor"])
            np.testing.assert_array_equal(got["policy"], want["policy"])
            assert float(got["value"]) == want["value"]

    def test_v2_repetition_planes_are_fp32_exact(self, tmp_path):
        """v2 repetition planes (1/3, 2/3) must survive resume exactly."""
        paths = create_run(get_regime("scratch"), "npz-v2", base_dir=tmp_path)
        planes = np.zeros((104, 8, 8), dtype=np.float32)
        planes[101, 0, 0] = 1.0 / 3.0
        planes[102, 0, 0] = 2.0 / 3.0
        buffer = TrainingBuffer(max_size=10)
        buffer.add([
            {"board_tensor": planes, "policy": _one_hot_policy(7, 1.0), "value": 0.0}
        ])
        _save(paths, 1, buffer)
        state = load_latest_run_state(paths)
        assert state is not None
        restored = TrainingBuffer(max_size=10)
        _restore_into(state, restored)
        assert np.array_equal(restored.buffer[0]["board_tensor"], planes)

    def test_fp16_policy_rounding_is_bounded(self, tmp_path):
        """The documented fp16 caveat: policy targets round at ~1e-3."""
        paths = create_run(get_regime("scratch"), "npz-round", base_dir=tmp_path)
        buffer = TrainingBuffer(max_size=10)
        buffer.add(
            [
                {
                    "board_tensor": np.zeros((29, 8, 8), dtype=np.float32),
                    "policy": _one_hot_policy(0, 1.0 / 3.0),
                    "value": 0.25,
                }
            ]
        )
        _save(paths, 1, buffer)
        state = load_latest_run_state(paths)
        assert state is not None
        restored = TrainingBuffer(max_size=10)
        _restore_into(state, restored)
        got = float(restored.buffer[0]["policy"][0])
        delta = abs(got - 1.0 / 3.0)
        assert 0.0 < delta < 1e-3  # rounded (fp16), and only by ~1e-3


class TestPruning:
    def test_only_newest_two_state_files_remain(self, tmp_path):
        paths = create_run(get_regime("scratch"), "prune", base_dir=tmp_path)
        buffer = TrainingBuffer(max_size=10)
        buffer.add(
            [
                {
                    "board_tensor": np.zeros((29, 8, 8), dtype=np.float32),
                    "policy": _one_hot_policy(1, 1.0),
                    "value": 1.0,
                }
            ]
        )
        for step in (1, 2, 3, 4):
            _save(paths, step, buffer)
        remaining = sorted(p.name for p in paths.state.glob("state-*.pt"))
        assert remaining == ["state-000003.pt", "state-000004.pt"]
        state = load_latest_run_state(paths)
        assert state is not None
        assert int(state["steps"]) == 4

    def test_empty_buffer_saves_and_restores(self, tmp_path):
        paths = create_run(get_regime("scratch"), "prune-empty", base_dir=tmp_path)
        _save(paths, 1, TrainingBuffer(max_size=10))
        assert len(list(paths.state.glob("state-*.pt"))) == 1
        state = load_latest_run_state(paths)
        assert state is not None
        restored = TrainingBuffer(max_size=10)
        _restore_into(state, restored)
        assert len(restored.buffer) == 0


class TestLegacyCompat:
    def test_pre_npz_state_still_restores(self):
        model = GambitNet(MODEL_TINY)
        example = {
            "board_tensor": np.zeros((29, 8, 8), dtype=np.float32),
            "policy": _one_hot_policy(2, 1.0),
            "value": 0.5,
        }
        state = {
            "iterations_completed": 1,
            "steps": 3,
            "games_played": 2,
            "model_state": model.state_dict(),
            "optimizer_state": torch.optim.Adam(model.parameters(), lr=1e-3).state_dict(),
            "buffer_examples": [example],
            "torch_rng_state": torch.get_rng_state(),
            "numpy_rng_state": np.random.get_state(),
            "play_rng_state": np.random.default_rng(0).bit_generator.state,
            "champion_tag": None,
            "champion_elo": 800.0,
            "profile_signature": {},
        }
        buffer = TrainingBuffer(max_size=10)
        _restore_into(state, buffer)
        assert len(buffer.buffer) == 1
        assert float(buffer.buffer[0]["value"]) == 0.5


class TestSize:
    def test_state_file_is_materially_smaller_than_pickled_buffer(self, tmp_path):
        rng = np.random.default_rng(0)
        examples = [
            {
                "board_tensor": rng.random((29, 8, 8), dtype=np.float32),
                "policy": rng.random(4672, dtype=np.float32) / 100.0,
                "value": 1.0,
            }
            for _ in range(64)
        ]
        buffer = TrainingBuffer(max_size=1000)
        buffer.add(examples)
        pickled = io.BytesIO()
        torch.save(examples, pickled)
        paths = create_run(get_regime("scratch"), "size", base_dir=tmp_path)
        _save(paths, 1, buffer)
        state_size = (paths.state / "state-000001.pt").stat().st_size
        assert state_size < 0.8 * len(pickled.getvalue())


def test_iteration_counters_roundtrip_and_legacy_default(tmp_path):
    paths = create_run(get_regime("scratch"), "iter-counters", base_dir=tmp_path)
    model = GambitNet(MODEL_TINY)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    save_run_state(
        paths,
        iterations_completed=2,
        model=model,
        optimizer=optimizer,
        buffer=TrainingBuffer(max_size=10),
        play_rng=np.random.default_rng(0),
        steps=5,
        games_played=3,
        champion_tag=None,
        champion_elo=800.0,
        profile=tiny_profile(),
        iteration_games=3,
        iteration_collect_seconds=12.5,
    )
    state = load_latest_run_state(paths)
    assert state is not None
    restored = restore_run_state(
        state,
        model=model,
        optimizer=optimizer,
        buffer=TrainingBuffer(max_size=10),
        play_rng=np.random.default_rng(0),
    )
    assert restored.iteration_games == 3
    assert restored.iteration_collect_seconds == pytest.approx(12.5)

    legacy = {
        "iterations_completed": 1,
        "steps": 1,
        "games_played": 1,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "buffer_npz": b"",
        "torch_rng_state": torch.get_rng_state(),
        "numpy_rng_state": np.random.get_state(),
        "play_rng_state": np.random.default_rng(0).bit_generator.state,
        "champion_tag": None,
        "champion_elo": 800.0,
        "profile_signature": {},
    }
    restored_legacy = restore_run_state(
        legacy,
        model=model,
        optimizer=optimizer,
        buffer=TrainingBuffer(max_size=10),
        play_rng=np.random.default_rng(0),
    )
    assert restored_legacy.iteration_games == 0
    assert restored_legacy.iteration_collect_seconds == 0.0


def test_bufferless_starved_save_preserves_and_defers_to_good_state(tmp_path, monkeypatch):
    from training import resume as resume_mod

    paths = create_run(get_regime("scratch"), "bufferless-shadow", base_dir=tmp_path)
    model = GambitNet(MODEL_TINY)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    buffer = TrainingBuffer(max_size=100)
    planes = np.zeros((29, 8, 8), dtype=np.float32)
    buffer.add([
        {
            "board_tensor": planes,
            "policy": _one_hot_policy(1, 1.0),
            "value": 1.0,
        }
    ])
    good = save_run_state(
        paths,
        iterations_completed=1,
        model=model,
        optimizer=optimizer,
        buffer=buffer,
        play_rng=np.random.default_rng(1),
        steps=1,
        games_played=1,
        champion_tag=None,
        champion_elo=800.0,
        profile=tiny_profile(),
    )
    assert good.name == "state-000001.pt"
    good_bytes = good.read_bytes()

    def fail_npz(examples):
        raise MemoryError("cannot allocate buffer blob")

    monkeypatch.setattr(resume_mod, "_buffer_npz_bytes", fail_npz)
    omitted: list[bool] = []
    for _ in range(3):
        starved = save_run_state(
            paths,
            iterations_completed=1,
            model=model,
            optimizer=optimizer,
            buffer=buffer,
            play_rng=np.random.default_rng(1),
            steps=1,
            games_played=1,
            champion_tag=None,
            champion_elo=800.0,
            profile=tiny_profile(),
            buffer_omitted_out=omitted,
        )
        assert starved != good
        assert starved.name != good.name
    assert omitted == [True, True, True]
    assert good.exists()
    assert good.read_bytes() == good_bytes, "the prior good state must not be overwritten"
    files = sorted(paths.state.glob("state-*.pt"))
    assert len(files) >= 2
    loaded = load_latest_run_state(paths)
    assert loaded is not None
    assert loaded.get("buffer_npz"), "restore must prefer the buffered state"


def test_state_restores_arena_totals_and_ladder_clock(tmp_path):
    from training.model import MODEL_TINY, GambitNet
    from training.regimes import create_run, get_regime
    from training.resume import load_latest_run_state, restore_run_state, save_run_state
    from training.trainer import TrainingBuffer

    paths = create_run(get_regime("scratch"), "accounting", base_dir=tmp_path)
    model = GambitNet(MODEL_TINY)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    save_run_state(
        paths,
        iterations_completed=3,
        model=model,
        optimizer=optimizer,
        buffer=TrainingBuffer(max_size=10),
        play_rng=np.random.default_rng(0),
        steps=7,
        games_played=11,
        champion_tag=None,
        champion_elo=800.0,
        profile=tiny_profile(),
        arena_games_total=9,
        last_snapshot_minute=15.0,
        elapsed_minutes=42.0,
    )

    state = load_latest_run_state(paths)
    assert state is not None
    restored = restore_run_state(
        state,
        model=model,
        optimizer=optimizer,
        buffer=TrainingBuffer(max_size=10),
        play_rng=np.random.default_rng(0),
    )
    assert restored.arena_games_total == 9
    assert restored.last_snapshot_minute == 15.0
    assert restored.elapsed_minutes == 42.0


def test_state_metadata_sidecar_written_and_pruned(tmp_path):
    from training.resume import state_metadata_path

    paths = create_run(get_regime("scratch"), "meta-sidecar", base_dir=tmp_path)
    model = GambitNet(MODEL_TINY)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    buffer = TrainingBuffer(max_size=10)
    first = save_run_state(
        paths,
        iterations_completed=1,
        model=model,
        optimizer=optimizer,
        buffer=buffer,
        play_rng=np.random.default_rng(0),
        steps=1,
        games_played=1,
        champion_tag="ckpt-abc",
        champion_elo=912.5,
        champion_glicko={"r": 1500.0, "rd": 80.0, "sigma": 0.07},
        profile=tiny_profile(),
    )
    meta_path = state_metadata_path(first)
    assert meta_path.is_file()
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["champion_tag"] == "ckpt-abc"
    assert meta["champion_elo"] == pytest.approx(912.5)
    assert meta["champion_glicko"]["sigma"] == pytest.approx(0.07)
    for step in (2, 3):
        save_run_state(
            paths,
            iterations_completed=step,
            model=model,
            optimizer=optimizer,
            buffer=buffer,
            play_rng=np.random.default_rng(0),
            steps=step,
            games_played=step,
            champion_tag="ckpt-abc",
            champion_elo=912.5,
            profile=tiny_profile(),
        )
    assert not first.exists()
    assert not meta_path.exists()


def test_restore_champion_reads_safe_state_metadata_with_numpy_rng(tmp_path):
    script = pathlib.Path(__file__).resolve().parent.parent / "scripts" / "restore_champion.py"
    spec = importlib.util.spec_from_file_location("restore_champion_under_test", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    state_path = tmp_path / "state-000123.pt"
    payload = {
        "champion_tag": "ckpt-target",
        "champion_elo": 812.5,
        "champion_glicko": {"r": 1600.0, "rd": 75.0, "sigma": 0.08},
        "numpy_rng_state": np.random.get_state(),
        "play_rng_state": np.random.default_rng(0).bit_generator.state,
        "torch_rng_state": torch.get_rng_state(),
        "model_state": {"w": torch.zeros(2)},
    }
    torch.save(payload, state_path)
    # weights_only=True fails on real state files (numpy arrays); safe metadata
    # extraction must still recover the plain rating keys.
    metadata = module._load_state_metadata(state_path)
    assert isinstance(metadata, dict)
    assert metadata["champion_tag"] == "ckpt-target"
    assert metadata["champion_elo"] == pytest.approx(812.5)
    assert metadata["champion_glicko"] == pytest.approx(
        {"r": 1600.0, "rd": 75.0, "sigma": 0.08}
    )

    sidecar = module._state_meta_path(state_path)
    sidecar.write_text(
        json.dumps(
            {
                "champion_tag": "ckpt-sidecar",
                "champion_elo": 900.0,
                "champion_glicko": {"r": 1550.0, "rd": 90.0, "sigma": 0.06},
            }
        ),
        encoding="utf-8",
    )
    preferred = module._load_state_metadata(state_path)
    assert preferred is not None and preferred["champion_tag"] == "ckpt-sidecar"


def test_restore_champion_skips_oversized_legacy_pickle(tmp_path, monkeypatch):
    script = pathlib.Path(__file__).resolve().parent.parent / "scripts" / "restore_champion.py"
    spec = importlib.util.spec_from_file_location("restore_champion_oversized", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    state_path = tmp_path / "state-000124.pt"
    with zipfile.ZipFile(state_path, "w") as archive:
        archive.writestr("state/data.pkl", b"x" * 1024)
    monkeypatch.setattr(module, "_MAX_LEGACY_PICKLE_BYTES", 64)
    assert module._load_state_metadata(state_path) is None
