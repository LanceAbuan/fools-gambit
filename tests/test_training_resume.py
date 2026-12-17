"""FS-5 resumable runs + HF publishing tests.

Key proof: a run killed after N iterations and resumed via a second
`run_training(resume=...)` call rebuilds exactly — the iteration counter
continues, the replay buffer contents carry over, and the resumed run's
final loss matches a fresh uninterrupted run of the same seed.
"""
import io
import os
import sys
import types
from pathlib import Path
from typing import ClassVar

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pytest
import torch

from training.hf import resolve_hf_token, upload_checkpoint
from training.journal import TrainingJournal
from training.model import MODEL_TINY, GambitNet
from training.pipeline import TrainingProfile, run_training
from training.regimes import create_run, get_regime
from training.resume import (
    load_latest_run_state,
    resolve_warmstart,
    restore_run_state,
    save_run_state,
)
from training.trainer import TrainingBuffer


def tiny_profile(**overrides) -> TrainingProfile:
    from training.ladder import ArenaConfig, LadderConfig

    base: dict[str, object] = {
        "name": "smoke",
        "model": MODEL_TINY,
        "regime": "scratch",
        "iterations": 2,
        "games_per_iteration": 2,
        "max_plies": 8,
        "sims": 2,
        "train_steps": 2,
        "batch_size": 8,
        "min_examples": 4,
        "buffer_size": 100_000,
        "ladder": LadderConfig(arena=ArenaConfig(num_simulations=2, max_plies=8, games=2)),
        "seed": 0,
        "snapshot_every_iteration": True,
        # Sequential games: MCTS Dirichlet draws from the GLOBAL numpy stream,
        # so only the sequential path is bit-reproducible across processes.
        "parallel_games": 1,
    }
    base.update(overrides)
    return TrainingProfile(**base)  # type: ignore[arg-type]


def buffer_fingerprint(buffer: TrainingBuffer) -> tuple[int, str]:
    """(size, content summary) for exact-rebuild assertions."""
    first = buffer.buffer[0]
    summary = (
        float(first["value"]),
        int(np.argmax(first["policy"])),
        first["board_tensor"].tobytes()[:64],
    )
    return len(buffer), repr(summary)


def test_spool_claims_are_persisted_with_state(tmp_path):
    paths = create_run(get_regime("scratch"), "claims-rt", base_dir=tmp_path)
    model = GambitNet(MODEL_TINY)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    buffer = TrainingBuffer(max_size=10)
    save_run_state(
        paths,
        iterations_completed=1,
        model=model,
        optimizer=optimizer,
        buffer=buffer,
        play_rng=np.random.default_rng(0),
        steps=1,
        games_played=1,
        champion_tag=None,
        champion_elo=800.0,
        profile=tiny_profile(),
        spool_claims=["game-a.jsonl", "game-b.jsonl"],
    )
    loaded = load_latest_run_state(paths)
    assert loaded is not None
    assert loaded["spool_claims"] == ["game-a.jsonl", "game-b.jsonl"]


def test_python_resume_reconciles_rust_spool_claims(tmp_path, caplog):
    from training.model import ModelConfig
    from training.trainer import TrainingBuffer

    rust_model = ModelConfig(
        in_channels=104,
        num_blocks=1,
        filters=8,
        value_channels=4,
        value_fc=16,
        value_head="wdl",
    )
    saved_profile = tiny_profile(
        model=rust_model, selfplay_backend="rust_workers", iterations=1
    )
    resume_profile = tiny_profile(
        model=rust_model, selfplay_backend="python", iterations=1
    )
    runs = tmp_path / "runs"
    data = tmp_path / "data"
    paths = create_run(get_regime("scratch"), "claims-crossover", base_dir=runs)
    model = GambitNet(rust_model)
    save_run_state(
        paths,
        iterations_completed=1,
        model=model,
        optimizer=torch.optim.Adam(model.parameters(), lr=1e-3),
        buffer=TrainingBuffer(max_size=10),
        play_rng=np.random.default_rng(0),
        steps=0,
        games_played=2,
        champion_tag=None,
        champion_elo=800.0,
        profile=saved_profile,
        spool_claims=["game-committed.jsonl"],
    )
    claimed = paths.root / "spool" / "inbox" / "claimed"
    claimed.mkdir(parents=True)
    (claimed / "game-committed.jsonl").write_text("{}", encoding="utf-8")
    (claimed / "game-uncommitted.jsonl").write_text("{}", encoding="utf-8")

    with caplog.at_level("WARNING"):
        run_training(
            resume_profile,
            run_id="claims-crossover",
            base_dir=runs,
            data_dir=data,
            resume=True,
        )
    processed = paths.root / "spool" / "inbox" / "processed" / "game-committed.jsonl"
    requeued = paths.root / "spool" / "inbox" / "game-uncommitted.jsonl"
    assert processed.is_file()
    assert requeued.is_file()
    assert not (claimed / "game-committed.jsonl").exists()
    assert not (claimed / "game-uncommitted.jsonl").exists()


def test_non_finite_champion_elo_is_rejected_on_save_and_restore(tmp_path):
    paths = create_run(get_regime("scratch"), "elo-finite", base_dir=tmp_path)
    model = GambitNet(MODEL_TINY)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    buffer = TrainingBuffer(max_size=10)
    with pytest.raises(ValueError, match="non-finite champion_elo"):
        save_run_state(
            paths,
            iterations_completed=1,
            model=model,
            optimizer=optimizer,
            buffer=buffer,
            play_rng=np.random.default_rng(0),
            steps=1,
            games_played=1,
            champion_tag=None,
            champion_elo=float("nan"),
            profile=tiny_profile(),
        )
    save_run_state(
        paths,
        iterations_completed=1,
        model=model,
        optimizer=optimizer,
        buffer=buffer,
        play_rng=np.random.default_rng(0),
        steps=1,
        games_played=1,
        champion_tag=None,
        champion_elo=800.0,
        profile=tiny_profile(),
    )
    state = load_latest_run_state(paths)
    assert state is not None
    state["champion_elo"] = float("nan")
    with pytest.raises(ValueError, match="non-finite champion_elo"):
        restore_run_state(
            state,
            model=model,
            optimizer=optimizer,
            buffer=buffer,
            play_rng=np.random.default_rng(0),
        )


def test_buffer_omission_withholds_spool_claims(tmp_path, monkeypatch):
    from training import resume as resume_mod

    paths = create_run(get_regime("scratch"), "claims-oom", base_dir=tmp_path)
    model = GambitNet(MODEL_TINY)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    buffer = TrainingBuffer(max_size=10)

    def fail_npz(examples):
        raise MemoryError("cannot allocate buffer blob")

    monkeypatch.setattr(resume_mod, "_buffer_npz_bytes", fail_npz)
    omitted: list[bool] = []
    save_run_state(
        paths,
        iterations_completed=1,
        model=model,
        optimizer=optimizer,
        buffer=buffer,
        play_rng=np.random.default_rng(0),
        steps=1,
        games_played=1,
        champion_tag=None,
        champion_elo=800.0,
        profile=tiny_profile(),
        spool_claims=["game-a.jsonl", "game-b.jsonl"],
        buffer_omitted_out=omitted,
    )
    assert omitted == [True]
    loaded = load_latest_run_state(paths)
    assert loaded is not None
    assert loaded["spool_claims"] == []


def test_truncated_buffer_only_commits_claims_inside_persisted_window(tmp_path, monkeypatch):
    from training import resume as resume_mod

    paths = create_run(get_regime("scratch"), "claims-window", base_dir=tmp_path)
    model = GambitNet(MODEL_TINY)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    buffer = TrainingBuffer(max_size=100)
    planes = np.zeros((29, 8, 8), dtype=np.float32)
    policy = np.zeros(4672, dtype=np.float32)
    policy[1] = 1.0
    buffer.add(
        [{"board_tensor": planes, "policy": policy, "value": 0.0} for _ in range(4)]
    )
    monkeypatch.setattr(resume_mod, "MAX_PERSISTED_EXAMPLES", 3)
    committed: list[list[str]] = []
    save_run_state(
        paths,
        iterations_completed=1,
        model=model,
        optimizer=optimizer,
        buffer=buffer,
        play_rng=np.random.default_rng(0),
        steps=1,
        games_played=2,
        champion_tag=None,
        champion_elo=800.0,
        profile=tiny_profile(),
        spool_claims=["game-old.jsonl", "game-new.jsonl"],
        spool_claim_example_counts={"game-old.jsonl": 2, "game-new.jsonl": 2},
        committed_claims_out=committed,
    )
    assert committed == [["game-new.jsonl"]]
    loaded = load_latest_run_state(paths)
    assert loaded is not None
    assert loaded["spool_claims"] == ["game-new.jsonl"]


def test_claim_distances_account_for_intervening_acked_rows(tmp_path, monkeypatch):
    """A failed-ack claim's distance includes newer rows it is not tracking."""
    from training import resume as resume_mod

    paths = create_run(get_regime("scratch"), "claims-gap", base_dir=tmp_path)
    model = GambitNet(MODEL_TINY)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    buffer = TrainingBuffer(max_size=100)
    planes = np.zeros((29, 8, 8), dtype=np.float32)
    policy = np.zeros(4672, dtype=np.float32)
    policy[1] = 1.0
    buffer.add(
        [{"board_tensor": planes, "policy": policy, "value": 0.0} for _ in range(4)]
    )
    monkeypatch.setattr(resume_mod, "MAX_PERSISTED_EXAMPLES", 3)
    committed: list[list[str]] = []
    save_run_state(
        paths,
        iterations_completed=1,
        model=model,
        optimizer=optimizer,
        buffer=buffer,
        play_rng=np.random.default_rng(0),
        steps=1,
        games_played=2,
        champion_tag=None,
        champion_elo=800.0,
        profile=tiny_profile(),
        spool_claims=["game-old.jsonl", "game-new.jsonl"],
        spool_claim_distances_from_end={
            "game-old.jsonl": 4,
            "game-new.jsonl": 1,
        },
        committed_claims_out=committed,
    )
    assert committed == [["game-new.jsonl"]]
    loaded = load_latest_run_state(paths)
    assert loaded is not None
    assert loaded["spool_claims"] == ["game-new.jsonl"]


def test_resume_falls_back_from_semantically_corrupt_newest_state(tmp_path, caplog):
    import logging

    runs = tmp_path / "runs"
    data = tmp_path / "data"
    run_training(
        tiny_profile(iterations=1), run_id="sem-fallback", base_dir=runs, data_dir=data
    )
    state_dir = runs / "scratch" / "sem-fallback" / "state"
    valid_state = max(state_dir.glob("state-*.pt"))
    payload = torch.load(valid_state, map_location="cpu", weights_only=False)
    payload["champion_elo"] = float("nan")
    corrupt_newest = state_dir / "state-999999.pt"
    torch.save(payload, corrupt_newest)

    with caplog.at_level(logging.ERROR):
        resumed = run_training(
            tiny_profile(iterations=2),
            run_id="sem-fallback",
            base_dir=runs,
            data_dir=data,
            resume=True,
        )
    assert resumed.resumed is True
    assert "failed semantic restore" in caplog.text
    assert resumed.iterations_completed == 1


class TestRunStateRoundtrip:
    def test_save_then_restore_rebuilds_everything(self, tmp_path):
        torch.manual_seed(0)
        np.random.seed(0)
        paths = create_run(get_regime("scratch"), "rt-1", base_dir=tmp_path)
        model = GambitNet(MODEL_TINY)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        buffer = TrainingBuffer(max_size=1000)
        planes = np.zeros((29, 8, 8), dtype=np.float32)
        policy = np.zeros(4672, dtype=np.float32)
        policy[5] = 1.0
        buffer.add(
            [
                {"board_tensor": planes, "policy": policy, "value": 0.5},
                {"board_tensor": planes, "policy": policy, "value": -0.5},
            ]
        )
        play_rng = np.random.default_rng(7)
        torch.randn(1)  # advance torch rng so the restore point is observable
        saved_torch_state = torch.get_rng_state()
        saved_np_state = np.random.get_state()

        save_run_state(
            paths,
            iterations_completed=3,
            model=model,
            optimizer=optimizer,
            buffer=buffer,
            play_rng=play_rng,
            steps=12,
            games_played=9,
            champion_tag="ckpt-000012",
            champion_elo=812.5,
            profile=tiny_profile(),
        )
        assert len(list(paths.state.glob("state-*.pt"))) == 1

        # Mutate everything, then rebuild from the persisted state.
        with torch.no_grad():
            for param in model.parameters():
                param.add_(1.0)
        buffer.clear()
        torch.randn(1)
        np.random.rand(3)
        fresh_rng = np.random.default_rng(999)

        loaded = load_latest_run_state(paths)
        assert loaded is not None
        restored = restore_run_state(
            loaded, model=model, optimizer=optimizer, buffer=buffer, play_rng=fresh_rng
        )
        assert restored.iterations_completed == 3
        assert restored.steps == 12
        assert restored.games_played == 9
        assert restored.champion_tag == "ckpt-000012"
        assert restored.champion_elo == pytest.approx(812.5)
        # rng streams back (must run BEFORE anything consumes torch RNG again)
        assert torch.equal(torch.get_rng_state(), saved_torch_state)
        assert np.array_equal(np.random.get_state()[1], saved_np_state[1])
        assert fresh_rng.bit_generator.state == play_rng.bit_generator.state
        # weights back
        clone = GambitNet(MODEL_TINY)
        clone.load_state_dict(loaded["model_state"])
        for got, want in zip(model.parameters(), clone.parameters()):
            assert torch.allclose(got, want)
        # buffer back
        assert buffer_fingerprint(buffer)[0] == 2

    def test_no_state_returns_none(self, tmp_path):
        paths = create_run(get_regime("scratch"), "empty-run", base_dir=tmp_path)
        assert load_latest_run_state(paths) is None

    def test_unreadable_state_falls_back_to_older(self, tmp_path):
        """A state that cannot load must degrade ONE step, not restart the run.

        Regression for 2026-11-27: a transient OOM made the newest 2 GB state
        unreadable, the caller saw None and silently restarted the lineage at
        iteration 0 (losing ~900 iterations).
        """
        paths = create_run(get_regime("scratch"), "fallback-run", base_dir=tmp_path)
        good = paths.state / "state-000384.pt"
        bad = paths.state / "state-000480.pt"
        good.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"iterations_completed": 4, "steps": 384}, good)
        bad.write_bytes(b"not a torch checkpoint")
        state = load_latest_run_state(paths)
        assert state is not None and state["steps"] == 384

    def test_all_states_unreadable_refuses_to_start_fresh(self, tmp_path):
        paths = create_run(get_regime("scratch"), "broken-run", base_dir=tmp_path)
        paths.state.mkdir(parents=True, exist_ok=True)
        (paths.state / "state-000096.pt").write_bytes(b"garbage")
        with pytest.raises(RuntimeError, match="refusing to silently restart"):
            load_latest_run_state(paths)


class TestEmaStatePairing:
    def test_ema_state_roundtrips_with_run_state(self, tmp_path):
        paths = create_run(get_regime("scratch"), "ema-rt", base_dir=tmp_path)
        model = GambitNet(MODEL_TINY)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        buffer = TrainingBuffer(max_size=10)
        ema_state = {"weight": torch.tensor([1.0, 2.0, 3.0])}
        save_run_state(
            paths,
            iterations_completed=1,
            model=model,
            optimizer=optimizer,
            buffer=buffer,
            play_rng=np.random.default_rng(0),
            steps=1,
            games_played=1,
            champion_tag=None,
            champion_elo=800.0,
            profile=tiny_profile(),
            ema_state=ema_state,
        )
        loaded = load_latest_run_state(paths)
        assert loaded is not None
        restored = restore_run_state(
            loaded,
            model=model,
            optimizer=optimizer,
            buffer=buffer,
            play_rng=np.random.default_rng(1),
        )
        assert restored.ema_state is not None
        assert torch.equal(restored.ema_state["weight"], ema_state["weight"])


class TestPolicyMaskPersistence:
    """TRN-006: PCR value-only rows must stay masked across a crash/restart."""

    @staticmethod
    def _examples() -> list[dict[str, object]]:
        planes = np.zeros((29, 8, 8), dtype=np.float32)
        policy = np.zeros(4672, dtype=np.float32)
        policy[5] = 1.0
        return [
            {"board_tensor": planes, "policy": policy, "value": 0.5, "policy_mask": 0.0},
            {"board_tensor": planes, "policy": policy, "value": -0.5, "policy_mask": 1.0},
        ]

    def test_npz_stores_policy_masks(self):
        from training.resume import _buffer_npz_bytes

        with np.load(io.BytesIO(_buffer_npz_bytes(self._examples()))) as npz:
            assert npz["policy_masks"].tolist() == [0.0, 1.0]

    def test_masked_and_unmasked_rows_survive_roundtrip(self, tmp_path):
        paths = create_run(get_regime("scratch"), "mask-rt", base_dir=tmp_path)
        model = GambitNet(MODEL_TINY)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        buffer = TrainingBuffer(max_size=100)
        buffer.add(self._examples())
        save_run_state(
            paths,
            iterations_completed=1,
            model=model,
            optimizer=optimizer,
            buffer=buffer,
            play_rng=np.random.default_rng(7),
            steps=4,
            games_played=2,
            champion_tag=None,
            champion_elo=800.0,
            profile=tiny_profile(),
        )
        buffer.clear()
        loaded = load_latest_run_state(paths)
        assert loaded is not None
        restore_run_state(
            loaded,
            model=model,
            optimizer=optimizer,
            buffer=buffer,
            play_rng=np.random.default_rng(999),
        )
        assert [ex["policy_mask"] for ex in buffer.buffer] == [0.0, 1.0]
        batch = buffer.sample(2)
        assert batch is not None
        assert sorted(batch[3].tolist()) == [0.0, 1.0]

    def test_legacy_blob_defaults_to_unmasked_with_warning(self, caplog):
        from training.resume import _examples_from_npz

        handle = io.BytesIO()
        np.savez(
            handle,
            planes=np.zeros((2, 29, 8, 8), dtype=np.float32),
            policies=np.zeros((2, 4672), dtype=np.float32),
            values=np.zeros((2,), dtype=np.float32),
        )
        with caplog.at_level("WARNING"):
            examples = _examples_from_npz(handle.getvalue())
        assert [ex["policy_mask"] for ex in examples] == [1.0, 1.0]
        assert "policy_masks" in caplog.text

    def test_short_mask_array_defaults_to_unmasked_with_warning(self, caplog):
        from training.resume import _examples_from_npz

        handle = io.BytesIO()
        np.savez(
            handle,
            planes=np.zeros((2, 29, 8, 8), dtype=np.float32),
            policies=np.zeros((2, 4672), dtype=np.float32),
            values=np.zeros((2,), dtype=np.float32),
            policy_masks=np.zeros((1,), dtype=np.float32),
        )
        with caplog.at_level("WARNING"):
            examples = _examples_from_npz(handle.getvalue())
        assert [ex["policy_mask"] for ex in examples] == [1.0, 1.0]
        assert "policy_masks" in caplog.text


class TestKillAndResume:
    def test_two_calls_continue_iteration_counter_and_buffer(self, tmp_path):
        runs = tmp_path / "runs"
        data = tmp_path / "data"
        profile = tiny_profile()

        first = run_training(tiny_profile(iterations=1), run_id="killed-run",
                             base_dir=runs, data_dir=data)
        assert first.iterations_completed == 1
        assert first.steps >= 1
        state_dir = runs / "scratch" / "killed-run" / "state"
        first_states = sorted(state_dir.glob("state-*.pt"))
        assert len(first_states) == 1
        first_state = torch.load(first_states[0], map_location="cpu", weights_only=False)
        buffer_size_after_iter0 = int(first_state["buffer_count"])

        second = run_training(profile, run_id="killed-run", base_dir=runs, data_dir=data,
                              resume=True)
        assert second.resumed is True
        assert second.iterations_completed == 1  # only the remaining iteration ran
        assert second.steps > first.steps
        assert len(list(state_dir.glob("state-*.pt"))) == 2
        final_state = torch.load(
            max(state_dir.glob("state-*.pt")), map_location="cpu", weights_only=False
        )
        assert final_state["iterations_completed"] == 2
        # The replay buffer carried over and kept growing (never restarted).
        assert final_state["buffer_count"] > buffer_size_after_iter0

    def test_streamed_game_slots_unique_across_resume(self, tmp_path):
        """FS-6b: a resumed session continues the slot blocks, never reusing
        ids from the original session's journal events."""
        runs = tmp_path / "runs"
        data = tmp_path / "data"

        run_training(tiny_profile(iterations=1), run_id="streamed",
                     base_dir=runs, data_dir=data)
        run_training(tiny_profile(), run_id="streamed",
                     base_dir=runs, data_dir=data, resume=True)

        events = TrainingJournal(data / "train_log.jsonl").read()
        per_kind: dict[str, list[int]] = {}
        for event in events:
            if event["kind"] in ("live", "game_end"):
                per_kind.setdefault(event["kind"], []).append(event["game"])
        # Session 1 = iteration 0 -> slots {0, 1}; resumed session = iteration
        # 1 -> slots {2, 3}. Every slot distinct across the whole journal.
        assert set(per_kind["game_end"]) == {0, 1, 2, 3}
        assert set(per_kind["live"]) == {0, 1, 2, 3}

    def test_resumed_loss_matches_fresh_run(self, tmp_path, monkeypatch):
        """Exact rebuild: kill/resume reaches the same loss as one clean run.

        Pinned to CPU: CUDA conv-backward is bit-nondeterministic across runs
        (atomicAdd), which would defeat bit-exactness for reasons unrelated to
        resume. The rebuild property itself is device-agnostic.
        """
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        # Isolated lineage roots: the regime champion pointer is shared per
        # base_dir, so the two comparison runs must not gate on each other.
        fresh = run_training(tiny_profile(), run_id="fresh",
                             base_dir=tmp_path / "fresh" / "runs",
                             data_dir=tmp_path / "shared" / "data")
        assert fresh.final_loss is not None

        run_training(tiny_profile(iterations=1), run_id="split",
                     base_dir=tmp_path / "split" / "runs",
                     data_dir=tmp_path / "shared" / "data")
        resumed = run_training(tiny_profile(), run_id="split",
                               base_dir=tmp_path / "split" / "runs",
                               data_dir=tmp_path / "shared" / "data",
                               resume=True)

        assert resumed.final_loss is not None
        assert resumed.final_loss == pytest.approx(fresh.final_loss, abs=1e-5)
        assert resumed.steps == fresh.steps

    def test_profile_mismatch_refuses_resume(self, tmp_path):
        runs = tmp_path / "runs"
        data = tmp_path / "data"
        run_training(tiny_profile(iterations=1), run_id="strict", base_dir=runs, data_dir=data)
        with pytest.raises(ValueError, match="cannot resume run"):
            run_training(tiny_profile(batch_size=3), run_id="strict", base_dir=runs,
                         data_dir=data, resume=True)

    def test_buffer_size_is_a_tunable_memory_knob(self, tmp_path):
        """buffer_size trims RAM, so changing it must NOT block a resume
        (2026-11-27: the 100k buffer did not fit the commit budget)."""
        runs = tmp_path / "runs"
        data = tmp_path / "data"
        run_training(tiny_profile(iterations=1), run_id="memsize", base_dir=runs, data_dir=data)
        resumed = run_training(tiny_profile(iterations=2, buffer_size=32), run_id="memsize",
                               base_dir=runs, data_dir=data, resume=True)
        assert resumed.steps > 0


class TestSignatureAdditiveModelKeys:
    """WP-C: `value_head` joined ModelConfig.to_dict() — pre-WP-C state files
    (whose saved model dict lacks the key) must stay resumable, while a real
    scalar<->wdl flip between two post-WP-C states still refuses."""

    @staticmethod
    def _signatures(with_head: bool) -> tuple[dict[str, object], dict[str, object]]:
        from training.pipeline import TrainingProfile
        from training.resume import profile_signature

        current = profile_signature(TrainingProfile(name="s", model=MODEL_TINY))
        if with_head:
            return current, current
        saved = {k: v for k, v in current.items()}
        saved["model"] = {k: v for k, v in current["model"].items() if k != "value_head"}
        return saved, current

    def test_pre_wpc_signature_resumes(self):
        """Failing-then-passing: the strict dict compare used to raise here."""
        from training.resume import validate_profile_signature

        saved, current = self._signatures(with_head=False)
        assert "value_head" not in saved["model"]
        validate_profile_signature(saved, current)  # must not raise

    def test_value_head_flip_still_refuses(self):
        from training.resume import validate_profile_signature

        saved, current = self._signatures(with_head=True)
        flipped = dict(saved)
        flipped["model"] = {**saved["model"], "value_head": "wdl"}  # type: ignore[dict-item]
        with pytest.raises(ValueError, match="cannot resume run"):
            validate_profile_signature(flipped, current)

    def test_pre_wpc_signature_rejects_wdl_model(self):
        from training.resume import validate_profile_signature

        saved, current = self._signatures(with_head=False)
        wdl = dict(current)
        wdl["model"] = {**current["model"], "value_head": "wdl"}  # type: ignore[dict-item]
        with pytest.raises(ValueError, match="cannot resume run"):
            validate_profile_signature(saved, wdl)

    def test_divergent_shared_model_key_still_refuses(self):
        from training.resume import validate_profile_signature

        saved, current = self._signatures(with_head=False)
        drifted = dict(saved)
        drifted["model"] = {**saved["model"], "filters": 999}  # type: ignore[dict-item]
        with pytest.raises(ValueError, match="cannot resume run"):
            validate_profile_signature(drifted, current)

    def test_games_per_iteration_is_a_drift_warning(self, caplog):
        """Data volume per iteration is tunable mid-run (drain a faster
        worker fleet) - it must NOT force a cold start."""
        from training.resume import validate_profile_signature

        saved, current = self._signatures(with_head=True)
        saved, current = dict(saved), dict(current)
        saved["games_per_iteration"] = 32
        current["games_per_iteration"] = 64
        with caplog.at_level("WARNING"):
            validate_profile_signature(saved, current)  # must not raise
        assert "games_per_iteration" in caplog.text

    def test_regime_search_knob_change_refuses(self):
        from training.resume import validate_profile_signature

        saved, current = self._signatures(with_head=True)
        saved, current = dict(saved), dict(current)
        saved["search_kind"] = "puct"
        current["search_kind"] = "gumbel"
        with pytest.raises(ValueError, match="search_kind"):
            validate_profile_signature(saved, current)

    def test_pre_round3_state_warns_on_nondefault_regime_knobs(self, caplog):
        from training.resume import validate_profile_signature

        saved, current = self._signatures(with_head=True)
        saved, current = dict(saved), dict(current)
        for key in (
            "search_kind",
            "gumbel_candidates",
            "playout_randomization",
            "playout_cap_full_prob",
            "playout_cap_fast_fraction",
            "playout_cap_start_ply",
        ):
            saved.pop(key, None)
        current["search_kind"] = "gumbel"
        current["gumbel_candidates"] = 8
        with caplog.at_level("WARNING"):
            validate_profile_signature(saved, current)
        assert "search_kind" in caplog.text
        assert "gumbel_candidates" in caplog.text

    def test_pre_round3_state_resumes_on_legacy_defaults(self):
        from training.resume import validate_profile_signature

        saved, current = self._signatures(with_head=True)
        saved = dict(saved)
        for key in (
            "search_kind",
            "gumbel_candidates",
            "playout_randomization",
            "playout_cap_full_prob",
            "playout_cap_fast_fraction",
            "playout_cap_start_ply",
        ):
            saved.pop(key, None)
        validate_profile_signature(saved, current)

    def test_batch_size_change_still_refuses(self):
        from training.resume import validate_profile_signature

        saved, current = self._signatures(with_head=True)
        saved, current = dict(saved), dict(current)
        saved["batch_size"] = 256
        current["batch_size"] = 512
        with pytest.raises(ValueError, match="batch_size"):
            validate_profile_signature(saved, current)

    def test_pre_wpc_state_file_resumes_end_to_end(self, tmp_path):
        """Integration: a state file saved by a signature WITHOUT value_head
        resumes against the post-WP-C profile (the live run's upgrade path)."""
        runs = tmp_path / "runs"
        data = tmp_path / "data"
        run_training(tiny_profile(iterations=1), run_id="legacy", base_dir=runs, data_dir=data)
        state_file = next((runs / "scratch" / "legacy" / "state").glob("state-*.pt"))
        # Rewrite the persisted signature the way a pre-WP-C run wrote it.
        state = torch.load(state_file, map_location="cpu", weights_only=False)
        legacy_model = {k: v for k, v in state["profile_signature"]["model"].items()
                        if k != "value_head"}
        state["profile_signature"]["model"] = legacy_model
        torch.save(state, state_file)
        summary = run_training(tiny_profile(), run_id="legacy", base_dir=runs, data_dir=data,
                               resume=True)
        assert summary.resumed is True
        # The restored counter (1) continued: one more iteration ran and the
        # NEWEST state file records the resumed total of 2.
        newest = max((runs / "scratch" / "legacy" / "state").glob("state-*.pt"))
        resumed_state = torch.load(newest, map_location="cpu", weights_only=False)
        assert int(resumed_state["iterations_completed"]) == 2

    def test_resume_without_state_starts_fresh(self, tmp_path):
        summary = run_training(tiny_profile(iterations=1), run_id="ghost-run",
                               base_dir=tmp_path / "runs", data_dir=tmp_path / "data",
                               resume=True)
        assert summary.resumed is False
        assert summary.iterations_completed == 1


class TestWarmstartResolution:
    def _write_champion(self, base: Path, regime: str, updated_at: float) -> Path:
        model = GambitNet(MODEL_TINY)
        ckpt = base / regime / "ck.pt"
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"model_state": model.state_dict(), "config": MODEL_TINY.to_dict(), "tag": "t"},
            ckpt,
        )
        pointer = base / regime / "champion.json"
        pointer.write_text(
            '{"tag": "t", "checkpoint_path": '
            f'"{ckpt.as_posix()}", "elo": 900.0, "updated_at": {updated_at}}}',
            encoding="utf-8",
        )
        return ckpt

    def test_regime_name_spec(self, tmp_path):
        ckpt = self._write_champion(tmp_path, "sf-distill", updated_at=1.0)
        weights = resolve_warmstart("sf-distill", tmp_path)
        assert weights is not None
        reference = torch.load(ckpt, map_location="cpu", weights_only=False)["model_state"]
        key = next(iter(reference))
        assert torch.equal(weights[key], reference[key])

    def test_champion_spec_picks_newest(self, tmp_path):
        self._write_champion(tmp_path, "scratch", updated_at=1.0)
        newest = self._write_champion(tmp_path, "hybrid", updated_at=2.0)
        weights = resolve_warmstart("champion", tmp_path)
        assert weights is not None
        reference = torch.load(newest, map_location="cpu", weights_only=False)["model_state"]
        key = next(iter(reference))
        assert torch.equal(weights[key], reference[key])

    def test_direct_path_spec(self, tmp_path):
        ckpt = self._write_champion(tmp_path, "scratch", updated_at=1.0)
        weights = resolve_warmstart(str(ckpt), tmp_path)
        assert weights is not None

    def test_missing_spec_degrades_to_none(self, tmp_path):
        assert resolve_warmstart("sf-distill", tmp_path) is None
        assert resolve_warmstart("no/such/repo", tmp_path) is None

    def test_broken_checkpoint_degrades(self, tmp_path):
        bad = tmp_path / "bad.pt"
        bad.write_bytes(b"not a checkpoint")
        assert resolve_warmstart(str(bad), tmp_path) is None


class FakeHfApi:
    calls: ClassVar[list[tuple]] = []
    fail: ClassVar[bool] = False

    def __init__(self, token=None) -> None:
        self.token = token

    def create_repo(self, repo_id, repo_type=None, exist_ok=False):
        FakeHfApi.calls.append(("create_repo", repo_id))
        if FakeHfApi.fail:
            raise RuntimeError("hub down")


def fake_upload_file(path_or_fileobj, path_in_repo, repo_id, token):
    FakeHfApi.calls.append(("upload_file", repo_id, str(path_in_repo)))
    if FakeHfApi.fail:
        raise RuntimeError("upload failed")
    return path_in_repo


@pytest.fixture()
def fake_hub(monkeypatch):
    module = types.ModuleType("huggingface_hub")
    module.HfApi = FakeHfApi  # type: ignore[attr-defined]
    module.upload_file = fake_upload_file  # type: ignore[attr-defined]
    FakeHfApi.calls = []
    FakeHfApi.fail = False
    monkeypatch.setitem(sys.modules, "huggingface_hub", module)
    return module


class TestHuggingFacePublish:
    def test_no_token_is_graceful_noop(self, tmp_path, monkeypatch, fake_hub):
        monkeypatch.delenv("HF_TOKEN", raising=False)
        checkpoint = tmp_path / "c.pt"
        torch.save({}, checkpoint)
        assert resolve_hf_token() == ""
        assert upload_checkpoint("user/gambit-x", checkpoint) is False
        assert FakeHfApi.calls == []  # never touched the Hub

    def test_upload_with_token(self, tmp_path, monkeypatch, fake_hub):
        monkeypatch.setenv("HF_TOKEN", "tok")
        checkpoint = tmp_path / "c.pt"
        torch.save({"model_state": {}}, checkpoint)
        ok = upload_checkpoint("LanceAbuan/gambit-scratch", checkpoint, metadata={"tag": "t"})
        assert ok is True
        repos = [call[1] for call in FakeHfApi.calls if call[0] == "create_repo"]
        uploads = [call[1] for call in FakeHfApi.calls if call[0] == "upload_file"]
        assert repos == ["LanceAbuan/gambit-scratch"]
        assert uploads == ["LanceAbuan/gambit-scratch", "LanceAbuan/gambit-scratch"]

    def test_upload_failure_never_raises(self, tmp_path, monkeypatch, fake_hub):
        monkeypatch.setenv("HF_TOKEN", "tok")
        FakeHfApi.fail = True
        checkpoint = tmp_path / "c.pt"
        torch.save({}, checkpoint)
        assert upload_checkpoint("user/gambit-x", checkpoint) is False

    def test_missing_checkpoint_skips(self, tmp_path, monkeypatch, fake_hub):
        monkeypatch.setenv("HF_TOKEN", "tok")
        assert upload_checkpoint("user/gambit-x", tmp_path / "nope.pt") is False
        assert FakeHfApi.calls == []

    def test_pipeline_uploads_per_regime_repo(self, tmp_path, monkeypatch, fake_hub):
        monkeypatch.setenv("HF_TOKEN", "tok")
        summary = run_training(
            tiny_profile(iterations=1),
            run_id="hf-run",
            base_dir=tmp_path / "runs",
            data_dir=tmp_path / "data",
        )
        assert summary.checkpoints
        repos = [call[1] for call in FakeHfApi.calls if call[0] == "create_repo"]
        assert repos and all(r == "LanceAbuan/gambit-scratch" for r in repos)
