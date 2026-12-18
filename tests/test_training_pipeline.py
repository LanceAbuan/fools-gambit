"""End-to-end smoke: tiny profile produces checkpoint + ledger + metrics (<2 min CPU)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import json
import pickle
from pathlib import Path

import pytest
import torch

from training.heartbeat import HEARTBEAT_FILENAME, read_heartbeat
from training.journal import TrainingJournal
from training.ledger import ArenaLedger
from training.model import MODEL_TINY, GambitNet, ModelConfig
from training.pipeline import (
    SMOKE_PROFILE,
    ArenaConfig,
    LadderConfig,
    LRStepSchedule,
    TrainingProfile,
    encoder_version_for,
    run_training,
)
from training.regimes import get_regime


def test_smoke_run_produces_lineage_ledger_metrics(tmp_path):
    """WP-C slice 1 acceptance: the full loop end-to-end on CPU, tiny profile."""
    profile = SMOKE_PROFILE
    assert profile.name == "smoke"

    summary = run_training(
        profile,
        run_id="smoke-test",
        base_dir=tmp_path / "runs",
        data_dir=tmp_path / "data",
    )

    # 1. checkpoint files under runs/<regime>/<run-id>/checkpoints/
    run_root = tmp_path / "runs" / "scratch" / "smoke-test"
    assert run_root.is_dir()
    checkpoints = sorted((run_root / "checkpoints").glob("*.pt"))
    assert len(checkpoints) >= 2  # at least one per iteration
    assert len(summary.checkpoints) == len(checkpoints)

    # checkpoint content loads back into the same architecture
    data = torch.load(checkpoints[0], map_location="cpu", weights_only=False)
    assert data["regime"] == "scratch"
    assert data["run_id"] == "smoke-test"
    assert "model_state" in data and "config" in data

    # 2. run metadata with regime provenance (Â§5.2)
    meta = json.loads((run_root / "run.json").read_text(encoding="utf-8"))
    assert meta["regime"] == "scratch"
    assert meta["run_id"] == "smoke-test"
    effective = meta["effective_profile"]
    assert effective["name"] == profile.name
    assert effective["sims"] == profile.sims
    assert effective["effective_parallel_games"] == get_regime("scratch").parallel_games
    assert effective["replay_backend"] == "legacy"
    assert effective["encoder_version"] == 1
    assert meta["profile_signature"]["batch_size"] == profile.batch_size

    # 3. ledger has a baseline line + an arena line
    ledger = ArenaLedger(tmp_path / "data" / "arena.jsonl")
    rows = ledger.read()
    assert len(rows) >= 2
    assert rows[0]["checkpoint"] == summary.checkpoints[0]
    assert rows[0]["opponent"] == "none"  # first checkpoint = baseline champion
    assert rows[0]["kind"] == "baseline"  # Â§5.1: seed row, no games
    arena_row = rows[-1]
    for key in ("run_id", "regime", "checkpoint", "opponent", "games", "wins", "draws", "elo"):
        assert key in arena_row
    assert arena_row["games"] > 0
    assert arena_row["checkpoint"] == summary.checkpoints[-1]
    assert arena_row["kind"] == "arena"  # Â§5.1: kind='arena' on match rows

    # 4. metrics feed carries the contract keys
    metrics = json.loads((tmp_path / "data" / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["games_played"] == summary.games_played + summary.arena_games
    assert metrics["regime"] == "scratch"
    assert metrics["champion"] in summary.checkpoints
    assert isinstance(metrics["elo"], (int, float))
    assert 0.0 <= metrics["win_rate"] <= 1.0
    assert set(metrics["checkpoints"]) >= set(summary.checkpoints)

    # 5. champion pointer written for the next run's gate
    champion_pointer = tmp_path / "runs" / "scratch" / "champion.json"
    pointer = json.loads(champion_pointer.read_text(encoding="utf-8"))
    assert pointer["tag"] in summary.checkpoints
    assert pointer["checkpoint_path"].endswith(".pt")

    # smoke must be genuinely fast
    assert summary.elapsed_seconds < 120.0

    # OPS-001: the watchdog-facing heartbeat is written by the run and ends
    # in the terminal stage with the run identity.
    heartbeat = read_heartbeat(tmp_path / "data" / HEARTBEAT_FILENAME)
    assert heartbeat is not None
    assert heartbeat["run_id"] == "smoke-test"
    assert heartbeat["stage"] == "done"
    assert heartbeat["iteration"] == profile.iterations


def test_durability_checkpoint_without_gate(tmp_path):
    """checkpoint_every_iterations writes weights + resumable state even when
    the ladder snapshot is not due, and does NOT run the arena/gate."""
    from dataclasses import replace

    profile = replace(
        SMOKE_PROFILE,
        snapshot_every_iteration=False,
        checkpoint_every_iterations=1,
        ladder=replace(
            SMOKE_PROFILE.ladder, markers_minutes=(10_000.0,), repeat_every_minutes=10_000.0
        ),
    )
    run_training(profile, run_id="durable", base_dir=tmp_path / "runs", data_dir=tmp_path / "data")
    root = tmp_path / "runs" / "scratch" / "durable"
    assert list((root / "checkpoints").glob("*.pt")), "durability checkpoints written"
    assert list((root / "state").glob("*.pt")), "resumable state written"
    # The final iteration always runs the full snapshot/gate path; every earlier
    # one must have written a checkpoint WITHOUT a gate row.
    arena = tmp_path / "data" / "arena.jsonl"
    rows = ArenaLedger(arena).read() if arena.exists() else []
    gate_rows = [r for r in rows if r["run_id"] == "durable"]
    checkpoints = list((root / "checkpoints").glob("*.pt"))
    assert len(checkpoints) >= 2
    assert len(checkpoints) > len(gate_rows), "durability checkpoints outnumber gates"


def test_second_run_gates_against_first_champion(tmp_path):
    """The champion pointer from run 1 gates run 2 (arena actually runs)."""
    base = tmp_path / "runs"
    data = tmp_path / "data"
    first = run_training(SMOKE_PROFILE, run_id="run-1", base_dir=base, data_dir=data)
    assert first.champion is not None

    second = run_training(SMOKE_PROFILE, run_id="run-2", base_dir=base, data_dir=data)
    assert second.champion is not None
    rows = ArenaLedger(data / "arena.jsonl").read()
    # run-1: baseline + arena; run-2: arena vs the surviving champion
    assert len(rows) >= 4
    run2_rows = [r for r in rows if r["run_id"] == "run-2"]
    assert len(run2_rows) >= 1
    assert run2_rows[0]["opponent"] in first.checkpoints or run2_rows[0]["opponent"] == "none"


def test_regime_config_flows_into_run(tmp_path):
    """Regime stays a swappable config: a different regime name gives its own lineage."""
    from dataclasses import replace

    profile = replace(SMOKE_PROFILE, regime="hybrid")
    summary = run_training(profile, run_id="hybrid-run", base_dir=tmp_path / "runs",
                           data_dir=tmp_path / "data")
    assert (tmp_path / "runs" / "hybrid" / "hybrid-run").is_dir()
    assert summary.regime == "hybrid"
    meta = json.loads(
        (tmp_path / "runs" / "hybrid" / "hybrid-run" / "run.json").read_text(encoding="utf-8")
    )
    assert meta["config_hash"] is not None
    assert get_regime("hybrid").data_source == "hybrid"


def test_temperature_plies_is_a_bounded_profile_field():
    from training.pipeline import NIGHT_V2_PROFILE, SMOKE_PROFILE, TrainingProfile

    assert NIGHT_V2_PROFILE.temperature_plies == 30
    assert min(SMOKE_PROFILE.temperature_plies, SMOKE_PROFILE.max_plies) == SMOKE_PROFILE.max_plies
    with pytest.raises(ValueError, match="temperature_plies"):
        TrainingProfile(name="bad", model=SMOKE_PROFILE.model, temperature_plies=-1)


def test_parallel_games_profile_override_is_bounded():
    from training.pipeline import TrainingProfile
    from training.regimes import MAX_PARALLEL_GAMES

    for bad in (0, MAX_PARALLEL_GAMES + 1):
        with pytest.raises(ValueError, match="parallel_games"):
            TrainingProfile(name="bad-par", model=MODEL_TINY, parallel_games=bad)
    ok = TrainingProfile(name="ok-par", model=MODEL_TINY, parallel_games=MAX_PARALLEL_GAMES)
    assert ok.parallel_games == MAX_PARALLEL_GAMES


def test_rust_workers_profile_requires_v2_encoder():
    with pytest.raises(ValueError, match="rust_workers"):
        TrainingProfile(
            name="v1-rust-workers",
            model=MODEL_TINY,
            selfplay_backend="rust_workers",
        )


def test_champion_pointer_rejects_malformed_json_payloads(tmp_path):
    from training.pipeline import _load_champion_pointer

    pointer = tmp_path / "champion.json"
    pointer.write_text("[]", encoding="utf-8")
    assert _load_champion_pointer(pointer) is None
    payload_path = tmp_path / "ckpt.pt"
    payload_path.write_bytes(b"x")
    pointer.write_text(
        json.dumps({"checkpoint_path": str(payload_path), "elo": "bad"}),
        encoding="utf-8",
    )
    assert _load_champion_pointer(pointer) is None
    for non_finite in (float("nan"), float("inf")):
        pointer.write_text(
            json.dumps({"checkpoint_path": str(payload_path), "elo": non_finite}),
            encoding="utf-8",
        )
        assert _load_champion_pointer(pointer) is None


def test_v2_profile_rejects_rust_search_bridge():
    from dataclasses import replace

    from training.pipeline import NIGHT_V2_PROFILE, TrainingProfile

    with pytest.raises(ValueError, match="v2 encoder"):
        TrainingProfile(
            name="v2-rust",
            model=NIGHT_V2_PROFILE.model,
            search_backend="rust",
        )
    with pytest.raises(ValueError, match="v2 encoder"):
        replace(
            NIGHT_V2_PROFILE,
            ladder=replace(
                NIGHT_V2_PROFILE.ladder,
                arena=replace(NIGHT_V2_PROFILE.ladder.arena, search_backend="rust"),
            ),
        )


def test_trainer_bootstraps_missing_frozen_eval_set(tmp_path):
    """Night-v2 enables eval_every but a fresh run has no eval_set.npz yet:
    the pipeline must freeze one from the replay buffer and journal its hash."""
    from dataclasses import replace

    profile = replace(
        SMOKE_PROFILE,
        name="eval-bootstrap",
        regime="scratch",
        eval_every=1,
        eval_set_path=None,
    )
    run_training(
        profile,
        run_id="eval-bootstrap",
        base_dir=tmp_path / "runs",
        data_dir=tmp_path / "data",
    )
    run_root = tmp_path / "runs" / profile.regime / "eval-bootstrap"
    evalset = run_root / "eval_set.npz"
    manifest_path = run_root / "eval_set.npz.manifest.json"
    assert evalset.is_file()
    assert manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["provenance"]["source"] == "replay_buffer"
    assert manifest["provenance"]["run_id"] == "eval-bootstrap"
    assert manifest["count"] >= 1
    events = TrainingJournal(tmp_path / "data" / "train_log.jsonl").read()
    evals = [event for event in events if event["kind"] == "eval"]
    assert evals, "eval cadence must journal frozen eval-set scores"
    assert evals[0]["eval_set_sha256"] == manifest["sha256"]
    assert evals[0]["run_id"] == "eval-bootstrap"
    assert evals[0]["regime"] == "scratch"


class TestWPAThroughputKnobs:
    """WP-A: night-v2 profile + resume-stable step-decay LR schedule."""

    def test_night_v2_profile_values(self):
        """The exact acceptance assertion from the WP-A spec."""
        from training.pipeline import NIGHT_V2_PROFILE as p

        assert (p.parallel_games, p.sims, p.train_steps, p.batch_size) == (32, 600, 96, 512)
        assert p.min_examples == 128
        assert p.name == "night-v2"

    def test_night_profile_untouched(self):
        """The live run's profile stays byte-identical (resume safety): the
        v2 knobs live ONLY on NIGHT_V2_PROFILE."""
        from training.pipeline import NIGHT_PROFILE

        assert NIGHT_PROFILE.name == "night"
        assert (NIGHT_PROFILE.parallel_games, NIGHT_PROFILE.sims) == (16, 400)
        assert (NIGHT_PROFILE.train_steps, NIGHT_PROFILE.batch_size) == (64, 256)
        assert NIGHT_PROFILE.min_examples == 64
        assert NIGHT_PROFILE.lr_schedule is None
        # arena unchanged: 128 sims / 16 games (section 5.1)
        assert NIGHT_PROFILE.ladder.arena.num_simulations == 128
        assert NIGHT_PROFILE.ladder.arena.games == 16

    def test_night_v2_parallel_games_at_regime_cap(self):
        """32 sits exactly at MAX_PARALLEL_GAMES â€” no regime change needed."""
        from training.pipeline import NIGHT_V2_PROFILE
        from training.regimes import MAX_PARALLEL_GAMES

        assert NIGHT_V2_PROFILE.parallel_games == MAX_PARALLEL_GAMES == 32

    def test_night_v3_profile_optimizations(self):
        """Night-v3 keeps resume-safe v2 untouched and turns on the optimizations."""
        from training.pipeline import NIGHT_V2_PROFILE
        from training.pipeline import NIGHT_V3_PROFILE as p

        assert p.name == "night-v3"
        # Full-strength self-play and hardware-friendly backend remain enabled.
        assert (p.sims, p.selfplay_backend, p.parallel_games) == (600, "rust_workers", 32)
        assert p.use_fastpath is True
        # EMA shadow is used by gates/exports after warmup.
        assert p.ema_decay == 0.999
        assert p.ema_min_iteration == 20
        # Less replay reuse and less frequent gates.
        assert p.train_steps == 64
        assert p.buffer_size == 40_000
        assert p.gate_every_iterations == 20
        assert p.ladder.markers_minutes == (720.0,)
        assert p.ladder.repeat_every_minutes == 720.0
        # v2 remains byte-identical for the live resumed run.
        assert NIGHT_V2_PROFILE.name == "night-v2"
        assert NIGHT_V2_PROFILE.ema_decay == 0.0
        assert NIGHT_V2_PROFILE.train_steps == 96
        assert NIGHT_V2_PROFILE.ladder.markers_minutes == (180.0,)

    def test_cli_night_v3_profile_builds(self):
        """`--profile night-v3` is launchable through the training CLI."""
        import importlib.util
        from pathlib import Path

        path = Path(__file__).resolve().parents[1] / "scripts" / "train.py"
        spec = importlib.util.spec_from_file_location("_train_cli_v3", path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        args = module.build_parser().parse_args(["--profile", "night-v3"])
        profile = module.build_profile(args)
        assert profile.name == "night-v3"
        assert profile.ema_decay == 0.999
        assert profile.train_steps == 64

    def test_lr_schedule_rungs(self):
        """199 -> 1e-3, 200 -> 5e-4, 400 -> 2.5e-4 (x0.5 per milestone)."""
        from training.pipeline import LRStepSchedule

        schedule = LRStepSchedule(milestones=(200, 400, 600, 800), gamma=0.5)
        assert schedule.lr_at(199, 1e-3) == pytest.approx(1e-3)
        assert schedule.lr_at(200, 1e-3) == pytest.approx(5e-4)
        assert schedule.lr_at(201, 1e-3) == pytest.approx(5e-4)
        assert schedule.lr_at(399, 1e-3) == pytest.approx(5e-4)
        assert schedule.lr_at(400, 1e-3) == pytest.approx(2.5e-4)
        assert schedule.lr_at(799, 1e-3) == pytest.approx(1.25e-4)
        assert schedule.lr_at(800, 1e-3) == pytest.approx(6.25e-5)

    def test_lr_schedule_resume_from_350_lands_on_right_rung(self):
        """Resume stability: the rung depends only on the ABSOLUTE iteration,
        so a run resumed at 350 gets the same LR it never stopped for."""
        from training.pipeline import LRStepSchedule

        schedule = LRStepSchedule(milestones=(200, 400, 600, 800), gamma=0.5)
        assert schedule.lr_at(350, 1e-3) == pytest.approx(5e-4)

    def test_lr_schedule_validation(self):
        from training.pipeline import LRStepSchedule

        with pytest.raises(ValueError):
            LRStepSchedule(milestones=(400, 200))  # not increasing
        with pytest.raises(ValueError):
            LRStepSchedule(milestones=(200, 200))  # not unique
        with pytest.raises(ValueError):
            LRStepSchedule(milestones=(200,), gamma=1.5)

    def test_trainer_loop_applies_schedule_per_iteration(self, tmp_path):
        """The loop's LR follows the schedule rungs; the journal records it."""
        profile = TrainingProfile(
            name="lr-sched",
            model=MODEL_TINY,
            regime="scratch",
            iterations=3,
            games_per_iteration=2,
            max_plies=4,
            sims=2,
            train_steps=2,
            batch_size=8,
            min_examples=4,
            buffer_size=1000,
            ladder=LadderConfig(arena=ArenaConfig(num_simulations=2, max_plies=4, games=2)),
            seed=0,
            snapshot_every_iteration=True,
            parallel_games=1,
            lr_schedule=LRStepSchedule(milestones=(1, 2), gamma=0.5),
        )
        summary = run_training(profile, run_id="lr-sched", base_dir=tmp_path / "runs",
                               data_dir=tmp_path / "data")
        assert summary.iterations_completed == 3
        events = TrainingJournal(tmp_path / "data" / "train_log.jsonl").read()
        iteration_events = [e for e in events if e["kind"] == "iteration"]
        lrs = [float(e["lr"]) for e in iteration_events]
        assert lrs == [pytest.approx(1e-3), pytest.approx(5e-4), pytest.approx(2.5e-4)]

    def test_trainer_loop_constant_lr_without_schedule(self, tmp_path):
        """Default profiles keep the regime's constant LR (flag-off parity)."""
        profile = TrainingProfile(
            name="lr-const",
            model=MODEL_TINY,
            regime="scratch",
            iterations=2,
            games_per_iteration=2,
            max_plies=4,
            sims=2,
            train_steps=2,
            batch_size=8,
            min_examples=4,
            buffer_size=1000,
            ladder=LadderConfig(arena=ArenaConfig(num_simulations=2, max_plies=4, games=2)),
            seed=0,
            snapshot_every_iteration=True,
            parallel_games=1,
        )
        run_training(profile, run_id="lr-const", base_dir=tmp_path / "runs",
                     data_dir=tmp_path / "data")
        events = TrainingJournal(tmp_path / "data" / "train_log.jsonl").read()
        lrs = [float(e["lr"]) for e in events if e["kind"] == "iteration"]
        assert lrs == [pytest.approx(1e-3), pytest.approx(1e-3)]

    def test_profile_signature_carries_lr_schedule(self):
        from training.pipeline import NIGHT_PROFILE, NIGHT_V2_PROFILE, LRStepSchedule
        from training.resume import profile_signature

        assert profile_signature(NIGHT_PROFILE)["lr_schedule"] is None
        sig = profile_signature(NIGHT_V2_PROFILE)
        assert sig["lr_schedule"] == {"milestones": [200, 400, 600, 800], "gamma": 0.5}
        # round-trips through from_dict
        schedule = LRStepSchedule.from_dict(sig["lr_schedule"])  # type: ignore[arg-type]
        assert schedule == NIGHT_V2_PROFILE.lr_schedule
        # Measurement/search identity rides in the signature (additive keys).
        assert sig["search_backend"] == "python"
        assert sig["selfplay_backend"] == "rust_workers"
        assert sig["eval_every"] == 1
        assert sig["eval_set_path"] is None
        assert sig["lr_warmup_steps"] == 0
        assert sig["lr_cosine"] is False
        assert sig["base_lr"] == pytest.approx(3e-4)
        assert sig["archive_games"] is False
        ladder_sig = sig["ladder"]
        assert ladder_sig["screen_games"] == 0
        assert ladder_sig["confirm_games"] == 0
        assert ladder_sig["sprt_alpha"] == pytest.approx(0.05)
        assert ladder_sig["promote_rd_cap"] == 150.0
        assert ladder_sig["arena_num_simulations"] == 96
        assert ladder_sig["arena_search_backend"] == "python"
        assert ladder_sig["arena_sprt_early_stop"] is False

    def test_cli_night_v2_profile_builds(self):
        """`--profile night-v2` is launchable: the CLI builds the v2 profile."""
        import importlib.util

        script = Path(__file__).resolve().parent.parent / "scripts" / "train.py"
        spec = importlib.util.spec_from_file_location("train_cli_under_test", script)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        args = module.build_parser().parse_args(["--profile", "night-v2"])
        profile = module.build_profile(args)
        assert profile.name == "night-v2"
        assert (profile.parallel_games, profile.sims) == (32, 600)
        assert (profile.train_steps, profile.batch_size, profile.min_examples) == (96, 512, 128)
        assert profile.lr_schedule is not None
        assert profile.lr_schedule.lr_at(200, 1e-3) == pytest.approx(5e-4)
        # smoke profile untouched by the refactor
        smoke_args = module.build_parser().parse_args(["--profile", "smoke"])
        smoke = module.build_profile(smoke_args)
        assert smoke.name == "smoke" and smoke.model == MODEL_TINY


class TestWPBEncoderStamping:
    """WP-B: encoder-version stamps on checkpoint metadata + journal records."""

    def testencoder_version_for_known_plane_counts(self):
        from training.encoder import ENCODER_VERSION, NUM_PLANES, NUM_PLANES_V2

        assert encoder_version_for(NUM_PLANES) == 1
        assert encoder_version_for(NUM_PLANES_V2) == ENCODER_VERSION == 2
        assert NUM_PLANES_V2 == 104
        with pytest.raises(ValueError):
            encoder_version_for(32)

    def test_checkpoint_metadata_stamps_encoder_layout(self, tmp_path):
        from training.pipeline import _save_checkpoint

        v1 = GambitNet(MODEL_TINY)
        ckpt = tmp_path / "v1.pt"
        _save_checkpoint(v1, ckpt, "tag-1", "scratch", "run", 1, 1)
        data = torch.load(ckpt, map_location="cpu", weights_only=False)
        assert data["in_channels"] == 29
        assert data["encoder_version"] == 1

        # A v2-shaped model (104 input planes) stamps version 2 automatically.
        v2 = GambitNet(ModelConfig(in_channels=104, num_blocks=1, filters=8, value_channels=8, value_fc=16))
        ckpt2 = tmp_path / "v2.pt"
        _save_checkpoint(v2, ckpt2, "tag-2", "scratch", "run", 2, 1)
        data2 = torch.load(ckpt2, map_location="cpu", weights_only=False)
        assert data2["in_channels"] == 104
        assert data2["encoder_version"] == 2

    def test_journal_records_stamp_encoder_version(self, tmp_path):
        summary = run_training(
            SMOKE_PROFILE,
            run_id="stamp-test",
            base_dir=tmp_path / "runs",
            data_dir=tmp_path / "data",
        )
        assert summary.iterations_completed >= 1
        events = [
            json.loads(line)
            for line in (tmp_path / "data" / "train_log.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert events, "journal produced no events"
        stamped = [e for e in events if e.get("kind") in ("iteration", "arena")]
        assert stamped, "no iteration/arena journal events"
        # The smoke model is 29-plane: the honest stamp is v1.
        assert all(e["encoder_version"] == 1 for e in stamped)


class TestWPCValueHead:
    """WP-C: value_head config flag â€” checkpoint stamping + loader branching."""

    WDL_TINY = ModelConfig(num_blocks=2, filters=32, value_head="wdl")

    def test_checkpoint_metadata_stamps_value_head(self, tmp_path):
        from training.pipeline import _save_checkpoint

        scalar = GambitNet(MODEL_TINY)
        ckpt = tmp_path / "scalar.pt"
        _save_checkpoint(scalar, ckpt, "tag-scalar", "scratch", "run", 1, 1)
        data = torch.load(ckpt, map_location="cpu", weights_only=False)
        assert data["value_head"] == "scalar"
        assert data["config"]["value_head"] == "scalar"

        wdl = GambitNet(self.WDL_TINY)
        ckpt2 = tmp_path / "wdl.pt"
        _save_checkpoint(wdl, ckpt2, "tag-wdl", "scratch", "run", 2, 1)
        data2 = torch.load(ckpt2, map_location="cpu", weights_only=False)
        assert data2["value_head"] == "wdl"
        assert data2["config"]["value_head"] == "wdl"

    def test_champion_loader_branches_on_value_head(self, tmp_path):
        """A wdl checkpoint rebuilds the 3-logit head; a pre-WP-C scalar
        checkpoint (config dict WITHOUT the key) loads exactly as before."""
        from training.pipeline import _load_champion, _save_checkpoint

        device = torch.device("cpu")
        wdl = GambitNet(self.WDL_TINY)
        wdl_ckpt = tmp_path / "ckpt-000001-0001.pt"
        _save_checkpoint(wdl, wdl_ckpt, "ckpt-000001-0001", "scratch", "run", 1, 1)
        loaded = _load_champion(wdl_ckpt, device)
        assert loaded is not None
        model, tag, _elo = loaded
        assert tag == "ckpt-000001-0001"
        assert model.config.value_head == "wdl"
        with torch.no_grad():
            _policy, value = model(torch.randn(2, MODEL_TINY.in_channels, 8, 8))
        assert value.shape == (2, 3)

        # Pre-WP-C checkpoint: config dict lacks value_head entirely.
        legacy_ckpt = tmp_path / "ckpt-000002-0002.pt"
        torch.save(
            {
                "model_state": GambitNet(MODEL_TINY).state_dict(),
                "config": {k: v for k, v in MODEL_TINY.to_dict().items() if k != "value_head"},
                "tag": "ckpt-000002-0002",
            },
            legacy_ckpt,
        )
        loaded_legacy = _load_champion(legacy_ckpt, device)
        assert loaded_legacy is not None
        legacy_model = loaded_legacy[0]
        assert legacy_model.config.value_head == "scalar"
        with torch.no_grad():
            _policy, scalar = legacy_model(torch.randn(2, MODEL_TINY.in_channels, 8, 8))
        assert scalar.shape == (2,)

    def test_wdl_model_trains_end_to_end(self, tmp_path):
        """The optimize loop's wdl branch (cross-entropy, no MSE) runs the
        full loop: checkpoints carry the wdl stamp, journal keeps value_loss."""
        profile = TrainingProfile(
            name="wdl-smoke",
            model=self.WDL_TINY,
            regime="scratch",
            iterations=2,
            games_per_iteration=2,
            max_plies=6,
            sims=2,
            train_steps=2,
            batch_size=8,
            min_examples=4,
            buffer_size=1000,
            ladder=LadderConfig(arena=ArenaConfig(num_simulations=2, max_plies=6, games=2)),
            seed=0,
            snapshot_every_iteration=True,
            parallel_games=1,
        )
        summary = run_training(profile, run_id="wdl-e2e", base_dir=tmp_path / "runs",
                               data_dir=tmp_path / "data")
        assert summary.iterations_completed == 2
        ckpt = tmp_path / "runs" / "scratch" / "wdl-e2e" / "checkpoints" / f"{summary.checkpoints[0]}.pt"
        data = torch.load(ckpt, map_location="cpu", weights_only=False)
        assert data["value_head"] == "wdl"
        events = [
            json.loads(line)
            for line in (tmp_path / "data" / "train_log.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        iteration_events = [e for e in events if e["kind"] == "iteration"]
        assert iteration_events
        assert all(e["value_loss"] is not None for e in iteration_events)


class TestChampionLoading:
    def test_load_champion_preserves_rng_and_rejects_bad_config(self, tmp_path):
        from training.pipeline import _load_champion

        model = GambitNet(MODEL_TINY)
        good = tmp_path / "good.pt"
        torch.save(
            {
                "config": model.config.to_dict(),
                "model_state": model.state_dict(),
                "tag": "good",
                "elo": 800.0,
            },
            good,
        )
        torch.manual_seed(123)
        before = torch.random.get_rng_state()
        assert _load_champion(good, torch.device("cpu")) is not None
        assert torch.equal(before, torch.random.get_rng_state())

        bad = tmp_path / "bad.pt"
        torch.save({"config": {"not_a_model": True}, "model_state": {}}, bad)
        assert _load_champion(bad, torch.device("cpu")) is None

        bad_elo = tmp_path / "bad-elo.pt"
        torch.save(
            {
                "config": model.config.to_dict(),
                "model_state": model.state_dict(),
                "elo": "not-a-number",
            },
            bad_elo,
        )
        assert _load_champion(bad_elo, torch.device("cpu")) is None


class TestTRN007AtomicCheckpoint:
    """TRN-007: checkpoint writes are atomic (temp sibling) and reload-verified."""

    def test_checkpoint_write_uses_temp_sibling_and_reloads(self, tmp_path, monkeypatch):
        from training.pipeline import _save_checkpoint

        model = GambitNet(MODEL_TINY)
        ckpt = tmp_path / "checkpoints" / "ckpt-000001-0001.pt"
        seen: dict[str, object] = {}
        real_save = torch.save

        def spy_save(payload, fh, *args, **kwargs):
            seen["tmp_name"] = getattr(fh, "name", None)
            return real_save(payload, fh, *args, **kwargs)

        monkeypatch.setattr(torch, "save", spy_save)
        _save_checkpoint(model, ckpt, ckpt.stem, "scratch", "run", 1, 1)

        tmp = ckpt.with_name(ckpt.name + ".tmp")
        assert Path(str(seen["tmp_name"])) == tmp
        assert ckpt.is_file()
        assert not tmp.exists()
        data = torch.load(ckpt, map_location="cpu", weights_only=False)
        assert data["tag"] == ckpt.stem
        assert data["step"] == 1 and data["games"] == 1

        # A torn write must be rejected by reload verification before it can
        # replace the last valid checkpoint. The old artifact survives.
        original = ckpt.read_bytes()

        def torn_save(payload, fh, *args, **kwargs):
            fh.write(b"torn")

        monkeypatch.setattr(torch, "save", torn_save)
        with pytest.raises((ValueError, RuntimeError, EOFError, pickle.UnpicklingError)):
            _save_checkpoint(model, ckpt, ckpt.stem, "scratch", "run", 2, 2)
        assert ckpt.read_bytes() == original
        assert not tmp.exists()

    def test_champion_pointer_write_is_atomic(self, tmp_path):
        from training.pipeline import _save_champion

        model = GambitNet(MODEL_TINY)
        ckpt = tmp_path / "checkpoints" / "ckpt-000001-0001.pt"
        pointer = tmp_path / "champion.json"
        _save_champion(
            pointer,
            model,
            tag=ckpt.stem,
            elo=812.5,
            run_id="run",
            checkpoint_path=ckpt,
        )
        assert json.loads(pointer.read_text(encoding="utf-8"))["tag"] == ckpt.stem
        assert not pointer.with_name(pointer.name + ".tmp").exists()


def test_iteration_cadence_gate_does_not_crash(tmp_path):
    """gate_every_iterations must reach the gate without crashing.

    The cadence gate assigned `due = True` over the marker list, then the
    snapshot path evaluated `max([elapsed_minutes, *due])` -> TypeError.
    NIGHT_V2_PROFILE sets gate_every_iterations=20, so the first cadence
    gate (iteration 20) crashed before the gate checkpoint, and resume
    replayed the same iteration forever.
    """
    from dataclasses import replace

    profile = replace(
        SMOKE_PROFILE,
        gate_every_iterations=1,
        snapshot_every_iteration=False,
        ladder=replace(
            SMOKE_PROFILE.ladder,
            markers_minutes=(10_000.0,),
            repeat_every_minutes=10_000.0,
        ),
    )
    summary = run_training(
        profile,
        run_id="iter-gate",
        base_dir=tmp_path / "runs",
        data_dir=tmp_path / "data",
    )
    # The gate path (checkpoint + arena + ledger row) executed: the old
    # crash happened before any of it, and resume looped on it forever.
    # Assert via the summary, not a hardcoded run path - other tests in
    # the suite may redirect the runs/data dirs.
    assert summary.iterations_completed == profile.iterations
    assert summary.checkpoints, "gate checkpoint recorded"
    assert summary.arena_games > 0, "gate arena ran"


def test_ema_eval_copy_is_built_lazily(tmp_path, monkeypatch):
    """The EMA deepcopy/apply must only run when an iteration uses it."""
    from dataclasses import replace

    from training.ema import EmaWeights

    calls = {"apply_to": 0}
    original = EmaWeights.apply_to

    def counting_apply(self, target):
        calls["apply_to"] += 1
        return original(self, target)

    monkeypatch.setattr(EmaWeights, "apply_to", counting_apply)
    profile = replace(
        SMOKE_PROFILE,
        ema_decay=0.9,
        ema_min_iteration=0,
        snapshot_every_iteration=False,
        checkpoint_every_iterations=0,
        ladder=replace(
            SMOKE_PROFILE.ladder,
            markers_minutes=(10_000.0,),
            repeat_every_minutes=10_000.0,
        ),
    )
    run_training(
        profile,
        run_id="lazy-ema",
        base_dir=tmp_path / "runs",
        data_dir=tmp_path / "data",
    )

    # Only the final iteration takes the snapshot/gate path; earlier
    # iterations have no checkpoint/export/gate to consume the copy.
    assert calls["apply_to"] == 1


def test_ema_decay_is_validated():
    from dataclasses import replace

    with pytest.raises(ValueError, match="ema_decay"):
        replace(SMOKE_PROFILE, ema_decay=1.0)
    with pytest.raises(ValueError, match="ema_decay"):
        replace(SMOKE_PROFILE, ema_decay=-0.1)
    with pytest.raises(ValueError, match="ema_min_iteration"):
        replace(SMOKE_PROFILE, ema_min_iteration=-1)
    assert replace(SMOKE_PROFILE, ema_decay=0.999).ema_decay == 0.999


def test_run_training_disables_fastpath_for_python_profile(tmp_path):
    pytest.importorskip("gambit_core")
    from dataclasses import replace

    from training.fastpath import disable_fastpath, enable_fastpath, fastpath_enabled

    enable_fastpath()
    try:
        profile = replace(SMOKE_PROFILE, use_fastpath=False, iterations=1)
        run_training(
            profile,
            run_id="no-fastpath",
            base_dir=tmp_path / "runs",
            data_dir=tmp_path / "data",
        )
        assert fastpath_enabled() is False
    finally:
        disable_fastpath()


def test_apply_gate_pending_is_idempotent(tmp_path):
    import torch

    from training.journal import TrainingJournal
    from training.ledger import ArenaLedger, LedgerEntry, MetricsWriter
    from training.model import GambitNet
    from training.pipeline import _apply_gate_pending, _save_checkpoint

    checkpoint = tmp_path / "ckpt-1.pt"
    _save_checkpoint(GambitNet(MODEL_TINY), checkpoint, "ckpt-1", "scratch", "run", 1, 1)
    ledger = ArenaLedger(tmp_path / "arena.jsonl")
    metrics = MetricsWriter(tmp_path / "metrics.json")
    journal = TrainingJournal(tmp_path / "journal.jsonl")
    champion_file = tmp_path / "champion.json"
    entry = LedgerEntry(
        run_id="run",
        regime="scratch",
        checkpoint="ckpt-1",
        opponent="none",
        games=0,
        wins=0,
        draws=0,
        elo=800.0,
        kind="baseline",
        promoted=True,
    )
    pending = {
        "iteration": 0,
        "run_id": "run",
        "ledger_entry": entry.to_dict(),
        "journal_event": {
            "kind": "arena",
            "run_id": "run",
            "regime": "scratch",
            "iteration": 0,
            "checkpoint": "ckpt-1",
            "opponent": "none",
        },
        "champion": {
            "tag": "ckpt-1",
            "checkpoint_path": str(checkpoint),
            "elo": 800.0,
            "glicko": None,
            "run_id": "run",
        },
        "metrics": {"elo": 800.0, "games_played": 1, "champion": "ckpt-1"},
    }
    for _ in range(2):
        _apply_gate_pending(
            pending,
            ledger=ledger,
            metrics=metrics,
            journal=journal,
            champion_file=champion_file,
            device=torch.device("cpu"),
        )
    assert len(ledger.read()) == 1
    assert len([e for e in journal.read() if e.get("kind") == "arena"]) == 1
    assert metrics.read()["champion"] == "ckpt-1"
    assert champion_file.is_file()
    journal.close()


def test_apply_gate_pending_rejects_non_finite_elo_before_side_effects(tmp_path):
    import torch

    from training.journal import TrainingJournal
    from training.ledger import ArenaLedger, LedgerEntry, MetricsWriter
    from training.model import GambitNet
    from training.pipeline import _apply_gate_pending, _save_checkpoint

    checkpoint = tmp_path / "ckpt-1.pt"
    _save_checkpoint(GambitNet(MODEL_TINY), checkpoint, "ckpt-1", "scratch", "run", 1, 1)
    ledger = ArenaLedger(tmp_path / "arena.jsonl")
    metrics = MetricsWriter(tmp_path / "metrics.json")
    journal = TrainingJournal(tmp_path / "journal.jsonl")
    champion_file = tmp_path / "champion.json"
    entry = LedgerEntry(
        run_id="run",
        regime="scratch",
        checkpoint="ckpt-1",
        opponent="none",
        games=0,
        wins=0,
        draws=0,
        elo=800.0,
        kind="baseline",
        promoted=True,
    )
    pending = {
        "iteration": 0,
        "run_id": "run",
        "ledger_entry": entry.to_dict(),
        "journal_event": None,
        "champion": {
            "tag": "ckpt-1",
            "checkpoint_path": str(checkpoint),
            "elo": float("nan"),
            "glicko": None,
            "run_id": "run",
        },
        "metrics": {"elo": 800.0},
    }
    with pytest.raises(ValueError, match="non-finite champion elo"):
        _apply_gate_pending(
            pending,
            ledger=ledger,
            metrics=metrics,
            journal=journal,
            champion_file=champion_file,
            device=torch.device("cpu"),
        )
    assert ledger.read() == []
    assert not champion_file.exists()
    assert not metrics.path.exists()
    journal.close()


def test_legacy_trainer_push_checkpoint_uses_utc(tmp_path, monkeypatch):
    from training import trainer as trainer_mod

    trainer_obj = object.__new__(trainer_mod.Trainer)
    trainer_obj.step = 1
    trainer_obj.games_played = 2
    trainer_obj.buffer = []
    trainer_obj.loss = 0.5
    trainer_obj.policy_loss = 0.4
    trainer_obj.value_loss = 0.6
    trainer_obj.last_game_pgn = "1. e4 *"
    trainer_obj.last_game_result = "*"
    monkeypatch.setattr(trainer_mod, "LOCAL_MODEL_DIR", str(tmp_path))
    (tmp_path / "checkpoint.pt").write_bytes(b"checkpoint")
    captured = {}

    def fake_push(path, metadata=None):
        captured["path"] = path
        captured["metadata"] = metadata
        return "ok"

    monkeypatch.setattr(trainer_mod, "push_to_hf", fake_push)
    assert trainer_obj.push_checkpoint() == "ok"
    assert captured["metadata"]["pushed_at"].endswith("+00:00")


def test_unique_checkpoint_tag_never_overwrites_existing(tmp_path):
    from training.pipeline import _unique_checkpoint_tag

    checkpoints = tmp_path / "checkpoints"
    checkpoints.mkdir()
    base = "ckpt-000002-0002"
    assert _unique_checkpoint_tag(checkpoints, base, 4) == base
    (checkpoints / f"{base}.pt").write_bytes(b"old")
    first = _unique_checkpoint_tag(checkpoints, base, 4)
    assert first == f"{base}-i0004"
    (checkpoints / f"{first}.pt").write_bytes(b"old")
    second = _unique_checkpoint_tag(checkpoints, base, 4)
    assert second == f"{base}-i0004-2"
    assert (
        _unique_checkpoint_tag(checkpoints, base, 4, taken=[base, first, second])
        == f"{base}-i0004-3"
    )
