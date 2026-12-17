"""Round-10 training review regression tests (focused, static/CPU)."""
from __future__ import annotations

import base64
import importlib.util
import pathlib
import random
import sys

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))

import chess
import numpy as np
import pytest
import torch

from training.model import MODEL_TINY, GambitNet


def _minimal_record(worker_id="w0"):
    policy = np.zeros(4672, dtype=np.float32)
    policy[0] = 1.0
    return {
        "schema": "gambit.selfplay.v2",
        "encoding": "f32.le.b64",
        "weight_version": 1,
        "worker_id": worker_id,
        "seed": 1,
        "opening_seed": None,
        "sims": 0,
        "max_plies": 1,
        "temperature": 0.0,
        "temperature_plies": 0,
        "opening_fen": chess.STARTING_FEN,
        "result": "1/2-1/2",
        "termination": "game-over",
        "ucis": ["e2e4"],
        "moves": ["e4"],
        "fens": ["rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"],
        "ply_count": 1,
        "examples": [
            {
                "board_tensor_b64": base64.b64encode(
                    np.zeros((104, 8, 8), dtype="<f4").tobytes()
                ).decode(),
                "policy_b64": base64.b64encode(policy.astype("<f4").tobytes()).decode(),
                "value": 0.0,
            }
        ],
    }


def test_resume_identity_error_is_raised_for_strict_mismatch():
    from training.pipeline import TrainingProfile
    from training.resume import (
        ResumeIdentityError,
        profile_signature,
        validate_profile_signature,
    )

    sig = profile_signature(TrainingProfile(name="r10-sig", model=MODEL_TINY))
    changed = dict(sig)
    changed["batch_size"] = int(sig["batch_size"]) + 1
    with pytest.raises(ResumeIdentityError, match="batch_size"):
        validate_profile_signature(changed, sig)
    assert issubclass(ResumeIdentityError, ValueError)


def test_resume_profile_mismatch_does_not_fall_back_to_older_state(tmp_path):
    from dataclasses import replace

    from training.pipeline import SMOKE_PROFILE, run_training

    runs = tmp_path / "runs"
    data = tmp_path / "data"
    profile = replace(SMOKE_PROFILE, iterations=1, parallel_games=1)
    run_training(profile, run_id="r10-identity", base_dir=runs, data_dir=data)
    state_dir = runs / "scratch" / "r10-identity" / "state"
    valid = max(state_dir.glob("state-*.pt"))
    payload = torch.load(valid, map_location="cpu", weights_only=False)
    payload["profile_signature"] = dict(payload["profile_signature"])
    payload["profile_signature"]["batch_size"] = int(
        payload["profile_signature"]["batch_size"]
    ) + 1
    torch.save(payload, state_dir / "state-999999.pt")
    with pytest.raises(ValueError, match="batch_size"):
        run_training(
            replace(profile, iterations=2),
            run_id="r10-identity",
            base_dir=runs,
            data_dir=data,
            resume=True,
        )


class _SideValueEvaluator:
    """Root value -1 for White to move, +1 for Black to move."""

    def evaluate(self, boards):
        logits = np.zeros((len(boards), 4672), dtype=np.float32)
        values = np.array(
            [-1.0 if board.turn == chess.WHITE else 1.0 for board in boards],
            dtype=np.float32,
        )
        return logits, values


def test_self_play_resign_streak_survives_opponent_turns():
    from training.selfplay import SearchConfig, SelfPlayConfig, self_play_game

    config = SelfPlayConfig(
        search=SearchConfig(num_simulations=2, root_noise=False),
        max_plies=8,
        temperature_plies=0,
        resign_enabled=True,
        resign_min_ply=1,
        resign_threshold=-0.5,
        resign_consecutive=2,
    )
    result = self_play_game(
        _SideValueEvaluator(), config, rng=np.random.default_rng(0)
    )
    assert result.resigned_side == "white"
    assert result.result == "0-1"
    assert result.ply_count == 2


def test_legacy_selfplay_game_propagates_search_errors():
    from training.selfplay import SelfPlayGame

    class ExplodingEvaluator:
        def get_eval(self, tensor):
            raise RuntimeError("boom")

    game = SelfPlayGame(
        torch.nn.Linear(1, 1),
        num_mcts_simulations=2,
        max_moves=4,
        evaluator=ExplodingEvaluator(),
    )
    with pytest.raises(RuntimeError, match="boom"):
        game.play()


def test_gen_sf_labels_seeds_history_from_opening_stack():
    from training.encoder import encode_state_v2

    path = pathlib.Path(__file__).resolve().parent.parent / "scripts" / "gen_sf_labels.py"
    spec = importlib.util.spec_from_file_location("gen_sf_labels_r10", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    class FirstLegalEngine:
        def get_move(self, board):
            moves = list(board.legal_moves)
            return moves[0] if moves else None

        def get_evaluation_normalized(self, board):
            return 0.0

    seed = 7
    opening_plies = 4
    opening = module._random_opening(random.Random(seed), opening_plies)
    record = module.build_record(
        FirstLegalEngine(),
        seed=seed,
        weight_version=1,
        max_plies=2,
        opening_plies=opening_plies,
    )
    planes = np.frombuffer(
        base64.b64decode(record["examples"][0]["board_tensor_b64"]), dtype="<f4"
    ).reshape(104, 8, 8)
    assert np.allclose(planes, encode_state_v2(opening), atol=1e-6)
    assert record["opponent"] == "stockfish"


def test_corrupt_or_present_invalid_eval_manifest_raises(tmp_path):
    from training.eval_set import (
        build_eval_set,
        eval_set_manifest_path,
        load_eval_set_manifest,
        verify_eval_set_file,
    )

    policy = np.zeros(4672, dtype=np.float32)
    policy[0] = 1.0
    examples = [
        {
            "board_tensor": np.zeros((104, 8, 8), dtype=np.float32),
            "policy": policy,
            "value": 0.0,
        }
    ]
    for index, content in enumerate(("{not json", "[]", '"str"')):
        path = build_eval_set(examples, tmp_path / f"bad{index}.npz", count=1)
        eval_set_manifest_path(path).write_text(content, encoding="utf-8")
        with pytest.raises(ValueError):
            load_eval_set_manifest(path)
        with pytest.raises(ValueError):
            verify_eval_set_file(path)
    legacy = build_eval_set(examples, tmp_path / "legacy.npz", count=1)
    eval_set_manifest_path(legacy).unlink()
    assert load_eval_set_manifest(legacy) is None
    verify_eval_set_file(legacy)


def test_cached_eval_load_rejects_corrupt_sidecar_on_reload(tmp_path):
    from training.eval_scoring import load_cached_eval_set
    from training.eval_set import build_eval_set, eval_set_manifest_path

    policy = np.zeros(4672, dtype=np.float32)
    policy[0] = 1.0
    examples = [
        {
            "board_tensor": np.zeros((104, 8, 8), dtype=np.float32),
            "policy": policy,
            "value": 0.0,
        }
    ]
    path = build_eval_set(examples, tmp_path / "cached.npz", count=1)
    cache = {}
    assert load_cached_eval_set(path, cache) is not None
    eval_set_manifest_path(path).write_text("{broken", encoding="utf-8")
    with pytest.raises(ValueError):
        load_cached_eval_set(path, cache)


def test_collect_retries_transient_oserror_and_quarantines_recursion(tmp_path, monkeypatch):
    from training import rust_workers as rw

    rw.write_game_record(tmp_path, _minimal_record())
    original = rw.read_game_record_header
    calls = []

    def flaky(path):
        calls.append(path.name)
        if len(calls) == 1:
            raise OSError("sharing violation")
        return original(path)

    monkeypatch.setattr(rw, "read_game_record_header", flaky)
    games = rw.collect_from_spool(tmp_path, want=1, timeout_s=2.0, poll_s=0.05)
    assert len(games) == 1
    assert len(calls) >= 2
    assert not list((tmp_path / "inbox" / "rejected").glob("*.jsonl"))

    inbox = tmp_path / "inbox"
    (inbox / "game-deep.jsonl").write_text("[" * 2000 + "]" * 2000, encoding="utf-8")
    assert rw.collect_from_spool(tmp_path, want=1, timeout_s=0.2, poll_s=0.05) == []
    assert list((inbox / "rejected").glob("game-deep.jsonl"))


def test_reject_spool_claims_handles_mkdir_failure(tmp_path, monkeypatch):
    from training import rust_workers as rw

    def fail_mkdir(self, *args, **kwargs):
        raise OSError("denied")

    monkeypatch.setattr(rw.Path, "mkdir", fail_mkdir)
    moved, failed = rw.reject_spool_claims_status(tmp_path, ["game-x.jsonl"])
    assert moved == 0
    assert failed == ["game-x.jsonl"]


def test_buffer_omitted_state_flag_resets_iteration_counters(tmp_path, monkeypatch):
    from training import resume as resume_mod
    from training.pipeline import TrainingProfile
    from training.regimes import create_run, get_regime
    from training.resume import load_latest_run_state, restore_run_state, save_run_state
    from training.trainer import TrainingBuffer

    profile = TrainingProfile(name="r10-oom", model=MODEL_TINY)
    paths = create_run(get_regime("scratch"), "r10-oom", base_dir=tmp_path)
    model = GambitNet(MODEL_TINY)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    def fail_blob(examples):
        raise MemoryError("oom")

    monkeypatch.setattr(resume_mod, "_buffer_npz_bytes", fail_blob)
    save_run_state(
        paths,
        iterations_completed=1,
        model=model,
        optimizer=optimizer,
        buffer=TrainingBuffer(max_size=4),
        play_rng=np.random.default_rng(0),
        steps=1,
        games_played=5,
        champion_tag=None,
        champion_elo=800.0,
        profile=profile,
        spool_claims=["game-a.jsonl"],
        iteration_games=4,
        iteration_collect_seconds=7.5,
    )
    state = load_latest_run_state(paths)
    assert state is not None
    assert state["buffer_omitted"] is True
    assert state["spool_claims"] == []
    assert state["spool_claims_requeued"] == ["game-a.jsonl"]

    fresh = GambitNet(MODEL_TINY)
    restored = restore_run_state(
        state,
        model=fresh,
        optimizer=torch.optim.Adam(fresh.parameters(), lr=1e-3),
        buffer=TrainingBuffer(max_size=4),
        play_rng=np.random.default_rng(1),
    )
    assert restored.buffer_omitted is True
    assert restored.iteration_games == 0
    assert restored.iteration_collect_seconds == 0.0
    assert restored.requeued_claims == ["game-a.jsonl"]


def test_state_persists_spool_claim_distances(tmp_path, monkeypatch):
    from training import resume as resume_mod
    from training.pipeline import TrainingProfile
    from training.regimes import create_run, get_regime
    from training.resume import load_latest_run_state, save_run_state
    from training.trainer import TrainingBuffer

    paths = create_run(get_regime("scratch"), "r10-claim-dist", base_dir=tmp_path)
    model = GambitNet(MODEL_TINY)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    buffer = TrainingBuffer(max_size=100)
    planes = np.zeros((29, 8, 8), dtype=np.float32)
    policy = np.zeros(4672, dtype=np.float32)
    policy[1] = 1.0
    buffer.add([{"board_tensor": planes, "policy": policy, "value": 0.0} for _ in range(4)])
    monkeypatch.setattr(resume_mod, "MAX_PERSISTED_EXAMPLES", 3)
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
        profile=TrainingProfile(name="r10-dist", model=MODEL_TINY),
        spool_claims=["game-old.jsonl", "game-new.jsonl"],
        spool_claim_distances_from_end={"game-old.jsonl": 4, "game-new.jsonl": 1},
    )
    state = load_latest_run_state(paths)
    assert state is not None
    assert state["spool_claim_distances"] == {"game-new.jsonl": 1}


def test_batch_evaluator_forces_eval_mode_and_restores():
    from training.selfplay import BatchEvaluator
    from training.tensorize import NUM_POSSIBLE_MOVES

    class ModeNet(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.anchor = torch.nn.Parameter(torch.zeros(1))
            self.seen = []

        def forward(self, x):
            self.seen.append(self.training)
            batch = x.shape[0]
            policy = torch.zeros((batch, NUM_POSSIBLE_MOVES), dtype=torch.float32)
            values = torch.zeros((batch, 1), dtype=torch.float32)
            return policy, values

    model = ModeNet()
    model.train()
    evaluator = BatchEvaluator(model, batch_size=2)
    try:
        evaluator.get_eval(np.zeros((2, 8, 8), dtype=np.float32))
    finally:
        evaluator.close()
    assert model.seen == [False]
    assert model.training is True


def test_shadow_parity_excludes_failed_game_end_slots():
    from training.shadow_parity import digest_payload, fixture_from_journal

    valid = {"kind": "game_end", "run_id": "r", "game": 0, "result": "1-0", "plies": 2}
    failed = {"kind": "game_end", "run_id": "r", "game": 1, "result": "*", "plies": 0}
    events = [
        {"kind": "iteration", "run_id": "r", "iteration": 0, "games": 1},
        failed,
        valid,
    ]
    fixture = fixture_from_journal("r", events)
    assert fixture.iterations[0].games == 1
    assert fixture.iterations[0].games_digest == digest_payload([dict(valid)])


def test_rust_search_consumes_raw_counts_defensively():
    from training.encoder import legal_move_map
    from training.rust_search import RustMCTSSearch, _unpack_search_output

    counts = np.zeros(4672, dtype=np.float32)
    counts[0] = 3.0
    raw = np.zeros(4672, dtype=np.float32)
    raw[1] = 5.0
    outputs = (
        (counts, 0.25, raw),
        (counts, raw, 0.25),
        {"visit_counts": counts, "root_value": 0.25, "visit_counts_raw": raw},
    )
    for output in outputs:
        got_counts, got_value, got_raw = _unpack_search_output(output)
        assert np.array_equal(got_counts, counts)
        assert got_value == pytest.approx(0.25)
        assert np.array_equal(got_raw, raw)
    got_counts, got_value, got_raw = _unpack_search_output((counts, 0.25))
    assert np.array_equal(got_counts, counts)
    assert got_raw is None

    board = chess.Board()
    legal = list(legal_move_map(board).items())
    pruned = np.zeros(4672, dtype=np.float32)
    pruned[legal[0][0]] = 10.0
    raw_counts = np.zeros(4672, dtype=np.float32)
    raw_counts[legal[1][0]] = 20.0
    result = RustMCTSSearch._to_result(None, board, pruned, 0.0, raw_counts)
    assert result.raw_visit_counts is raw_counts
    assert result.chosen_move == legal[1][1]
    assert np.array_equal(result.visit_counts, pruned)


def test_profile_signature_includes_durability_stream_gate_keys(caplog):
    from training.pipeline import TrainingProfile
    from training.resume import profile_signature, validate_profile_signature

    sig = profile_signature(TrainingProfile(name="r10-sig", model=MODEL_TINY))
    for key in (
        "gate_every_iterations",
        "checkpoint_every_iterations",
        "snapshot_every_iteration",
        "stream_games",
    ):
        assert key in sig
    saved = dict(sig)
    saved.pop("checkpoint_every_iterations")
    current = dict(sig)
    current["checkpoint_every_iterations"] = 4
    with caplog.at_level("WARNING"):
        validate_profile_signature(saved, current)
    assert "checkpoint_every_iterations" in caplog.text


def test_spool_sf_rows_map_to_stockfish_opponent():
    from training.rust_workers import record_to_selfplay_result

    base = {
        "opening_fen": chess.STARTING_FEN,
        "moves": [],
        "result": "1/2-1/2",
        "ply_count": 0,
        "termination": "max-plies",
        "examples": [],
    }
    assert record_to_selfplay_result({**base, "worker_id": "sf"}).opponent == "stockfish"
    assert record_to_selfplay_result({**base, "worker_id": "w0"}).opponent is None
    assert (
        record_to_selfplay_result({**base, "worker_id": "w0", "opponent": "custom"}).opponent
        == "custom"
    )


def test_critic_game_aborts_without_usable_stockfish():
    from training.critic_game import CriticGame, CriticUnavailableError

    with pytest.raises(CriticUnavailableError):
        CriticGame(None, None).play()

    class EmptyCritic:
        def evaluate_legal_moves_batch(self, board):
            return {}

        def get_evaluation(self, board):
            return 0

    with pytest.raises(CriticUnavailableError):
        CriticGame(None, EmptyCritic()).play()

    class NoPositionEvalCritic:
        def evaluate_legal_moves_batch(self, board):
            return {move.uci(): 0.0 for move in board.legal_moves}

        def get_evaluation(self, board):
            return None

    with pytest.raises(CriticUnavailableError):
        CriticGame(None, NoPositionEvalCritic()).play()


def test_glicko_overflow_degrades_and_constructor_raises_valueerror():
    from training.glicko import DEFAULT_RATING, GlickoRating

    with pytest.raises(ValueError):
        GlickoRating(r=10**400)
    rating = GlickoRating.from_dict({"r": 10**400, "rd": 0, "sigma": 0})
    assert rating.r == DEFAULT_RATING
    assert rating.rd > 0.0
    assert rating.sigma > 0.0


def test_write_game_record_sanitizes_filename_components(tmp_path):
    from training.rust_workers import write_game_record

    path = write_game_record(
        tmp_path, {"worker_id": "../../evil", "weight_version": "../../5"}
    )
    inbox = tmp_path / "inbox"
    assert path.parent == inbox
    assert path.resolve().is_relative_to(inbox.resolve())
    assert path.name.startswith("game-evil-0-")


def test_map_games_sequential_skips_partial_failures():
    from training.regimes import _map_games

    def play_one(index):
        if index == 0:
            raise RuntimeError("transient")
        return f"game-{index}"

    assert _map_games(play_one, 2, parallel_games=1) == ["game-1"]

    def fail(_index):
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        _map_games(fail, 3, parallel_games=1)


def test_train_start_rejects_malformed_json_and_non_bool_use_stockfish():
    pytest.importorskip("flask")
    from flask import Flask

    from training import server as training_server

    app = Flask(__name__)
    app.register_blueprint(training_server.training_bp)
    client = app.test_client()
    malformed = client.post(
        "/api/train/start", data="{", content_type="application/json"
    )
    assert malformed.status_code == 400
    non_bool = client.post("/api/train/start", json={"use_stockfish": "yes"})
    assert non_bool.status_code == 400
