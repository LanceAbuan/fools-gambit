"""Round-9 training review regression tests (focused, static/CPU)."""
from __future__ import annotations

import importlib.util
import json
import pathlib
import sqlite3
import sys
import threading
from types import SimpleNamespace

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import chess
import numpy as np
import pytest
import torch


class _UniformEval:
    def evaluate(self, boards):
        return (
            np.zeros((len(boards), 4672), dtype=np.float32),
            np.zeros(len(boards), dtype=np.float32),
        )


class _SkewEval:
    def evaluate(self, boards):
        from training.encoder import legal_move_map

        logits = np.zeros((len(boards), 4672), dtype=np.float32)
        for i, board in enumerate(boards):
            for j, idx in enumerate(legal_move_map(board)):
                logits[i, idx] = 6.0 if j == 0 else 0.0
        return logits, np.zeros(len(boards), dtype=np.float32)


def test_gumbel_raw_priors_ignore_root_dirichlet_noise():
    from training.encoder import encode_move, legal_move_map
    from training.selfplay import MCTSSearch, SearchConfig, _Node

    board = chess.Board()
    cfg = SearchConfig(
        num_simulations=4,
        search_kind="gumbel",
        root_noise=True,
        dirichlet_alpha=0.01,
        dirichlet_epsilon=1.0,
    )
    search = MCTSSearch(_SkewEval(), cfg, rng=np.random.default_rng(4))
    root = _Node(move=None, prior=0.0)
    search._evaluate_and_expand(root, board.copy(), add_root_noise=True)

    clean = MCTSSearch(
        _SkewEval(), SearchConfig(num_simulations=4, search_kind="gumbel"),
        rng=np.random.default_rng(4),
    )
    clean_root = _Node(move=None, prior=0.0)
    clean._evaluate_and_expand(clean_root, board.copy(), add_root_noise=False)
    expected = {child.move: child.prior for child in clean_root.children}
    for child in root.children:
        assert child.raw_prior == pytest.approx(expected[child.move])
    assert any(abs(child.prior - child.raw_prior) > 1e-6 for child in root.children)

    moves = list(legal_move_map(board).values())[:2]
    low = _Node(move=moves[0], prior=0.9, raw_prior=0.1)
    high = _Node(move=moves[1], prior=0.1, raw_prior=0.9)
    policy = search._gumbel_improved_policy(board, [low, high], 0.0, 0)
    assert policy[encode_move(board, moves[1])] > policy[encode_move(board, moves[0])]


def test_forced_playouts_retain_raw_counts_and_sample_raw(monkeypatch):
    import training.selfplay as sp

    board = chess.Board()
    result = sp.MCTSSearch(
        _UniformEval(),
        sp.SearchConfig(num_simulations=32, root_noise=False, forced_playouts=True),
    ).search(board)
    assert result.raw_visit_counts is not None
    assert float(result.raw_visit_counts.sum()) == 32.0
    assert float(result.visit_counts.sum()) < 32.0

    captured = []
    real = sp.select_move_from_visits

    def spy(visit_counts, legal_map, temperature, rng=None):
        captured.append(np.array(visit_counts, copy=True))
        return real(visit_counts, legal_map, temperature, rng)

    monkeypatch.setattr(sp, "select_move_from_visits", spy)
    cfg = sp.SelfPlayConfig(
        search=sp.SearchConfig(num_simulations=16, root_noise=False, forced_playouts=True),
        max_plies=1,
        temperature_plies=1,
    )
    sp.self_play_game(_UniformEval(), cfg, rng=np.random.default_rng(0))
    assert captured and float(captured[0].sum()) == 16.0


def test_pgn_exports_result_and_opening_headers():
    from training.rust_workers import record_to_selfplay_result
    from training.selfplay import build_pgn

    pgn = build_pgn(["e4", "e5"], "1/2-1/2")
    assert '[Result "1/2-1/2"]' in pgn

    opening = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"
    record = {
        "opening_fen": opening,
        "moves": ["e5"],
        "result": "1/2-1/2",
        "ply_count": 1,
        "termination": "max-plies",
        "examples": [],
    }
    recorded_pgn = record_to_selfplay_result(record).pgn
    assert '[SetUp "1"]' in recorded_pgn
    assert '[Result "1/2-1/2"]' in recorded_pgn
    assert 'FEN "rnbqkbnr' in recorded_pgn


def test_resume_signature_includes_regime_hash_and_union_drift(caplog):
    from training.model import MODEL_TINY
    from training.pipeline import TrainingProfile
    from training.resume import profile_signature, validate_profile_signature

    sig = profile_signature(TrainingProfile(name="s", model=MODEL_TINY))
    assert isinstance(sig["regime_config_hash"], str)
    changed = dict(sig)
    changed["regime_config_hash"] = sig["regime_config_hash"] + "x"
    with pytest.raises(ValueError, match="regime_config_hash"):
        validate_profile_signature(changed, sig)

    for key, value in (
        ("tb_path", "tables.db"),
        ("archive_games", True),
        ("optimizer_kind", "adamw"),
        ("gate_every_iterations", 5),
    ):
        saved = dict(sig)
        saved.pop(key, None)
        current = dict(sig)
        current[key] = value
        caplog.clear()
        with caplog.at_level("WARNING"):
            validate_profile_signature(saved, current)
        assert key in caplog.text


def test_iter_run_state_candidates_retains_deferred_bufferless(tmp_path, monkeypatch):
    from training import resume
    from training.regimes import create_run, get_regime

    paths = create_run(get_regime("scratch"), "round9-bufferless", base_dir=tmp_path)
    torch.save(
        {
            "iterations_completed": 2,
            "steps": 2,
            "games_played": 1,
            "champion_elo": 800.0,
            "profile_signature": {},
        },
        paths.state / "state-000002.pt",
    )
    calls = []
    original = resume._load_state_file

    def flaky(path):
        calls.append(path)
        if len(calls) > 1:
            return None
        return original(path)

    monkeypatch.setattr(resume, "_load_state_file", flaky)
    loaded = resume.load_latest_run_state(paths)
    assert loaded is not None and loaded["steps"] == 2
    assert len(calls) == 1


def test_parallel_map_games_raises_when_all_fail():
    from training.regimes import _map_games

    def fail(_index):
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="all 2 provider games failed"):
        _map_games(fail, 2, parallel_games=2)
    with pytest.raises(RuntimeError, match="boom"):
        _map_games(fail, 1, parallel_games=1)


def test_archive_uses_opponent_and_explicit_termination(tmp_path):
    from training.model import ModelConfig
    from training.pipeline import TrainingProfile, _archive_selfplay_games

    profile = TrainingProfile(
        name="archive-sf",
        model=ModelConfig(),
        archive_games=True,
        archive_decisive_only=False,
    )
    game = SimpleNamespace(
        result="0-1",
        moves=["f3", "e5", "g4", "Qh4#"],
        ply_count=4,
        opponent="stockfish-skill-4",
        termination="game-over",
        opening_fen=chess.STARTING_FEN,
    )
    _archive_selfplay_games(
        profile,
        data_dir=tmp_path,
        run_id="run-sf",
        games=[game],
        game_offset=0,
    )
    conn = sqlite3.connect(tmp_path / "gambit.db")
    try:
        row = conn.execute(
            "SELECT opponent, strength, reason FROM games WHERE id = ?",
            ("run-sf-selfplay-1",),
        ).fetchone()
    finally:
        conn.close()
    assert row == ("stockfish-skill-4", "stockfish-skill-4", "game-over")


def test_eval_set_load_verifies_and_build_from_run_skips_bufferless(tmp_path):
    from training.eval_set import (
        build_eval_set,
        build_from_run,
        load_eval_set,
        load_eval_set_manifest,
    )
    from training.resume import _buffer_npz_bytes

    examples = [
        {
            "board_tensor": np.zeros((104, 8, 8), dtype=np.float32),
            "policy": np.full(4672, 1.0 / 4672, dtype=np.float32),
            "value": 0.0,
        }
    ]
    run_root = tmp_path / "runs" / "scratch" / "evalround9"
    (run_root / "state").mkdir(parents=True)
    torch.save(
        {"buffer_npz": _buffer_npz_bytes(examples)},
        run_root / "state" / "state-000001.pt",
    )
    torch.save(
        {"buffer_npz": b""},
        run_root / "state" / "state-000002.pt",
    )
    path = build_from_run(run_root, count=1, out_path=tmp_path / "eval.npz")
    manifest = load_eval_set_manifest(path)
    assert manifest["provenance"]["state_file"] == "state-000001.pt"

    tampered = tmp_path / "tampered.npz"
    built = build_eval_set(examples, tampered, count=1)
    built.write_bytes(built.read_bytes() + b"tamper")
    with pytest.raises(ValueError, match="sha256 mismatch"):
        load_eval_set(built)


def test_metric_history_uses_distinct_file_and_schema_guard(tmp_path):
    from training.persistence import METRICS_FILE, MetricHistory

    assert METRICS_FILE != "data/metrics.json"
    path = tmp_path / "metrics.json"
    original = {"elo": 1000.0, "loss": 0.5}
    path.write_text(json.dumps(original), encoding="utf-8")
    history = MetricHistory(filepath=str(path))
    assert history.get_history("elo") == []
    history.record({"elo": 1234.0})
    history.flush()
    assert len(history.get_history("elo")) == 1
    assert json.loads(path.read_text(encoding="utf-8")) == original


def test_decode_index_never_returns_mismatched_move():
    from training.encoder import POLICY_MOVES, decode_index, encode_move

    board = chess.Board("7k/8/8/8/8/8/8/6KQ w - - 0 1")
    for index in range(POLICY_MOVES):
        move = decode_index(board, index)
        if move is not None:
            assert move in board.legal_moves
            assert encode_move(board, move) == index


def test_glicko_rejects_non_positive_rd_sigma():
    from training.glicko import DEFAULT_RD, DEFAULT_SIGMA, GlickoRating

    with pytest.raises(ValueError, match="rd"):
        GlickoRating(rd=0)
    with pytest.raises(ValueError, match="sigma"):
        GlickoRating(sigma=-0.1)
    rating = GlickoRating.from_dict({"r": 1500, "rd": 0, "sigma": 0})
    assert rating.rd == DEFAULT_RD
    assert rating.sigma == DEFAULT_SIGMA


def _load_gen_sf_labels():
    path = pathlib.Path(__file__).resolve().parent.parent / "scripts" / "gen_sf_labels.py"
    spec = importlib.util.spec_from_file_location("gen_sf_labels_round9", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_gen_sf_labels_claim_draw_and_engine_failure_truncation():
    module = _load_gen_sf_labels()

    class CyclingEngine:
        def __init__(self):
            self._uci = ["g1f3", "g8f6", "f3g1", "f6g8"]
            self._i = 0

        def get_move(self, board):
            move = chess.Move.from_uci(self._uci[self._i % len(self._uci)])
            self._i += 1
            return move

        def get_evaluation_normalized(self, board):
            return 0.0

    record = module.build_record(
        CyclingEngine(), seed=1, weight_version=1, max_plies=20, opening_plies=0
    )
    assert record["termination"] == "game-over"
    assert record["ply_count"] < 20

    class OneMoveEngine:
        def get_move(self, board):
            return "e2e4" if board.turn == chess.WHITE else None

        def get_evaluation_normalized(self, board):
            return 0.0

    with pytest.raises(ValueError, match="stopped early"):
        module.build_record(
            OneMoveEngine(), seed=2, weight_version=1, max_plies=10, opening_plies=0
        )


def test_stockfish_get_move_restores_depth_and_analyze_is_white_pov():
    from training.stockfish_engine import StockfishPlayer

    class DepthEngine:
        def __init__(self):
            self.depths = []

        def set_fen_position(self, fen):
            pass

        def set_depth(self, depth):
            self.depths.append(depth)

        def get_best_move(self):
            return "e2e4"

    player = StockfishPlayer.__new__(StockfishPlayer)
    player._lock = threading.RLock()
    player._depth = 5
    player._cached_fen = None
    player._cached_board = None
    engine = DepthEngine()
    player._engine = engine
    assert player.get_move(chess.Board(), depth=12) == "e2e4"
    assert engine.depths == [12, 5]

    class AnalysisEngine(DepthEngine):
        def update_engine_parameters(self, params):
            pass

        def get_top_moves(self, num):
            return [
                {"Move": "e7e5", "Centipawn": 100, "Mate": None},
                {"Move": "d7d5", "Centipawn": 50, "Mate": None},
            ]

        def get_depth(self):
            return 5

    player2 = StockfishPlayer.__new__(StockfishPlayer)
    player2._lock = threading.RLock()
    player2._depth = 5
    player2._cached_fen = None
    player2._cached_board = None
    player2._engine = AnalysisEngine()
    board = chess.Board("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1")
    result = player2.analyze_position(board)
    assert result["evaluation"] == -100
    assert result["top_moves"][0]["uci"] == "e7e5"
    assert result["top_moves"][0]["evaluation"] == -100


def test_shadow_parity_filters_run_id_and_feeder_events():
    from training.shadow_parity import digest_bytes, digest_payload, fixture_from_journal

    metrics = {"kind": "metrics", "run_id": "r1", "iteration": 0, "loss": 0.1}
    events = [
        {"kind": "iteration", "run_id": "r1", "iteration": 0, "games": 1},
        {"kind": "game_end", "run_id": "r1", "game": 0, "result": "1-0"},
        metrics,
        {"kind": "arena", "run_id": "r1", "iteration": 0, "checkpoint": "ck"},
        {"kind": "game_end", "run_id": "other", "game": 0, "result": "0-1"},
        {"kind": "metrics", "run_id": "r1", "iteration": 0, "source": "feeder", "loss": 9.9},
        {"kind": "arena", "run_id": "r1", "iteration": 0, "source": "feeder", "checkpoint": "bad"},
    ]
    fixture = fixture_from_journal("r1", events, checkpoint_bytes={"ck": b"x"})
    assert len(fixture.iterations) == 1
    item = fixture.iterations[0]
    assert item.games == 1
    assert item.train_artifact == digest_payload(metrics)
    assert item.checkpoint_artifact == digest_bytes(b"x")
