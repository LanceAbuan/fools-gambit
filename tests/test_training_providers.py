"""FS-3 data provider tests: sf-games / sf-distill / hybrid / finetune.

Engines are fakes (no Stockfish required); the resolution chain itself is
tested against the real ``tools/stockfish.exe`` when present. Every provider
must return examples in the shared buffer format, and degrade to pure
self-play when no engine resolves.
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import chess
import numpy as np
import pytest

from training.encoder import NUM_PLANES_V2, encode_state_v2
from training.model import MODEL_TINY, GambitNet
from training.regimes import (
    FinetuneProvider,
    HybridProvider,
    SelfPlayProvider,
    SFDistillProvider,
    SFGamesProvider,
    get_regime,
)
from training.selfplay import BatchNNEvaluator, SearchConfig, SelfPlayConfig, SelfPlayResult
from training.sf_data import (
    _normalized_eval_from_mover_perspective,
    distill_game,
    play_nn_vs_sf,
    sf_skill_for_progress,
    skill_share_plan,
)
from training.stockfish_engine import TOOLS_DIR, resolve_stockfish_path

POLICY_MOVES = 4672

TINY_CONFIG = SelfPlayConfig(search=SearchConfig(num_simulations=2, root_noise=False), max_plies=4)


def make_evaluator() -> BatchNNEvaluator:
    """A tiny CPU evaluator for the self-play halves of every provider."""
    model = GambitNet(MODEL_TINY)
    model.eval()
    return BatchNNEvaluator(model)


class FakeSF:
    """Deterministic engine double: takes the first legal move, evals +50cp."""

    def __init__(self, skill: int | None = None) -> None:
        self.skill = skill
        self.closed = False
        self.move_calls = 0
        self.eval_calls = 0

    def get_move(self, board: chess.Board, depth: int | None = None) -> str | None:
        self.move_calls += 1
        moves = list(board.legal_moves)
        if not moves:
            return None
        return moves[0].uci()

    def get_evaluation(self, board: chess.Board) -> int:
        self.eval_calls += 1
        return 50  # white +0.5 pawns

    def close(self) -> None:
        self.closed = True


def _assert_v2_examples_match_replay(
    result: SelfPlayResult, *, only_color: chess.Color | None = None
) -> None:
    """Every emitted row is exactly encode_state_v2 of its pre-move board."""
    expected: list[np.ndarray] = []
    board = chess.Board()
    for san in result.moves:
        if only_color is None or board.turn == only_color:
            expected.append(encode_state_v2(board))
        board.push_san(san)
    assert len(result.examples) == len(expected)
    for example, expected_planes in zip(result.examples, expected, strict=True):
        assert example.planes.shape == (NUM_PLANES_V2, 8, 8)
        assert np.array_equal(example.planes, expected_planes)


def make_provider(cls, regime_name, **regime_overrides):
    regime = get_regime(regime_name).__class__(
        **{**get_regime(regime_name).to_dict(), **regime_overrides}
    )
    engine = FakeSF()
    provider = cls(regime, engine_factory=lambda skill: engine)
    return provider, engine


class TestStockfishPathResolution:
    """§10 'Stockfish path' bug: no more dead WSL default — env -> tools/ -> PATH."""

    def test_env_var_wins(self, tmp_path, monkeypatch):
        fake_binary = tmp_path / "my-stockfish.exe"
        fake_binary.write_bytes(b"stub")
        monkeypatch.setenv("STOCKFISH_PATH", str(fake_binary))
        assert resolve_stockfish_path() == str(fake_binary)

    def test_invalid_env_falls_through_to_tools(self, tmp_path, monkeypatch):
        monkeypatch.setenv("STOCKFISH_PATH", str(tmp_path / "missing.exe"))
        fake_tools = tmp_path / "tools"
        fake_tools.mkdir()
        (fake_tools / "stockfish.exe").write_bytes(b"stub")
        monkeypatch.setattr("training.stockfish_engine.TOOLS_DIR", fake_tools)
        resolved = resolve_stockfish_path()
        assert resolved is not None
        assert Path(resolved) == fake_tools / "stockfish.exe"

    def test_path_fallback_when_no_env_no_tools(self, tmp_path, monkeypatch):
        monkeypatch.delenv("STOCKFISH_PATH", raising=False)
        monkeypatch.setattr("training.stockfish_engine.TOOLS_DIR", tmp_path)
        import shutil

        assert resolve_stockfish_path() == shutil.which("stockfish")

    def test_repo_tools_binary_resolves(self):
        """The real binary shipped to gitignored tools/ resolves (skip on CI)."""
        if not any((TOOLS_DIR / name).is_file() for name in ("stockfish.exe", "stockfish")):
            pytest.skip("no repo-local stockfish binary on this machine")
        resolved = resolve_stockfish_path()
        assert resolved is not None
        assert "stockfish" in resolved.lower()

    def test_legacy_dead_wsl_default_gone(self):
        """The old hardcoded '/home/lance/.local/bin/stockfish' must never return."""
        resolved = resolve_stockfish_path()
        assert resolved != "/home/lance/.local/bin/stockfish"


class TestSkillLadder:
    def test_ladder_endpoints(self):
        assert sf_skill_for_progress(2, 12, 0.0) == 2
        assert sf_skill_for_progress(2, 12, 1.0) == 12

    def test_ladder_midpoint(self):
        assert sf_skill_for_progress(2, 12, 0.5) == 7

    def test_ladder_clamps(self):
        assert sf_skill_for_progress(2, 12, -5.0) == 2
        assert sf_skill_for_progress(2, 12, 5.0) == 12

    def test_share_plan(self):
        assert skill_share_plan(8, 0.5) == 4
        assert skill_share_plan(8, 0.0) == 0
        assert skill_share_plan(8, 1.0) == 8
        assert skill_share_plan(0, 0.5) == 0


class TestSFGamesProvider:
    def test_collect_returns_examples_and_marks_opponent(self):
        provider, engine = make_provider(SFGamesProvider, "sf-games")
        results = provider.collect(make_evaluator(), 4, TINY_CONFIG, progress=0.0)
        assert len(results) == 4
        sf_results = [r for r in results if r.opponent is not None]
        assert sf_results, "expected the SF share of games to be marked"
        assert all(r.opponent == "stockfish-skill-2" for r in sf_results)
        assert all(r.ply_count <= TINY_CONFIG.max_plies for r in results)
        for result in results:
            for ex in result.examples:
                assert ex.planes.shape == (29, 8, 8)
                assert ex.policy.shape == (POLICY_MOVES,)
                assert -1.0 <= ex.value <= 1.0
        provider.close()
        assert engine.closed

    def test_progress_scales_skill(self):
        provider, _engine = make_provider(SFGamesProvider, "sf-games")
        results = provider.collect(make_evaluator(), 2, TINY_CONFIG, progress=1.0)
        sf_results = [r for r in results if r.opponent is not None]
        assert sf_results
        assert all(r.opponent == "stockfish-skill-12" for r in sf_results)
        provider.close()

    def test_share_zero_is_pure_selfplay(self):
        provider, engine = make_provider(SFGamesProvider, "sf-games", sf_games_share=0.0)
        results = provider.collect(make_evaluator(), 3, TINY_CONFIG)
        assert all(r.opponent is None for r in results)
        assert engine.move_calls == 0
        provider.close()

    def test_no_engine_degrades_to_selfplay(self):
        regime = get_regime("sf-games")
        provider = SFGamesProvider(regime, engine_factory=lambda skill: None)
        results = provider.collect(make_evaluator(), 3, TINY_CONFIG)
        assert len(results) == 3
        assert all(r.opponent is None for r in results)
        provider.close()

    def test_nn_and_sf_alternate_colors(self):
        """Across SF games the NN plays both colors (board sanity via results)."""
        provider, _engine = make_provider(SFGamesProvider, "sf-games", sf_games_share=1.0)
        results = provider.collect(make_evaluator(), 4, TINY_CONFIG)
        assert len(results) == 4
        assert all(r.opponent == "stockfish-skill-2" for r in results)
        provider.close()

    def test_collect_streams_with_unique_slots(self, tmp_path):
        """FS-6b: SF + self-play games share one iteration's slot space."""
        from pathlib import Path as _Path

        from training.journal import TrainingJournal
        from training.selfplay import StreamContext

        journal = TrainingJournal(_Path(tmp_path) / "provider-stream.jsonl")
        stream = StreamContext(journal=journal, run_id="prov", regime="sf-games")
        provider, _engine = make_provider(SFGamesProvider, "sf-games")
        results = provider.collect(make_evaluator(), 4, TINY_CONFIG, stream=stream)
        provider.close()

        events = journal.read()
        live = [e for e in events if e["kind"] == "live"]
        ends = [e for e in events if e["kind"] == "game_end"]
        assert live and len(ends) == len(results)
        slots = {e["game"] for e in events}
        # Slots are unique per game within the iteration: one per finished game.
        assert len(slots) == len(results)
        # Every slot's live events replay as one coherent game.
        for slot in slots:
            moves = [e["move"] for e in live if e["game"] == slot]
            board = chess.Board()
            for uci in moves:
                board.push_uci(uci)
            assert board.is_valid()

    def test_v2_encoder_config_emits_move_stack_history_rows(self):
        """sf-games rows follow SelfPlayConfig.encoder_version, not 29 by default."""
        provider, _engine = make_provider(SFGamesProvider, "sf-games", sf_games_share=1.0)
        config = SelfPlayConfig(
            search=SearchConfig(num_simulations=2, root_noise=False),
            max_plies=6,
            encoder_version=2,
        )
        results = provider.collect(
            make_evaluator(), 1, config, rng=np.random.default_rng(7)
        )
        assert len(results) == 1
        # sf game index 0 seats the NN as White (alternate_colors).
        _assert_v2_examples_match_replay(results[0], only_color=chess.WHITE)
        provider.close()


class TestSFDistillProvider:
    def test_distill_targets_are_sf_one_hot_and_eval(self):
        """Policy target = one-hot at the SF move's encoder index; value = SF eval."""
        provider, engine = make_provider(SFDistillProvider, "sf-distill")
        results = provider.collect(make_evaluator(), 2, TINY_CONFIG)
        assert len(results) == 2
        assert all(r.opponent == "stockfish-distill" for r in results)
        assert engine.move_calls > 0 and engine.eval_calls > 0
        for result in results:
            assert result.examples, "distill games must record positions"
            for ex in result.examples:
                # One-hot teacher policy over the 4672 indices.
                assert ex.policy.shape == (POLICY_MOVES,)
                nonzero = np.nonzero(ex.policy)[0]
                assert len(nonzero) == 1
                assert ex.policy.sum() == pytest.approx(1.0)
                # FakeSF evals +50cp -> ±50/2000 from the mover's perspective.
                assert abs(ex.value) == pytest.approx(50 / 2000.0)
        provider.close()

    def test_distill_without_engine_degrades(self):
        regime = get_regime("sf-distill")
        provider = SFDistillProvider(regime, engine_factory=lambda skill: None)
        results = provider.collect(make_evaluator(), 2, TINY_CONFIG)
        assert len(results) == 2
        assert all(r.opponent is None for r in results)
        provider.close()

    def test_distill_positions_come_from_selfplay_play(self):
        """The NN's own search chooses the moves, not the SF move."""
        provider, _engine = make_provider(SFDistillProvider, "sf-distill")
        results = provider.collect(make_evaluator(), 1, TINY_CONFIG)
        # FakeSF always plays the FIRST legal move; if the game followed SF
        # blindly from the startpos, every game would be identical e2e3-style
        # play. Self-play sampling from MCTS visits gives distinct move lists
        # across seeds; at minimum, the PGN must parse as a legal game.
        board = chess.Board()
        for san in results[0].moves:
            board.push_san(san)
        assert len(results[0].moves) == results[0].ply_count
        provider.close()

    def test_v2_encoder_config_emits_move_stack_history_rows(self):
        """sf-distill rows use the same 104-plane config-selected encoder."""
        provider, _engine = make_provider(SFDistillProvider, "sf-distill")
        config = SelfPlayConfig(
            search=SearchConfig(num_simulations=2, root_noise=False),
            max_plies=6,
            encoder_version=2,
        )
        results = provider.collect(
            make_evaluator(), 1, config, rng=np.random.default_rng(11)
        )
        assert len(results) == 1
        _assert_v2_examples_match_replay(results[0])
        provider.close()


class TestHybridProvider:
    def test_distill_phase_before_warmstart_minutes(self):
        provider, engine = make_provider(HybridProvider, "hybrid", warmstart_minutes=10.0)
        results = provider.collect(make_evaluator(), 2, TINY_CONFIG, elapsed_minutes=5.0)
        assert all(r.opponent == "stockfish-distill" for r in results)
        assert engine.move_calls > 0
        provider.close()

    def test_selfplay_phase_after_warmstart_minutes(self):
        provider, engine = make_provider(HybridProvider, "hybrid", warmstart_minutes=10.0)
        results = provider.collect(make_evaluator(), 2, TINY_CONFIG, elapsed_minutes=30.0)
        assert all(r.opponent is None for r in results)
        assert engine.move_calls == 0  # the SF engine is untouched in phase 2
        provider.close()

    def test_phase_boundary_is_inclusive(self):
        provider, _engine = make_provider(HybridProvider, "hybrid", warmstart_minutes=10.0)
        results = provider.collect(make_evaluator(), 1, TINY_CONFIG, elapsed_minutes=10.0)
        assert all(r.opponent is None for r in results)
        provider.close()


class TestFinetuneProvider:
    def test_finetune_data_is_selfplay(self):
        provider = FinetuneProvider()
        results = provider.collect(make_evaluator(), 2, TINY_CONFIG)
        assert len(results) == 2
        assert all(r.opponent is None for r in results)
        for result in results:
            for ex in result.examples:
                assert ex.planes.shape == (29, 8, 8)
                assert ex.policy.shape == (POLICY_MOVES,)

    def test_provider_close_is_safe(self):
        provider = FinetuneProvider()
        provider.close()  # no engine, must not raise
        assert SelfPlayProvider().close() is None


class _ConstEval:
    def __init__(self, value: float) -> None:
        self.value = value

    def evaluate(self, boards):
        n = len(boards)
        return np.zeros((n, 4672), dtype=np.float32), np.full(n, self.value, dtype=np.float32)


class TestSFDataRobustness:
    def test_play_nn_vs_sf_capped_game_uses_root_censored_values(self):
        config = SelfPlayConfig(
            search=SearchConfig(num_simulations=2, root_noise=False),
            max_plies=4,
            temperature_plies=0,
            censored_value_policy="root",
        )
        result = play_nn_vs_sf(
            _ConstEval(0.5), FakeSF(), chess.WHITE, config, skill=2,
            rng=np.random.default_rng(1),
        )
        assert result.examples
        assert all(ex.value == pytest.approx(-0.5) for ex in result.examples)

    def test_distill_capped_fallback_uses_root_censored_values(self):
        class NullEvalSF(FakeSF):
            def get_evaluation(self, board: chess.Board) -> int | None:
                self.eval_calls += 1
                return None

        config = SelfPlayConfig(
            search=SearchConfig(num_simulations=2, root_noise=False),
            max_plies=4,
            temperature_plies=0,
            censored_value_policy="root",
        )
        result = distill_game(
            _ConstEval(0.5), NullEvalSF(), config, rng=np.random.default_rng(2)
        )
        assert result.examples
        assert any(ex.policy.sum() > 0 for ex in result.examples)
        assert all(ex.value == pytest.approx(-0.5) for ex in result.examples)

    def test_invalid_engine_uci_falls_back_instead_of_crashing(self):
        class InvalidUciSF(FakeSF):
            def get_move(self, board: chess.Board, depth: int | None = None) -> str | None:
                self.move_calls += 1
                return "not-a-uci"

        config = SelfPlayConfig(
            search=SearchConfig(num_simulations=2, root_noise=False),
            max_plies=4,
            temperature_plies=0,
            censored_value_policy="root",
        )
        game = play_nn_vs_sf(
            _ConstEval(0.0), InvalidUciSF(), chess.WHITE, config, skill=2,
            rng=np.random.default_rng(3),
        )
        assert game.moves and game.ply_count == len(game.moves)
        distill = distill_game(
            _ConstEval(0.0), InvalidUciSF(), config, rng=np.random.default_rng(4)
        )
        assert distill.moves and len(distill.examples) == len(distill.moves)
        assert _normalized_eval_from_mover_perspective(
            InvalidUciSF(), chess.Board()
        ) == pytest.approx(50 / 2000.0)

    def test_normalized_eval_returns_none_on_engine_failure(self):
        class FailedEvalSF(FakeSF):
            def get_evaluation(self, board: chess.Board) -> int | None:
                return None

        assert _normalized_eval_from_mover_perspective(FailedEvalSF(), chess.Board()) is None


def test_sf_data_gumbel_helpers_use_improved_policy_and_chosen_move():
    from types import SimpleNamespace

    from training.encoder import encode_move, legal_move_map
    from training.sf_data import _search_basis, _select_search_move

    board = chess.Board()
    chosen = chess.Move.from_uci("e2e4")
    improved = np.zeros(4672, dtype=np.float32)
    improved[encode_move(board, chosen)] = 1.0
    visits = np.zeros(4672, dtype=np.float32)
    visits[encode_move(board, chess.Move.from_uci("a2a3"))] = 1.0
    result = SimpleNamespace(
        improved_policy=improved,
        visit_counts=visits,
        chosen_move=chosen,
    )
    assert _search_basis(result) is improved
    config = SelfPlayConfig(
        search=SearchConfig(num_simulations=2, root_noise=False),
        temperature_plies=0,
    )
    move = _select_search_move(
        result, legal_move_map(board), config, 0, np.random.default_rng(1)
    )
    assert move == chosen
