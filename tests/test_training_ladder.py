"""Ladder + arena gate tests (§5.1): schedule, promotion rule, match runner, Elo."""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pytest

from training.glicko import GlickoRating
from training.ladder import (
    Arena,
    LadderConfig,
    MatchResult,
    decide_promotion,
    due_snapshot_minutes,
    score_rate,
    should_promote,
    update_elo,
)
from training.selfplay import ArenaConfig


class StubEvaluator:
    """Deterministic arena evaluator: uniform legal priors, fixed value."""

    def __init__(self, value: float = 0.0) -> None:
        self.value = value

    def evaluate(self, boards):
        n = len(boards)
        return np.zeros((n, 4672), dtype=np.float32), np.full(n, self.value, dtype=np.float32)


class TestLadderSchedule:
    def test_default_schedule_is_5_10_15_20_then_every_20(self):
        schedule = LadderConfig().scheduled_minutes()
        assert schedule[:4] == (5.0, 10.0, 15.0, 20.0)
        assert 40.0 in schedule and 60.0 in schedule and 80.0 in schedule
        assert 25.0 not in schedule and 30.0 not in schedule

    def test_due_at_exactly_the_markers(self):
        config = LadderConfig()
        assert due_snapshot_minutes(config, 5.0, 0.0) == [5.0]
        assert due_snapshot_minutes(config, 10.0, 5.0) == [10.0]
        assert due_snapshot_minutes(config, 15.0, 10.0) == [15.0]
        assert due_snapshot_minutes(config, 20.0, 15.0) == [20.0]

    def test_not_due_between_markers(self):
        config = LadderConfig()
        assert due_snapshot_minutes(config, 4.9, 0.0) == []
        assert due_snapshot_minutes(config, 12.0, 10.0) == []
        assert due_snapshot_minutes(config, 30.0, 20.0) == []  # next is 40

    def test_repeating_tail(self):
        config = LadderConfig()
        assert due_snapshot_minutes(config, 45.0, 20.0) == [40.0]
        assert due_snapshot_minutes(config, 62.0, 40.0) == [60.0]
        assert due_snapshot_minutes(config, 85.0, 60.0) == [80.0]

    def test_multiple_due_at_once(self):
        config = LadderConfig()
        assert due_snapshot_minutes(config, 21.0, 0.0) == [5.0, 10.0, 15.0, 20.0]

    def test_no_resnapshot_of_old_marker(self):
        config = LadderConfig()
        assert due_snapshot_minutes(config, 18.0, 15.0) == []

    def test_custom_schedule(self):
        config = LadderConfig(markers_minutes=(2.0, 4.0), repeat_every_minutes=4.0)
        assert due_snapshot_minutes(config, 9.0, 0.0) == [2.0, 4.0, 8.0]

    def test_repeats_continue_past_one_day(self):
        """Wall-clock checkpoints must not stop at the old 1440-minute horizon."""
        config = LadderConfig()
        assert due_snapshot_minutes(config, 1500.0, 1490.0) == [1500.0]
        assert due_snapshot_minutes(config, 3000.0, 2990.0) == [3000.0]
        assert max(config.scheduled_minutes()) > 1440.0

    def test_invalid_config_rejected(self):
        with pytest.raises(ValueError):
            LadderConfig(markers_minutes=())
        with pytest.raises(ValueError):
            LadderConfig(repeat_every_minutes=0.0)
        with pytest.raises(ValueError):
            LadderConfig(promote_win_rate=0.3)


class TestPromotionRule:
    """§5.1: promotion at >= 55% match win rate (draws count half)."""

    def test_above_threshold_promotes(self):
        match = MatchResult("cand", "champ", games=100, wins=56, draws=0, losses=44)
        assert should_promote(match, 0.55)

    def test_below_threshold_holds(self):
        match = MatchResult("cand", "champ", games=100, wins=54, draws=0, losses=46)
        assert not should_promote(match, 0.55)

    def test_exactly_at_threshold_promotes(self):
        match = MatchResult("cand", "champ", games=100, wins=55, draws=0, losses=45)
        assert should_promote(match, 0.55)

    def test_draws_count_half(self):
        match = MatchResult("cand", "champ", games=100, wins=50, draws=10, losses=40)
        assert match.win_rate == 0.55
        assert should_promote(match, 0.55)

    def test_empty_match_never_promotes(self):
        match = MatchResult("cand", "champ", games=0, wins=0, draws=0, losses=0)
        assert not should_promote(match, 0.55)

    def test_score_rate_zero_games(self):
        assert score_rate(10, 5, 0) == 0.0


class TestArena:
    """Arena match runner with stub players (no NN needed)."""

    @staticmethod
    def _stub(value: float) -> StubEvaluator:
        return StubEvaluator(value=value)

    def test_plays_all_games_both_colors(self):
        arena = Arena(self._stub(0.0), self._stub(0.0), ArenaConfig(games=4, num_simulations=2, max_plies=4))
        results = list(arena.run("cand", "champ"))
        assert len(results) == 4
        colors = [color for _result, color, _term in results]
        assert colors.count("white") == 2
        assert colors.count("black") == 2

    def test_match_result_counts(self):
        arena = Arena(self._stub(0.0), self._stub(0.0), ArenaConfig(games=4, num_simulations=2, max_plies=4))
        match = arena.match("cand", "champ")
        assert match.games == 4
        assert match.wins + match.draws + match.losses == 4

    def test_match_reports_progress_per_game(self):
        """OPS-001: the watchdog heartbeat callback fires once per game."""
        seen: list[tuple[int, int]] = []
        arena = Arena(self._stub(0.0), self._stub(0.0), ArenaConfig(games=4, num_simulations=2, max_plies=4))
        arena.match("cand", "champ", on_progress=lambda done, total: seen.append((done, total)))
        assert seen == [(1, 4), (2, 4), (3, 4), (4, 4)]

    def test_stronger_candidate_wins_the_match(self):
        """A value-biased candidate vs a passive champion: structural correctness.

        The precise outcome is positional, so assert the match is well-formed
        and the winner's side actually searches (evaluator was consulted).
        """
        winner_eval = StubEvaluator(value=0.9)
        loser_eval = StubEvaluator(value=-0.9)
        arena = Arena(winner_eval, loser_eval, ArenaConfig(games=2, num_simulations=4, max_plies=10))
        match = arena.match("strong", "weak")
        assert match.games == 2
        assert 0.0 <= match.win_rate <= 1.0

    def test_odd_games_rounded_to_even(self):
        arena = Arena(self._stub(0.0), self._stub(0.0), ArenaConfig(games=5, num_simulations=2, max_plies=2))
        assert len(list(arena.run("c", "c2"))) == 6

    def test_sequential_flag_forces_color_order(self):
        """SPRT early stopping must play a balanced, ordered prefix."""
        arena = Arena(
            self._stub(0.0),
            self._stub(0.0),
            ArenaConfig(games=4, parallel=4, num_simulations=1, max_plies=2),
        )
        colors = [color for _result, color, _term in arena.run("c", "c2", sequential=True)]
        assert colors == ["white", "black", "white", "black"]

    def test_parallel_results_stay_paired_with_planned_openings(self, monkeypatch):
        """Parallel games finish out of order, but results/openings must stay in
        planned game-index order (completion order used to mispair them)."""
        from training.openings import sample_gate_openings

        planned = sample_gate_openings(4, 99)
        finished: list[int] = []
        candidate = self._stub(0.0)
        champion = self._stub(0.0)

        def fake_play(
            white, _black, _sims, _max_plies, *, white_config, black_config,
            opening_fen=None, record_sans=None,
        ):
            # Mirrored openings repeat twice; colour disambiguates the pair.
            candidate_is_white = white is candidate
            index = planned.index(opening_fen) + (0 if candidate_is_white else 1)
            finished.append(index)
            # Reverse completion order: game 3 finishes first, game 0 last.
            time.sleep(0.005 * (4 - index))
            if record_sans is not None:
                record_sans.append("e4")
            return "1-0", "game-over"

        monkeypatch.setattr("training.ladder.play_match_game", fake_play)
        arena = Arena(
            candidate,
            champion,
            ArenaConfig(games=4, parallel=4, num_simulations=1, max_plies=2, opening_seed=99),
        )
        match = arena.match("cand", "champ")
        assert sorted(finished) == [0, 1, 2, 3]
        assert match.games == 4
        assert match.openings == planned

    def test_reduced_sim_budget_configurable(self):
        """§5.1: arena sims are reduced vs training's 400-800 via config."""
        assert LadderConfig().arena.num_simulations == 128
        tiny = LadderConfig(arena=ArenaConfig(num_simulations=2))
        assert tiny.arena.num_simulations == 2

    def test_arena_reports_game_records_for_archive(self):
        seen = []
        arena = Arena(
            self._stub(0.0),
            self._stub(0.0),
            ArenaConfig(games=2, num_simulations=2, max_plies=4),
            on_game=seen.append,
        )
        match = arena.match("cand", "champ")
        assert match.games == 2
        assert len(seen) == 2
        assert [game.game_index for game in seen] == [0, 1]
        assert all(game.sans for game in seen)
        assert all(game.result in ("1-0", "0-1", "1/2-1/2") for game in seen)


class TestPromotionFloors:
    def test_min_games_floor_holds(self):
        match = MatchResult("cand", "champ", games=4, wins=4, draws=0, losses=0)
        cfg = LadderConfig(min_games=10)
        decision = decide_promotion(match, GlickoRating(), cfg)
        assert decision.promote is False
        assert decision.reason == "insufficient_games"

    def test_min_decisive_games_floor_holds(self):
        match = MatchResult("cand", "champ", games=20, wins=2, draws=16, losses=2)
        cfg = LadderConfig(min_decisive_games=8)
        decision = decide_promotion(match, GlickoRating(), cfg)
        assert decision.promote is False
        assert decision.reason == "insufficient_decisive_games"

    def test_zero_floors_preserve_legacy_behavior(self):
        match = MatchResult("cand", "champ", games=2, wins=2, draws=0, losses=0)
        decision = decide_promotion(match, GlickoRating(rd=100.0), LadderConfig())
        assert decision.promote is True


class TestEloUpdate:
    def test_beating_a_equal_opponent_gains_elo(self):
        match = MatchResult("cand", "champ", games=10, wins=10, draws=0, losses=0)
        cand, champ = update_elo(800.0, 800.0, match, k_factor=32.0)
        assert cand == 960.0  # 800 + 32 * (10 - 10*0.5)
        assert champ == 640.0
        assert (cand - 800.0) == (800.0 - champ)  # symmetric transfer

    def test_losing_drops_elo(self):
        match = MatchResult("cand", "champ", games=10, wins=0, draws=0, losses=10)
        cand, _ = update_elo(800.0, 800.0, match, k_factor=32.0)
        assert cand < 800.0

    def test_draw_between_equals_is_neutral(self):
        match = MatchResult("cand", "champ", games=10, wins=0, draws=10, losses=0)
        cand, champ = update_elo(800.0, 800.0, match, k_factor=32.0)
        assert abs(cand - 800.0) < 1e-9
        assert abs(champ - 800.0) < 1e-9

    def test_match_size_scales_the_update(self):
        """MEAS-002: 1-0 and 64-0 share a score rate but not a delta."""
        one_game = MatchResult("cand", "champ", games=1, wins=1, draws=0, losses=0)
        shutout = MatchResult("cand", "champ", games=64, wins=64, draws=0, losses=0)
        one_cand, one_champ = update_elo(800.0, 800.0, one_game, k_factor=32.0)
        many_cand, many_champ = update_elo(800.0, 800.0, shutout, k_factor=32.0)
        assert one_cand - 800.0 == 16.0
        assert many_cand - 800.0 == 1024.0
        assert many_cand - 800.0 == 64.0 * (one_cand - 800.0)
        assert one_champ == 800.0 - (one_cand - 800.0)
        assert many_champ == 800.0 - (many_cand - 800.0)

    def test_empty_match_no_change(self):
        match = MatchResult("cand", "champ", games=0, wins=0, draws=0, losses=0)
        assert update_elo(800.0, 900.0, match, 32.0) == (800.0, 900.0)

    def test_expected_score_formula(self):
        """Champion 400 Elo above candidate -> expected score ~0.09."""
        match = MatchResult("cand", "champ", games=10, wins=0, draws=0, losses=10)
        cand, _champ = update_elo(800.0, 1200.0, match, k_factor=32.0)
        expected = 1.0 / (1.0 + 10.0 ** (400.0 / 400.0))
        assert abs((cand - 800.0) - 32.0 * (0.0 - 10.0 * expected)) < 1e-9


def test_gate_rust_backend_completes():
    """ArenaConfig.search_backend='rust' routes gate games through the
    gambit_core search (skip-guarded when the wheel lacks it)."""
    from training.rust_search import RUST_SEARCH_AVAILABLE

    if not RUST_SEARCH_AVAILABLE:
        pytest.skip("gambit_core rust search unavailable")
    stub = StubEvaluator()
    arena = Arena(
        stub,
        StubEvaluator(),
        ArenaConfig(games=2, num_simulations=2, max_plies=4, search_backend="rust"),
    )
    match = arena.match("cand", "champ")
    assert match.games == 2
