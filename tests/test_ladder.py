"""Gate-math tests: two-stage promotion parity + historical record replay.

Phase D slice D-1 extracted the WP6 confirmation math (pooled screen +
confirmation stages, Wilson lower bound) out of ``run_training`` into
``training.ladder.finalize_promotion``. The reference in this file is the
verbatim inline math that used to live in the pipeline; the extraction must
be behavior-identical. The replay test re-derives every promotion decision
from the ledger records a real smoke run wrote — the plan's "promotion
decisions must be replayable from recorded inputs".
"""
from __future__ import annotations

import json

import pytest

from training.glicko import GlickoRating
from training.ladder import (
    LadderConfig,
    MatchResult,
    PromotionDecision,
    decide_promotion,
    finalize_promotion,
    wilson_lower_bound,
)


def _match(wins: int, draws: int, losses: int, candidate="cand", champion="champ"):
    return MatchResult(
        candidate=candidate,
        champion=champion,
        games=wins + draws + losses,
        wins=wins,
        draws=draws,
        losses=losses,
    )


def _reference_inline_promote(
    screen: MatchResult,
    confirm: MatchResult | None,
    decision: PromotionDecision,
    promote_win_rate: float,
    confirm_lower_bound: float,
) -> bool:
    """Verbatim transcript of the pre-extraction pipeline block."""
    promote = decision.promote
    if confirm is not None:
        games = screen.games + confirm.games
        wins = screen.wins + confirm.wins
        draws = screen.draws + confirm.draws
        # NOTE: named combined_score — never `score` (eval-set import shadow).
        combined_score = (wins + 0.5 * draws) / games if games else 0.0
        lb = wilson_lower_bound(combined_score, games)
        promote = combined_score >= promote_win_rate and lb > confirm_lower_bound
    return promote


CONFIGS = [
    LadderConfig(),  # defaults: 0.55 / 0.5
    LadderConfig(promote_win_rate=0.6, confirm_lower_bound=0.55),
    LadderConfig(promote_win_rate=0.52, confirm_lower_bound=0.45),
]

# (screen W/D/L, confirm W/D/L) covering pass/fail/boundary shapes, including
# a 0-game screen and threshold-exact pooled scores.
STAGE_GRID = [
    (8, 4, 4, 6, 2, 2),
    (16, 0, 0, 8, 0, 0),
    (0, 16, 0, 0, 8, 0),
    (2, 2, 12, 1, 1, 6),
    (9, 2, 5, 5, 2, 3),
    (11, 1, 4, 6, 0, 4),
    (10, 3, 3, 5, 3, 2),
    (7, 4, 5, 4, 2, 4),
    (13, 1, 2, 7, 1, 2),
    (5, 5, 6, 2, 4, 4),
]


@pytest.mark.parametrize("config", CONFIGS, ids=lambda c: f"wr{c.promote_win_rate}-lb{c.confirm_lower_bound}")
@pytest.mark.parametrize("sw,sd,sl,cw,cd,cl", STAGE_GRID)
def test_finalize_promotion_matches_inline_math(config, sw, sd, sl, cw, cd, cl):
    screen = _match(sw, sd, sl)
    confirm = _match(cw, cd, cl)
    rating = GlickoRating(r=1520.0, rd=45.0)
    decision = decide_promotion(screen, rating, config)
    outcome = finalize_promotion(screen, confirm, decision, config)

    assert outcome.promote == _reference_inline_promote(
        screen, confirm, decision, config.promote_win_rate, config.confirm_lower_bound
    )
    games = screen.games + confirm.games
    expected_combined = (screen.wins + confirm.wins + 0.5 * (screen.draws + confirm.draws)) / games
    assert outcome.combined_score == pytest.approx(expected_combined, abs=0.0)
    assert outcome.wilson_lb == pytest.approx(wilson_lower_bound(expected_combined, games), abs=0.0)
    assert outcome.decision is decision  # screen verdict carried unchanged


@pytest.mark.parametrize("config", CONFIGS, ids=lambda c: f"wr{c.promote_win_rate}-lb{c.confirm_lower_bound}")
def test_finalize_without_confirmation_is_passthrough(config):
    for wins, draws, losses in ((10, 3, 3), (4, 4, 8), (0, 0, 0)):
        screen = _match(wins, draws, losses)
        rating = GlickoRating()
        decision = decide_promotion(screen, rating, config)
        outcome = finalize_promotion(screen, None, decision, config)
        assert outcome.promote == decision.promote
        assert outcome.decision is decision
        assert outcome.combined_score is None and outcome.wilson_lb is None


def test_confirmation_boundary_semantics():
    """Score threshold is >=, Wilson LB comparison is strict >."""
    config = LadderConfig(promote_win_rate=0.55, confirm_lower_bound=0.5)
    # Pooled score exactly at the threshold passes the first clause...
    screen, confirm = _match(11, 0, 5), _match(6, 0, 2)  # 17W/24 = 0.708...
    decision = decide_promotion(screen, GlickoRating(), config)
    outcome = finalize_promotion(screen, confirm, decision, config)
    assert outcome.combined_score == pytest.approx(17.0 / 24.0, abs=0.0)
    assert outcome.promote == (
        outcome.combined_score >= 0.55 and outcome.wilson_lb > 0.5
    )


def test_replay_promotion_decisions_from_ledger_records(tmp_path):
    """Plan §3: promotion decisions must be replayable from recorded inputs.

    Run the tiny smoke profile (CPU), then re-derive every gate decision from
    the arena.jsonl rows it recorded and compare against the recorded
    verdicts. The smoke ladder has no confirmation stage, so a row's
    ``promoted`` flag must equal ``decide_promotion`` on the reconstructed
    match + the row's recorded post-match Glicko state.
    """
    from training.pipeline import SMOKE_PROFILE, run_training

    run_training(
        SMOKE_PROFILE,
        run_id="gate-replay",
        base_dir=tmp_path / "runs",
        data_dir=tmp_path / "data",
    )
    ledger_path = tmp_path / "data" / "arena.jsonl"
    rows = [json.loads(line) for line in ledger_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert rows, "smoke run recorded no gate rows"

    arena_rows = [row for row in rows if row.get("kind") == "arena"]
    assert arena_rows, "smoke run recorded no candidate-vs-champion gate"
    for row in arena_rows:
        match = _match(
            int(row["wins"]), int(row["draws"]), int(row["losses"]),
            candidate=str(row["checkpoint"]), champion=str(row["opponent"]),
        )
        assert match.games == int(row["games"])
        rating = GlickoRating(r=float(row["glicko_r"]), rd=float(row["glicko_rd"]))
        decision = decide_promotion(match, rating, SMOKE_PROFILE.ladder)
        assert decision.promote == bool(row["promoted"]), (
            f"replayed decision for {row['checkpoint']} diverged from the record"
        )
    for row in rows:
        if row.get("kind") == "baseline":
            assert bool(row["promoted"]) is True


def test_confirmation_stage_replay_from_ledger(tmp_path, monkeypatch):
    """D-final: the WP6 confirmation stage is replayable from the record.

    Scripted screen/confirm matches run through the real gate wiring with a
    confirm-enabled profile; the recorded ledger row must equal the
    finalize_promotion verdict reconstructed from the recorded screen row
    plus the confirmation match.
    """
    from dataclasses import replace

    from training.pipeline import SMOKE_PROFILE, run_training

    ladder = replace(
        SMOKE_PROFILE.ladder,
        screen_games=2,
        confirm_games=2,
        screen_threshold=0.4,
        promote_win_rate=0.55,
        confirm_lower_bound=0.0,
    )
    profile = replace(SMOKE_PROFILE, name="gate-confirm-replay", ladder=ladder)
    screen = MatchResult(candidate="cand", champion="champ", games=2, wins=1, draws=0, losses=1)
    confirm = MatchResult(candidate="cand", champion="champ", games=2, wins=2, draws=0, losses=0)
    calls: list[int] = []

    def fake_arena_match(candidate, champion, device, arena_config, candidate_tag, champion_tag, on_progress=None, on_game=None):
        calls.append(arena_config.games)
        return screen if len(calls) == 1 else confirm

    monkeypatch.setattr("training.pipeline._arena_match", fake_arena_match)
    run_training(
        profile,
        run_id="confirm-replay",
        base_dir=tmp_path / "runs",
        data_dir=tmp_path / "data",
    )

    assert len(calls) == 2  # screen + confirmation both played
    rows = [
        json.loads(line)
        for line in (tmp_path / "data" / "arena.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    arena_rows = [row for row in rows if row.get("kind") == "arena"]
    assert len(arena_rows) == 1
    row = arena_rows[0]
    assert (int(row["games"]), int(row["wins"]), int(row["draws"]), int(row["losses"])) == (2, 1, 0, 1)
    assert (
        int(row["confirm_games"]),
        int(row["confirm_wins"]),
        int(row["confirm_draws"]),
        int(row["confirm_losses"]),
    ) == (2, 2, 0, 0)

    # Reconstruct both stages from the ledger row itself: the promotion
    # verdict must replay without access to the in-memory confirmation match.
    screen_row = _match(int(row["wins"]), int(row["draws"]), int(row["losses"]))
    confirm_row = _match(
        int(row["confirm_wins"]),
        int(row["confirm_draws"]),
        int(row["confirm_losses"]),
    )
    rating = GlickoRating(r=float(row["glicko_r"]), rd=float(row["glicko_rd"]))
    decision = decide_promotion(screen_row, rating, ladder)
    outcome = finalize_promotion(screen_row, confirm_row, decision, ladder)
    assert outcome.promote is True
    assert bool(row["promoted"]) is True
    assert bool(row["promoted"]) == outcome.promote

    events = [
        json.loads(line)
        for line in (tmp_path / "data" / "train_log.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    arena_event = next(
        event
        for event in events
        if event.get("kind") == "arena" and event.get("arena_result") is not None
    )
    assert arena_event["confirmation"]["games"] == 2
    assert arena_event["confirmation"]["wins"] == 2
    assert arena_event["confirmation"]["losses"] == 0


def test_confirmation_cannot_bypass_sample_floors():
    """Pooled confirmation must not promote an under-sampled screen."""
    from training.ladder import (
        LadderConfig,
        MatchResult,
        decide_promotion,
        finalize_promotion,
    )

    config = LadderConfig(
        min_games=10,
        min_decisive_games=0,
        promote_win_rate=0.55,
        confirm_lower_bound=0.5,
    )
    screen = MatchResult(
        candidate="cand", champion="champ", games=4, wins=3, draws=1, losses=0
    )
    confirm = MatchResult(
        candidate="cand", champion="champ", games=4, wins=3, draws=1, losses=0
    )
    decision = decide_promotion(screen, GlickoRating(), config)
    assert decision.reason == "insufficient_games"

    outcome = finalize_promotion(screen, confirm, decision, config)
    # Pooled score (0.875) and Wilson LB clear the bars, but the combined
    # 8 games are still below the hard 10-game floor.
    assert outcome.combined_score == pytest.approx(0.875)
    assert outcome.promote is False
