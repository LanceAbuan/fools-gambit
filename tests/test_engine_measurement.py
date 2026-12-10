"""Parity tests for the CPU-only measurement contracts.

The reference implementations remain ``training.glicko``, ``training.sprt``,
and ``training.ladder``. These tests prove the clean engine contracts match
them before any live-pipeline migration.
"""

from __future__ import annotations

import pytest

from training.engine.measurement import (
    GateEvidence,
    GateGame,
    MeasurementError,
    PromotionPolicy,
    Rating,
    decide,
    expected_score,
    rate_inactive,
    rate_match,
    rate_player,
    sprt_bounds,
    sprt_state,
    trinomial_llr,
    wilson_lower_bound,
)
from training.glicko import GlickoRating
from training.glicko import expected_score as legacy_expected_score
from training.glicko import rate_inactive as legacy_rate_inactive
from training.glicko import rate_player as legacy_rate_player
from training.ladder import LadderConfig, MatchResult, decide_promotion, update_match_pair
from training.ladder import wilson_lower_bound as legacy_wilson_lower_bound
from training.sprt import sprt_bounds as legacy_sprt_bounds
from training.sprt import sprt_state as legacy_sprt_state
from training.sprt import trinomial_llr as legacy_trinomial_llr


def make_game(index: int, result: str, *, stage: str = "gate", censored: bool = False) -> GateGame:
    return GateGame(
        index=index,
        result=result,
        termination="ply_cap" if censored else "game-over",
        candidate_color="white" if index % 2 == 0 else "black",
        stage=stage,
        censored=censored,
    )


def make_evidence(
    wins: int,
    draws: int,
    losses: int,
    *,
    stage: str = "gate",
    censored_wins: int = 0,
) -> GateEvidence:
    games: list[GateGame] = []
    index = 0
    for result, count in (("win", wins), ("draw", draws), ("loss", losses)):
        for _ in range(count):
            games.append(make_game(index, result, stage=stage))
            index += 1
    for _ in range(censored_wins):
        games.append(make_game(index, "win", stage=stage, censored=True))
        index += 1
    return GateEvidence("gate-1", "candidate", "champion", tuple(games))


def legacy_decision(evidence: GateEvidence, rating: Rating, policy: PromotionPolicy):
    wins, draws, losses = evidence.counts(policy.censored)
    match = MatchResult(
        candidate=evidence.candidate_id,
        champion=evidence.champion_id,
        games=wins + draws + losses,
        wins=wins,
        draws=draws,
        losses=losses,
    )
    config = LadderConfig(
        promote_win_rate=policy.threshold,
        promote_rd_cap=policy.rd_cap,
        min_games=policy.min_games,
        min_decisive_games=policy.min_decisive_games,
        sprt_elo0=policy.sprt_elo0,
        sprt_elo1=policy.sprt_elo1,
        sprt_alpha=policy.alpha,
        sprt_beta=policy.beta,
    )
    return decide_promotion(match, GlickoRating(rating.r, rating.rd, rating.sigma), config)


def assert_decision_matches_legacy(evidence: GateEvidence, rating: Rating, policy: PromotionPolicy):
    actual = decide(evidence, rating, policy)
    expected = legacy_decision(evidence, rating, policy)
    assert actual.promote == expected.promote
    assert actual.reason == expected.reason
    assert actual.score_rate == pytest.approx(expected.score_rate)
    assert actual.threshold == expected.threshold
    assert actual.rd == pytest.approx(expected.rd)
    assert actual.rd_cap == expected.rd_cap
    assert actual.llr == pytest.approx(expected.llr)
    assert actual.lower == pytest.approx(expected.lower)
    assert actual.upper == pytest.approx(expected.upper)
    assert actual.sprt_verdict == expected.sprt_verdict


def test_rating_defaults_match_legacy():
    assert Rating().to_dict() == GlickoRating().to_dict()


@pytest.mark.parametrize(
    ("candidate", "champion"),
    [
        (Rating(), Rating()),
        (Rating(r=1600, rd=80), Rating(r=1450, rd=200)),
        (Rating(r=1464.06, rd=151.52, sigma=0.05999), Rating(r=1700, rd=300)),
    ],
)
def test_expected_score_matches_legacy(candidate, champion):
    legacy_candidate = GlickoRating(candidate.r, candidate.rd, candidate.sigma)
    legacy_champion = GlickoRating(champion.r, champion.rd, champion.sigma)
    assert expected_score(candidate, champion) == pytest.approx(
        legacy_expected_score(legacy_candidate, legacy_champion)
    )


def test_rate_player_and_inactive_match_legacy():
    player = Rating(r=1500, rd=200, sigma=0.06)
    legacy_player = GlickoRating(r=1500, rd=200, sigma=0.06)
    results = [
        (Rating(r=1400, rd=30), 1.0),
        (Rating(r=1550, rd=100), 0.0),
        (Rating(r=1700, rd=300), 0.0),
    ]
    legacy_results = [
        (GlickoRating(r=1400, rd=30), 1.0),
        (GlickoRating(r=1550, rd=100), 0.0),
        (GlickoRating(r=1700, rd=300), 0.0),
    ]
    actual = rate_player(player, results)
    expected = legacy_rate_player(legacy_player, legacy_results)
    assert actual.r == pytest.approx(expected.r)
    assert actual.rd == pytest.approx(expected.rd)
    assert actual.sigma == pytest.approx(expected.sigma)
    assert rate_inactive(player).to_dict() == legacy_rate_inactive(legacy_player).to_dict()


@pytest.mark.parametrize(
    ("wins", "draws", "losses"),
    [
        (0, 0, 0),
        (8, 8, 0),
        (110, 0, 0),
        (0, 0, 110),
        (5000, 0, 5000),
        (0, 16, 0),
        (3, 5, 2),
    ],
)
def test_sprt_math_matches_legacy(wins, draws, losses):
    assert sprt_bounds() == legacy_sprt_bounds()
    assert trinomial_llr(wins, draws, losses) == pytest.approx(
        legacy_trinomial_llr(wins, draws, losses)
    )
    actual = sprt_state(wins, draws, losses)
    expected = legacy_sprt_state(wins, draws, losses)
    assert actual.to_dict() == expected.to_dict()


@pytest.mark.parametrize(
    ("score", "games"),
    [(0.5, 64), (0.6, 128), (0.6, 32), (0.0, 10), (0.7, 0)],
)
def test_wilson_bound_matches_legacy(score, games):
    assert wilson_lower_bound(score, games) == pytest.approx(
        legacy_wilson_lower_bound(score, games)
    )


def test_rate_match_matches_legacy_pair_update():
    evidence = make_evidence(8, 8, 0)
    candidate, champion = Rating(r=1550, rd=120), Rating(r=1500, rd=100)
    match = MatchResult("candidate", "champion", games=16, wins=8, draws=8, losses=0)
    actual_candidate, actual_champion = rate_match(candidate, champion, evidence)
    expected_candidate, expected_champion = update_match_pair(
        GlickoRating(candidate.r, candidate.rd, candidate.sigma),
        GlickoRating(champion.r, champion.rd, champion.sigma),
        match,
    )
    assert actual_candidate.r == pytest.approx(expected_candidate.r)
    assert actual_candidate.rd == pytest.approx(expected_candidate.rd)
    assert actual_champion.r == pytest.approx(expected_champion.r)
    assert actual_champion.rd == pytest.approx(expected_champion.rd)


@pytest.mark.parametrize(
    ("wins", "draws", "losses", "rating", "policy"),
    [
        (0, 0, 0, Rating(), PromotionPolicy()),
        (4, 0, 0, Rating(), PromotionPolicy(min_games=10)),
        (2, 16, 2, Rating(), PromotionPolicy(min_decisive_games=8)),
        (110, 0, 0, Rating(), PromotionPolicy()),
        (0, 0, 110, Rating(), PromotionPolicy()),
        (9, 0, 7, Rating(rd=100), PromotionPolicy()),
        (9, 0, 7, Rating(rd=200), PromotionPolicy()),
        (8, 0, 8, Rating(rd=100), PromotionPolicy()),
        (8, 8, 0, Rating(rd=100), PromotionPolicy()),
    ],
)
def test_decision_matches_legacy_table(wins, draws, losses, rating, policy):
    assert_decision_matches_legacy(make_evidence(wins, draws, losses), rating, policy)


def test_decision_consumes_screen_and_confirmation_stages_together():
    evidence = GateEvidence(
        "gate-two-stage",
        "candidate",
        "champion",
        (
            *(make_game(i, "win", stage="screen") for i in range(8)),
            *(make_game(8 + i, "loss", stage="confirm") for i in range(8)),
        ),
    )
    verdict = decide(evidence, Rating(rd=100), PromotionPolicy(wilson_floor=0.5))
    assert verdict.games == 16
    assert verdict.score_rate == 0.5
    assert verdict.reason == "hold_wilson_below_floor"
    assert verdict.promote is False


def test_censored_games_are_excluded_by_default_and_explicitly_counted():
    evidence = make_evidence(8, 8, 0, censored_wins=3)
    verdict = decide(evidence, Rating(rd=100), PromotionPolicy())
    assert evidence.total_games == 19
    assert evidence.censored_games == 3
    assert verdict.games == 16
    assert verdict.censored_games == 3
    assert verdict.score_rate == 0.75


def test_censored_games_can_be_included_by_policy():
    evidence = make_evidence(0, 0, 0, censored_wins=2)
    assert decide(evidence, Rating(), PromotionPolicy()).reason == "no_games"
    verdict = decide(evidence, Rating(), PromotionPolicy(censored="include"))
    assert verdict.games == 2
    assert verdict.score_rate == 1.0


def test_evidence_round_trip_and_content_hash_are_stable():
    evidence = GateEvidence(
        "gate-1",
        "candidate",
        "champion",
        (
            make_game(0, "win", stage="screen"),
            make_game(1, "draw", stage="confirm", censored=True),
        ),
    )
    restored = GateEvidence.from_dict(evidence.to_dict())
    assert restored == evidence
    assert restored.content_hash == evidence.content_hash
    assert GateEvidence.from_dict(evidence.to_dict()).content_hash == evidence.content_hash


def test_policy_round_trip():
    policy = PromotionPolicy(threshold=0.6, min_games=32, wilson_floor=0.5)
    assert PromotionPolicy.from_dict(policy.to_dict()) == policy


def test_unknown_fields_and_duplicate_indices_are_rejected():
    with pytest.raises(MeasurementError, match="unknown field"):
        GateGame.from_dict(
            {
                "index": 0,
                "result": "win",
                "termination": "game-over",
                "candidate_color": "white",
                "extra": True,
            }
        )
    with pytest.raises(MeasurementError, match="unknown field"):
        GateEvidence.from_dict(
            {
                "schema_version": 1,
                "gate_id": "g",
                "candidate_id": "c",
                "champion_id": "h",
                "games": [],
                "extra": True,
            }
        )
    with pytest.raises(MeasurementError, match="unique"):
        GateEvidence("g", "c", "h", (make_game(0, "win"), make_game(0, "loss")))


def test_invalid_policy_and_rating_are_rejected():
    with pytest.raises(MeasurementError):
        PromotionPolicy(threshold=0.5)
    with pytest.raises(MeasurementError):
        PromotionPolicy(min_games=-1)
    with pytest.raises(MeasurementError):
        Rating(rd=0)
    with pytest.raises(MeasurementError):
        Rating(sigma=0)


def test_decision_is_pure_and_repeatable():
    evidence = make_evidence(9, 0, 7)
    policy = PromotionPolicy()
    rating = Rating(rd=100)
    first = decide(evidence, rating, policy)
    second = decide(evidence, rating, policy)
    assert first == second
    assert evidence.games[0].result == "win"

def test_sprt_bounds_asymmetric_matches_legacy():
    assert sprt_bounds(0.05, 0.10) == legacy_sprt_bounds(0.05, 0.10)


def test_rate_player_caps_rd_at_350():
    updated = rate_player(Rating(), [(Rating(r=10000, rd=1), 1.0)])
    assert updated.rd == 350.0
