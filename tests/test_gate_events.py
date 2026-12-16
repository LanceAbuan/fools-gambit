"""Parity tests for the arena journal event builder (Phase D, D-2).

The builder must reproduce, key-for-key and value-for-value, the event the
pipeline assembled inline. The reference below is the verbatim inline
expression from ``training/pipeline.py`` (pre-extraction).
"""
from __future__ import annotations

import json

from training.gate_events import GateEventInputs, build_gate_journal_event
from training.glicko import GlickoRating, expected_games_to_accept, match_honesty
from training.ladder import LadderConfig, MatchResult, decide_promotion

CFG = LadderConfig()


def _reference_inline(i: GateEventInputs) -> dict[str, object]:
    """Verbatim pre-extraction journal event (pipeline.py ~1679-1730)."""
    last_match = i.match
    confirm = i.confirm_match
    return {
        "kind": "arena",
        "iteration": i.iteration,
        "checkpoint": i.checkpoint_tag,
        "opponent": i.opponent,
        "games": last_match.games if last_match is not None else 0,
        "wins": last_match.wins if last_match is not None else 0,
        "draws": last_match.draws if last_match is not None else 0,
        "losses": last_match.losses if last_match is not None else 0,
        "gate_index": i.iteration,
        "openings": list(last_match.openings) if last_match is not None else [],
        "confirmation": (
            {
                "games": confirm.games,
                "wins": confirm.wins,
                "draws": confirm.draws,
                "losses": confirm.losses,
                "win_rate": confirm.win_rate,
                "openings": list(confirm.openings),
            }
            if confirm is not None
            else None
        ),
        "arena_result": {
            "win_rate": last_match.win_rate,
            "promoted": i.promote,
            "decision": i.decision.to_dict() if i.decision is not None else None,
        }
        if last_match is not None
        else None,
        "sprt": i.decision.to_dict() if i.decision is not None else None,
        "glicko": {
            "candidate_r": round(i.candidate_glicko.r, 2),
            "candidate_rd": round(i.candidate_glicko.rd, 2),
            "champion_r": round(i.champion_glicko.r, 2),
            "champion_rd": round(i.champion_glicko.rd, 2),
        },
        "honesty": i.honesty.to_dict() if i.honesty is not None else None,
        "sprt_games_to_accept": (
            expected_games_to_accept(
                last_match.win_rate,
                last_match.draws / last_match.games if last_match.games else 0.0,
                elo0=i.sprt_elo0,
                elo1=i.sprt_elo1,
                alpha=i.sprt_alpha,
                beta=i.sprt_beta,
            )
            if last_match is not None
            else None
        ),
        "elo": i.champion_elo,
        "loss": i.loss,
        "policy_loss": i.policy_loss,
        "value_loss": i.value_loss,
        "encoder_version": i.encoder_version,
        "regime": i.regime,
        "run_id": i.run_id,
    }


def _inputs(**overrides) -> GateEventInputs:
    match = overrides.pop(
        "match",
        MatchResult(
            candidate="ckpt-000010-0016",
            champion="ckpt-000002-0004",
            games=16,
            wins=9,
            draws=3,
            losses=4,
            openings=("fen-a", "fen-b", "fen-c"),
        ),
    )
    auto_decision = overrides.pop("auto_decision", True)
    decision = overrides.pop("decision", None)
    if decision is None and auto_decision and match is not None:
        decision = decide_promotion(match, GlickoRating(r=1530.0, rd=42.0), CFG)
    defaults = {
        "iteration": 7,
        "checkpoint_tag": "ckpt-000010-0016",
        "opponent": "ckpt-000002-0004",
        "match": match,
        "promote": decision.promote if decision is not None else False,
        "decision": decision,
        "candidate_glicko": GlickoRating(r=1531.234, rd=41.987),
        "champion_glicko": GlickoRating(r=1502.345, rd=38.765),
        "honesty": (
            match_honesty(GlickoRating(r=1531.234, rd=41.987), GlickoRating(r=1502.345, rd=38.765), match.games)
            if match is not None
            else None
        ),
        "sprt_elo0": 0.0,
        "sprt_elo1": 10.0,
        "sprt_alpha": 0.05,
        "sprt_beta": 0.05,
        "champion_elo": 1503.5,
        "loss": 1.234,
        "policy_loss": 0.9,
        "value_loss": 0.334,
        "encoder_version": "v2",
        "regime": "scratch",
        "run_id": "night-v2",
        "confirm_match": None,
    }
    defaults.update(overrides)
    return GateEventInputs(**defaults)


def test_full_arena_event_matches_inline():
    inputs = _inputs()
    assert build_gate_journal_event(inputs) == _reference_inline(inputs)


def test_baseline_event_matches_inline():
    inputs = _inputs(match=None, decision=None, promote=True, opponent="none")
    event = build_gate_journal_event(inputs)
    assert event == _reference_inline(inputs)
    assert event["games"] == 0 and event["arena_result"] is None
    assert event["sprt"] is None and event["honesty"] is None
    assert event["sprt_games_to_accept"] is None
    assert event["openings"] == []


def test_match_without_decision_matches_inline():
    inputs = _inputs(decision=None, auto_decision=False)
    event = build_gate_journal_event(inputs)
    assert event == _reference_inline(inputs)
    assert event["arena_result"]["decision"] is None
    assert event["sprt"] is None


def test_event_keys_and_rounding():
    inputs = _inputs()
    event = build_gate_journal_event(inputs)
    assert set(event) == {
        "kind", "iteration", "checkpoint", "opponent", "games", "wins",
        "draws", "losses", "gate_index", "openings", "confirmation",
        "arena_result", "sprt", "glicko", "honesty", "sprt_games_to_accept",
        "elo", "loss", "policy_loss", "value_loss", "encoder_version",
        "regime", "run_id",
    }
    assert event["confirmation"] is None
    assert event["glicko"] == {
        "candidate_r": 1531.23, "candidate_rd": 41.99,
        "champion_r": 1502.35, "champion_rd": 38.77,
    }
    assert event["arena_result"]["promoted"] is True
    assert set(event["sprt"]) == {
        "promote", "reason", "score_rate", "threshold", "rd", "rd_cap",
        "llr", "lower", "upper", "sprt_verdict",
    }


def test_event_is_json_serializable():
    """The journal appends events as JSONL — the event must serialize."""
    inputs = _inputs()
    json.dumps(build_gate_journal_event(inputs), sort_keys=True)
    json.dumps(build_gate_journal_event(_inputs(match=None, decision=None)), sort_keys=True)


def test_confirmation_stage_is_recorded():
    confirm = MatchResult(
        candidate="ckpt-000010-0016",
        champion="ckpt-000002-0004",
        games=8,
        wins=5,
        draws=2,
        losses=1,
        openings=("fen-confirm-a", "fen-confirm-b"),
    )
    inputs = _inputs(confirm_match=confirm)
    event = build_gate_journal_event(inputs)
    assert event == _reference_inline(inputs)
    assert event["confirmation"] == {
        "games": 8,
        "wins": 5,
        "draws": 2,
        "losses": 1,
        "win_rate": confirm.win_rate,
        "openings": ["fen-confirm-a", "fen-confirm-b"],
    }