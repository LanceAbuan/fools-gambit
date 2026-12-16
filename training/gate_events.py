"""Arena gate journal-event assembly (plan Phase D, slice D-2).

The FS-6 ``kind: "arena"`` journal event is the Watch/metrics feed's source
of truth for a gate: match stats, the opening FENs actually played, the
screen SPRT verdict, both parties' post-match Glicko records, the gate-size
honesty report, and the expected-games-to-accept estimate. It was assembled
inline in ``run_training``; the pure builder here is behavior-identical
(exact keys, exact rounding) and parity-tested against the inline shape.
"""
from __future__ import annotations

from dataclasses import dataclass

from .glicko import GlickoRating, MatchHonesty, expected_games_to_accept
from .ladder import MatchResult, PromotionDecision

__all__ = ["GateEventInputs", "build_gate_journal_event"]


@dataclass(frozen=True)
class GateEventInputs:
    """Everything one arena journal event is built from."""

    iteration: int
    checkpoint_tag: str
    opponent: str
    match: MatchResult | None
    promote: bool
    decision: PromotionDecision | None
    candidate_glicko: GlickoRating
    champion_glicko: GlickoRating
    honesty: MatchHonesty | None
    sprt_elo0: float
    sprt_elo1: float
    sprt_alpha: float
    sprt_beta: float
    champion_elo: float
    loss: float | None
    policy_loss: float | None
    value_loss: float | None
    encoder_version: str
    regime: str
    run_id: str
    confirm_match: MatchResult | None = None


def build_gate_journal_event(inputs: GateEventInputs) -> dict[str, object]:
    """The arena journal event exactly as ``run_training`` assembled it."""

    match = inputs.match
    confirm = inputs.confirm_match
    return {
        "kind": "arena",
        "iteration": inputs.iteration,
        "checkpoint": inputs.checkpoint_tag,
        "opponent": inputs.opponent,
        "games": match.games if match is not None else 0,
        "wins": match.wins if match is not None else 0,
        "draws": match.draws if match is not None else 0,
        "losses": match.losses if match is not None else 0,
        # FB-1: the gate record carries the gate event identity (absolute
        # iteration) and every opening FEN actually played, so any gate is
        # reproducible from (run_seed, gate_index) -> sample_gate_openings.
        "gate_index": inputs.iteration,
        "openings": list(match.openings) if match is not None else [],
        # WP6 confirmation-stage provenance: its own result and fresh-opening
        # set, so pooled promotion decisions are replayable from the journal.
        "confirmation": {
            "games": confirm.games,
            "wins": confirm.wins,
            "draws": confirm.draws,
            "losses": confirm.losses,
            "win_rate": confirm.win_rate,
            "openings": list(confirm.openings),
        }
        if confirm is not None
        else None,
        "arena_result": {
            "win_rate": match.win_rate,
            "promoted": inputs.promote,
            "decision": inputs.decision.to_dict() if inputs.decision is not None else None,
        }
        if match is not None
        else None,
        "sprt": inputs.decision.to_dict() if inputs.decision is not None else None,
        "glicko": {
            "candidate_r": round(inputs.candidate_glicko.r, 2),
            "candidate_rd": round(inputs.candidate_glicko.rd, 2),
            "champion_r": round(inputs.champion_glicko.r, 2),
            "champion_rd": round(inputs.champion_glicko.rd, 2),
        },
        "honesty": inputs.honesty.to_dict() if inputs.honesty is not None else None,
        "sprt_games_to_accept": (
            expected_games_to_accept(
                match.win_rate,
                match.draws / match.games if match.games else 0.0,
                elo0=inputs.sprt_elo0,
                elo1=inputs.sprt_elo1,
                alpha=inputs.sprt_alpha,
                beta=inputs.sprt_beta,
            )
            if match is not None
            else None
        ),
        "elo": inputs.champion_elo,
        "loss": inputs.loss,
        "policy_loss": inputs.policy_loss,
        "value_loss": inputs.value_loss,
        "encoder_version": inputs.encoder_version,
        "regime": inputs.regime,
        "run_id": inputs.run_id,
    }