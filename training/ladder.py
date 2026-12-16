"""Checkpoint ladder + arena gating (plan §5.1 — binding).

Ladder: snapshot the training model on a wall-clock schedule — 5/10/15/20
minutes, then every 20 minutes. Time, not game count, is the experiment axis.
Configurable via `LadderConfig`.

Arena gate: every snapshot plays the reigning champion a match, both colors,
reduced sims. Promotion per the U9 decision rule (`decide_promotion`):
SPRT [elo0, elo1] alpha=beta accept H1, OR the §5.1 >=55% threshold with the
candidate's Glicko-2 RD under `promote_rd_cap`. The ladder IS the
multi-model experiment; the ledger records who beat whom (`training.ledger`),
and per-checkpoint Elo AND Glicko-2 records flow to the metrics feed.

Match play is sequential tonight (slice 1); `ArenaConfig` carries the knobs so
parallelizing later is config work, not a rewrite.
"""
from __future__ import annotations

import logging
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from .glicko import GlickoRating, rate_player
from .openings import sample_gate_openings
from .selfplay import ArenaConfig, Evaluator, SearchConfig, play_match_game
from .sprt import (
    DEFAULT_ALPHA,
    DEFAULT_BETA,
    DEFAULT_ELO0,
    DEFAULT_ELO1,
    sprt_bounds,
    sprt_state,
)

log = logging.getLogger(__name__)

_DEFAULT_ARENA_CONFIG = ArenaConfig()


@dataclass(frozen=True)
class LadderConfig:
    """Wall-clock snapshot schedule + gate rule (§5.1, configurable)."""

    markers_minutes: tuple[float, ...] = (5.0, 10.0, 15.0, 20.0)
    repeat_every_minutes: float = 20.0
    promote_win_rate: float = 0.55
    # WP6: two-stage gate. screen_games > 0 replaces the arena match size
    # with a cheaper screen; a candidate at/above screen_threshold then
    # plays confirm_games on FRESH openings and promotes only when the
    # combined Wilson lower bound beats confirm_lower_bound. 0 = legacy.
    screen_games: int = 0
    screen_threshold: float = 0.52
    confirm_games: int = 0
    confirm_lower_bound: float = 0.5
    base_elo: float = 800.0
    k_factor: float = 32.0
    # U9: SPRT [elo0, elo1] at alpha=beta (RESEARCH_NOTES §3) and the RD cap
    # for the threshold fallback. promote_rd_cap=150 admits exactly the
    # 16-game gates the ladder plays (a fresh candidate lands at RD ~ 122
    # after 16 games; an 8-game gate fails at ~ 162), so the §5.1 fallback
    # stays operative at the current match size while sub-gate smoke matches
    # can no longer promote on noise.
    sprt_elo0: float = DEFAULT_ELO0
    sprt_elo1: float = DEFAULT_ELO1
    sprt_alpha: float = DEFAULT_ALPHA
    sprt_beta: float = DEFAULT_BETA
    promote_rd_cap: float = 150.0
    # MEAS-003: hard sample floors for any promotion path. Defaults preserve
    # legacy behavior; production profiles set explicit values.
    min_games: int = 0
    min_decisive_games: int = 0
    arena: ArenaConfig = field(default_factory=ArenaConfig)

    def __post_init__(self) -> None:
        if not self.markers_minutes:
            raise ValueError("markers_minutes must not be empty")
        if self.repeat_every_minutes <= 0:
            raise ValueError("repeat_every_minutes must be positive")
        if not 0.5 < self.promote_win_rate <= 1.0:
            raise ValueError("promote_win_rate must be in (0.5, 1.0]")
        if self.screen_games < 0 or self.confirm_games < 0:
            raise ValueError("screen_games/confirm_games must be >= 0")
        if not 0.0 <= self.sprt_elo0 < self.sprt_elo1:
            raise ValueError("sprt_elo0 must be < sprt_elo1 (and non-negative)")
        if not 0.0 < self.sprt_alpha < 1.0 or not 0.0 < self.sprt_beta < 1.0:
            raise ValueError("sprt_alpha/sprt_beta must be in (0, 1)")
        if self.promote_rd_cap <= 0:
            raise ValueError("promote_rd_cap must be positive")
        if self.min_games < 0 or self.min_decisive_games < 0:
            raise ValueError("min_games/min_decisive_games must be >= 0")

    def scheduled_minutes(self) -> tuple[float, ...]:
        """Preview the schedule: markers, then repeats through a long horizon.

        ``due_snapshot_minutes`` computes repeats directly and is not bounded by
        this preview; the old 1440-minute horizon silently stopped wall-clock
        checkpoints after one day.
        """
        tail_start = self.markers_minutes[-1] + self.repeat_every_minutes
        horizon = max(1441.0, tail_start + self.repeat_every_minutes * 1000)
        return (*self.markers_minutes, *np.arange(tail_start, horizon, self.repeat_every_minutes))


def due_snapshot_minutes(
    config: LadderConfig, elapsed_minutes: float, last_snapshot_minute: float
) -> list[float]:
    """Ladder times that have come due since the last snapshot.

    Pure function of (schedule, elapsed, last snapshot) so it is unit-testable
    with a fake clock.
    """
    due = [
        m for m in config.markers_minutes if last_snapshot_minute < m <= elapsed_minutes
    ]
    # Repeats are unbounded: compute the first due repeat directly instead of
    # iterating a finite schedule (the old 1440-minute horizon stopped all
    # wall-clock checkpoints after 24 h).
    tail_start = config.markers_minutes[-1] + config.repeat_every_minutes
    if elapsed_minutes >= tail_start:
        if last_snapshot_minute < tail_start:
            candidate = tail_start
        else:
            steps = int(
                (last_snapshot_minute - tail_start) // config.repeat_every_minutes
            ) + 1
            candidate = tail_start + steps * config.repeat_every_minutes
        while candidate <= elapsed_minutes:
            if candidate > last_snapshot_minute:
                due.append(candidate)
            candidate += config.repeat_every_minutes
    return due


def wilson_lower_bound(score: float, games: int, z: float = 1.96) -> float:
    """95 % Wilson lower bound for a score in [0, 1] over `games` samples."""
    if games <= 0:
        return 0.0
    p = min(max(score, 0.0), 1.0)
    n = float(games)
    denom = 1.0 + z * z / n
    centre = p + z * z / (2.0 * n)
    margin = z * ((p * (1.0 - p) / n + z * z / (4.0 * n * n)) ** 0.5)
    return max(0.0, (centre - margin) / denom)


def score_rate(wins: int, draws: int, games: int) -> float:
    """Match score rate: (wins + 0.5 * draws) / games; 0.0 for an empty match."""
    if games <= 0:
        return 0.0
    return (wins + 0.5 * draws) / games


@dataclass(frozen=True)
class MatchResult:
    """A completed candidate-vs-champion match (candidate perspective)."""

    candidate: str
    champion: str
    games: int
    wins: int
    draws: int
    losses: int
    # FB-1: the opening FENs of the games actually played, in game order.
    # Empty for matches run without opening randomization (opening_seed=None),
    # so every pre-FB-1 consumer keeps its exact shape.
    openings: tuple[str, ...] = ()

    @property
    def win_rate(self) -> float:
        return score_rate(self.wins, self.draws, self.games)


def should_promote(match: MatchResult, threshold: float) -> bool:
    """§5.1 promotion rule: candidate replaces champion at >= threshold."""
    return match.games > 0 and match.win_rate >= threshold


def update_match_pair(
    candidate: GlickoRating, champion: GlickoRating, match: MatchResult
) -> tuple[GlickoRating, GlickoRating]:
    """One rating period for BOTH parties of a match (U9).

    The match's games are the period's results: the candidate played them
    with its own scores, the champion with the mirrored scores, each
    against the other's pre-period rating (paper §5 model). Returns
    (candidate', champion'); both records move even though only one of the
    two can end up reigning.
    """
    if match.games <= 0:
        return candidate, champion
    candidate_scores = [1.0] * match.wins + [0.5] * match.draws + [0.0] * match.losses
    champion_scores = [1.0 - s for s in candidate_scores]
    candidate_prime = rate_player(candidate, [(champion, s) for s in candidate_scores])
    champion_prime = rate_player(champion, [(candidate, s) for s in champion_scores])
    return candidate_prime, champion_prime


@dataclass(frozen=True)
class PromotionDecision:
    """The gate's full verdict, carried to the ledger/journal/metrics."""

    promote: bool
    reason: Literal[
        "no_games",
        "sprt_accept_h1",
        "threshold_with_rd_ok",
        "hold_below_threshold",
        "hold_rd_above_cap",
        "hold_sprt_accept_h0",
    ]
    score_rate: float
    threshold: float
    rd: float
    rd_cap: float
    llr: float
    lower: float
    upper: float
    sprt_verdict: str

    def to_dict(self) -> dict[str, object]:
        return {
            "promote": self.promote,
            "reason": self.reason,
            "score_rate": round(self.score_rate, 4),
            "threshold": self.threshold,
            "rd": round(self.rd, 2),
            "rd_cap": self.rd_cap,
            "llr": round(self.llr, 4),
            "lower": round(self.lower, 4),
            "upper": round(self.upper, 4),
            "sprt_verdict": self.sprt_verdict,
        }


def decide_promotion(
    match: MatchResult, candidate_rating: GlickoRating, config: LadderConfig
) -> PromotionDecision:
    """U9 promotion decision — the rule, as a table:

    | # | Path                | Condition (in order)                                | Verdict                |
    |---|---------------------|-----------------------------------------------------|------------------------|
    | 0 | no games            | match.games == 0 (baseline row)                     | HOLD (`no_games`)      |
    | 1 | SPRT accepts H1     | LLR >= ln((1-alpha)/beta) over the candidate's      | PROMOTE                |
    |   |                     | accumulated games vs the champion                   | (`sprt_accept_h1`)     |
    | 2 | threshold + RD cap  | score >= promote_win_rate AND candidate RD <=       | PROMOTE                |
    |   | (§5.1 fallback)     | promote_rd_cap                                      | (`threshold_with_rd_ok`)|
    | 3 | SPRT accepts H0     | LLR <= ln(beta/(1-alpha))                           | HOLD (`hold_sprt_accept_h0`) |
    | 4 | threshold, RD high  | score >= threshold but RD > cap (match too small    | HOLD (`hold_rd_above_cap`)   |
    |   |                     | to trust the score — surface, do not promote)       |                        |
    | 5 | otherwise           | —                                                   | HOLD (`hold_below_threshold`)|

    Rationale (RESEARCH_NOTES §3, U9): 16-game gates carry ~ ±120 Elo of
    noise at 95%, so the bare 0.55 threshold is noise-dominated; SPRT
    [0, 10] alpha=beta=0.05 is the statistically meaningful test but needs
    on the order of 10^3 games to fire at a true +10 (see
    `glicko.expected_games_to_accept`) — impossible at overnight gate
    sizes. Hence the OR: SPRT accepts when it can, the §5.1 threshold
    remains the operative fallback but only above the RD cap (i.e. only
    from matches big enough for its RD to be meaningful). The score/LLR
    relationship makes cases 1 vs 3 mutually exclusive with case 2 in
    practice: at score >= 0.55 the per-game LLR is positive, so a
    threshold pass can never coincide with an H0 accept.
    """
    lower, upper = sprt_bounds(config.sprt_alpha, config.sprt_beta)
    if match.games <= 0:
        return PromotionDecision(
            promote=False,
            reason="no_games",
            score_rate=match.win_rate,
            threshold=config.promote_win_rate,
            rd=candidate_rating.rd,
            rd_cap=config.promote_rd_cap,
            llr=0.0,
            lower=lower,
            upper=upper,
            sprt_verdict="undecided",
        )
    if match.games < config.min_games:
        return PromotionDecision(
            promote=False,
            reason="insufficient_games",
            score_rate=match.win_rate,
            threshold=config.promote_win_rate,
            rd=candidate_rating.rd,
            rd_cap=config.promote_rd_cap,
            llr=0.0,
            lower=lower,
            upper=upper,
            sprt_verdict="undecided",
        )
    if match.wins + match.losses < config.min_decisive_games:
        return PromotionDecision(
            promote=False,
            reason="insufficient_decisive_games",
            score_rate=match.win_rate,
            threshold=config.promote_win_rate,
            rd=candidate_rating.rd,
            rd_cap=config.promote_rd_cap,
            llr=0.0,
            lower=lower,
            upper=upper,
            sprt_verdict="undecided",
        )
    state = sprt_state(
        match.wins,
        match.draws,
        match.losses,
        elo0=config.sprt_elo0,
        elo1=config.sprt_elo1,
        alpha=config.sprt_alpha,
        beta=config.sprt_beta,
    )
    common: dict[str, object] = {
        "score_rate": match.win_rate,
        "threshold": config.promote_win_rate,
        "rd": candidate_rating.rd,
        "rd_cap": config.promote_rd_cap,
        "llr": state.llr,
        "lower": state.lower,
        "upper": state.upper,
        "sprt_verdict": state.verdict,
    }
    if state.verdict == "accept_h1":
        return PromotionDecision(promote=True, reason="sprt_accept_h1", **common)
    if match.win_rate >= config.promote_win_rate and candidate_rating.rd <= config.promote_rd_cap:
        return PromotionDecision(promote=True, reason="threshold_with_rd_ok", **common)
    if state.verdict == "accept_h0":
        return PromotionDecision(promote=False, reason="hold_sprt_accept_h0", **common)
    if match.win_rate >= config.promote_win_rate:
        return PromotionDecision(promote=False, reason="hold_rd_above_cap", **common)
    return PromotionDecision(promote=False, reason="hold_below_threshold", **common)


@dataclass(frozen=True)
class TwoStageOutcome:
    """Final gate verdict: the screen SPRT decision plus the WP6 confirmation.

    ``decision`` is always the screen match's SPRT verdict — the journal,
    metrics ``sprt=`` field, and promote/hold logs carry those fields even
    when the confirmation stage overrides the final ``promote`` flag.
    ``combined_score``/``wilson_lb`` are None when no confirmation ran.
    """

    decision: PromotionDecision
    promote: bool
    combined_score: float | None
    wilson_lb: float | None


def finalize_promotion(
    screen: MatchResult,
    confirm: MatchResult | None,
    decision: PromotionDecision,
    config: LadderConfig,
) -> TwoStageOutcome:
    """Combine the screen gate with the optional confirmation stage (WP6).

    Without confirmation the screen decision stands. With one, the stages
    are pooled and promotion demands BOTH the pooled score at/above
    ``promote_win_rate`` AND a Wilson lower bound strictly above
    ``confirm_lower_bound`` — the exact math the pipeline ran inline before
    this extraction (parity-pinned by tests/test_ladder.py).
    """

    if confirm is None:
        return TwoStageOutcome(
            decision=decision,
            promote=decision.promote,
            combined_score=None,
            wilson_lb=None,
        )
    games = screen.games + confirm.games
    wins = screen.wins + confirm.wins
    draws = screen.draws + confirm.draws
    combined_score = (wins + 0.5 * draws) / games if games else 0.0
    lb = wilson_lower_bound(combined_score, games)
    # The hard sample floors apply to EVERY promotion path, including the
    # confirmation override. Without this recheck, an explicitly
    # under-sampled screen (decision.reason == "insufficient_games") could
    # still be promoted on the pooled score.
    decisive = (screen.wins + screen.losses) + (confirm.wins + confirm.losses)
    if games < config.min_games or decisive < config.min_decisive_games:
        return TwoStageOutcome(
            decision=decision,
            promote=False,
            combined_score=combined_score,
            wilson_lb=lb,
        )
    promote = (
        combined_score >= config.promote_win_rate
        and lb > config.confirm_lower_bound
    )
    return TwoStageOutcome(
        decision=decision,
        promote=promote,
        combined_score=combined_score,
        wilson_lb=lb,
    )


@dataclass(frozen=True)
class MatchGameRecord:
    """One completed arena game, including moves for the public archive."""

    result: str
    candidate_color: str
    termination: str
    sans: tuple[str, ...]
    opening_fen: str | None
    game_index: int


class Arena:
    """Runs a candidate-vs-champion match, both colors, sequential games.

    FB-1: with `ArenaConfig.opening_seed` set, every game starts from a
    seeded opening position — one FEN per game, mirrored across color pairs
    (`training.openings.sample_gate_openings`) — instead of all games sharing
    the initial position (which made deterministic arena play an effective
    sample size of ~2). The seed is a pure function of (run_seed, gate_index)
    supplied by the pipeline, so each gate event reproduces its own set.
    """

    def __init__(
        self,
        candidate_evaluator: Evaluator,
        champion_evaluator: Evaluator,
        config: ArenaConfig = _DEFAULT_ARENA_CONFIG,
        *,
        on_game: Callable[[MatchGameRecord], None] | None = None,
    ) -> None:
        self.candidate_evaluator = candidate_evaluator
        self.champion_evaluator = champion_evaluator
        self.config = config
        self._on_game = on_game
        # Set by ``match`` while an SPRT early-stopped match is iterating.
        # Kept as instance state (rather than a new run() kwarg) so subclasses
        # and test doubles that override run(candidate, champion) keep working.
        self._force_sequential = False

    def _opening_fens(self, games: int) -> tuple[str, ...]:
        """One FEN per planned game, or () when randomization is off."""
        if self.config.opening_seed is None or games < 2:
            return ()
        return sample_gate_openings(games, self.config.opening_seed)

    def run(
        self,
        candidate_tag: str,
        champion_tag: str,
        *,
        sequential: bool = False,
    ) -> Iterator[tuple[str, str, str]]:
        """Play the match game by game; yields (result, candidate_color, termination).

        With `config.parallel > 1` the games run concurrently but are consumed
        in planned game-index order so every result stays paired with its
        opening FEN and colour. ``sequential=True`` (or the internal
        ``_force_sequential`` flag used by ``match`` for SPRT early stopping)
        forces one-at-a-time, color-ordered play so an early stop is a balanced
        prefix.
        """
        games = self.config.games + (self.config.games % 2)  # balance colors
        openings = self._opening_fens(games)
        force_sequential = sequential or self._force_sequential
        parallel = 1 if force_sequential else max(1, min(self.config.parallel, games))

        def play_one(game_index: int) -> tuple[str, str, str]:
            candidate_is_white = game_index % 2 == 0
            if candidate_is_white:
                white_eval, black_eval = self.candidate_evaluator, self.champion_evaluator
            else:
                white_eval, black_eval = self.champion_evaluator, self.candidate_evaluator
            opening_fen = openings[game_index] if openings else None
            arena_search = SearchConfig(
                root_noise=False,
                num_simulations=self.config.num_simulations,
                search_backend=self.config.search_backend,
            )
            record_sans: list[str] = []
            result, termination = play_match_game(
                white_eval,
                black_eval,
                self.config.num_simulations,
                self.config.max_plies,
                white_config=arena_search,
                black_config=arena_search,
                opening_fen=opening_fen,
                record_sans=record_sans,
            )
            candidate_color = "white" if candidate_is_white else "black"
            if self._on_game is not None:
                try:
                    self._on_game(
                        MatchGameRecord(
                            result=result,
                            candidate_color=candidate_color,
                            termination=termination,
                            sans=tuple(record_sans),
                            opening_fen=opening_fen,
                            game_index=game_index,
                        )
                    )
                except Exception:
                    # Archiving is best-effort; it must never abort a gate.
                    log.exception("[ARENA] game archive callback failed")
            return result, candidate_color, termination

        if parallel == 1:
            for game_index in range(games):
                yield play_one(game_index)
            return

        with ThreadPoolExecutor(max_workers=parallel) as pool:
            futures = [pool.submit(play_one, i) for i in range(games)]
            for done, future in enumerate(futures, start=1):
                # Heartbeat: the gate is GPU-bound (torch/ORT inference inside
                # the arena), so process CPU stays low and a log-silence or
                # CPU-activity watchdog cannot tell "gating" from "hung". One
                # line per consumed game gives every supervisor a real signal.
                log.info("[GATE] progress %d/%d games", done, games)
                yield future.result()

    def _run_for_match(
        self,
        candidate_tag: str,
        champion_tag: str,
        *,
        force_sequential: bool,
    ) -> Iterator[tuple[str, str, str]]:
        """Iterate ``run`` with SPRT-safe ordering, preserving override signatures.

        ``match`` must not pass a ``sequential=`` keyword through to ``run``:
        subclasses and test doubles may still implement the original
        ``run(candidate_tag, champion_tag)`` signature. The flag is scoped to
        the generator's lifetime and restored even when the consumer stops
        early.
        """
        previous = self._force_sequential
        self._force_sequential = previous or force_sequential
        try:
            yield from self.run(candidate_tag, champion_tag)
        finally:
            self._force_sequential = previous

    def match(
        self,
        candidate_tag: str,
        champion_tag: str,
        *,
        stop_on_sprt: bool | None = None,
        on_progress: Callable[[int, int], None] | None = None,
    ) -> MatchResult:
        """Play the match and aggregate from the candidate's perspective.

        With `stop_on_sprt` (or the config's `sprt_early_stop`) the match is
        SEQUENTIAL (U9 gate economics): after every even game count — even,
        so the two colors stay balanced at the stop point — the SPRT LLR is
        recomputed and the match stops the moment a bound is crossed. A
        decisive mismatch therefore costs fewer games than the configured
        maximum; at the default gate size the bounds are unreachable, making
        the stop a provable no-op (see RESEARCH_NOTES §3 pre-registration).
        """
        early_stop = self.config.sprt_early_stop if stop_on_sprt is None else stop_on_sprt
        planned = self.config.games + (self.config.games % 2)
        openings = self._opening_fens(planned)
        wins = draws = losses = 0
        games = 0
        played_openings: list[str] = []
        for result, candidate_color, _termination in self._run_for_match(
            candidate_tag, champion_tag, force_sequential=early_stop
        ):
            games += 1
            if on_progress is not None:
                on_progress(games, planned)
            if openings:
                played_openings.append(openings[games - 1])
            # SCORE FROM THE CANDIDATE'S PERSPECTIVE. Counting "1-0" as a win
            # regardless of colour cancels any consistent strength gap to
            # exactly 0.500 when openings are mirrored (candidate wins as White
            # -> "1-0", wins as Black -> "0-1"), which silently froze promotion
            # and produced the bogus "no measurable progress" conclusion.
            if result == "1/2-1/2":
                draws += 1
            elif (result == "1-0") == (candidate_color == "white"):
                wins += 1
            else:
                losses += 1
            if (
                early_stop
                and games % 2 == 0
                and sprt_state(
                    wins, draws, losses,
                    elo0=self.config.sprt_elo0,
                    elo1=self.config.sprt_elo1,
                    alpha=self.config.sprt_alpha,
                    beta=self.config.sprt_beta,
                ).verdict
                != "undecided"
            ):
                log.info(
                    "[ARENA] sequential stop at %d games (SPRT %s)",
                    games,
                    sprt_state(wins, draws, losses,
                               elo0=self.config.sprt_elo0,
                               elo1=self.config.sprt_elo1,
                               alpha=self.config.sprt_alpha,
                               beta=self.config.sprt_beta).verdict,
                )
                break
        match_result = MatchResult(
            candidate=candidate_tag,
            champion=champion_tag,
            games=games,
            wins=wins,
            draws=draws,
            losses=losses,
            openings=tuple(played_openings),
        )
        log.info(
            "[ARENA] %s vs %s: %d games (of %d planned), +%.1f-%.1f-%d (score %.3f)%s",
            candidate_tag,
            champion_tag,
            games,
            planned,
            wins,
            draws,
            losses,
            match_result.win_rate,
            f", {len(match_result.openings)} openings" if match_result.openings else "",
        )
        return match_result


def update_elo(
    candidate_elo: float,
    champion_elo: float,
    match: MatchResult,
    k_factor: float,
) -> tuple[float, float]:
    """One K-factor Elo update from a match; returns (candidate, champion).

    MEAS-002: the update uses the per-game score residual
    ``wins + 0.5*draws - games*expected`` (summed over the match), not the
    match-level ``win_rate - expected``. Match size therefore scales the
    update: a 64-0 shutout moves Elo 64x as much as a 1-0 result. The
    transfer stays symmetric - the candidate gains exactly what the
    champion loses.
    """
    if match.games <= 0:
        return candidate_elo, champion_elo
    expected = 1.0 / (1.0 + 10.0 ** ((champion_elo - candidate_elo) / 400.0))
    score = match.wins + 0.5 * match.draws
    delta = k_factor * (score - match.games * expected)
    return candidate_elo + delta, champion_elo - delta
