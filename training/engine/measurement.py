"""CPU-only measurement contracts: evidence, ratings, and pure gate decisions.

This module is a clean extraction target for the tested measurement math in
``training.glicko``, ``training.sprt``, and ``training.ladder``. It has no
NumPy, PyTorch, or live-pipeline dependency. The live trainer is unchanged;
parity tests pin this module to the existing math before any migration.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

MEASUREMENT_SCHEMA_VERSION = 1
DEFAULT_RATING = 1500.0
DEFAULT_RD = 350.0
DEFAULT_SIGMA = 0.06
DEFAULT_TAU = 0.5
GLICKO2_SCALE = 173.7178
_MAX_RD = 350.0
_VOLATILITY_EPSILON = 0.000001
_MAX_ILLINOIS_ITERATIONS = 100
_CELL_EPSILON = 1e-12

Result = Literal["win", "draw", "loss"]
CensoredPolicy = Literal["exclude", "include"]


class MeasurementError(ValueError):
    """Raised when measurement evidence or policy is invalid."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise MeasurementError(message)


def _text(name: str, value: object) -> str:
    _require(isinstance(value, str) and bool(value.strip()), f"{name} must be a non-empty string")
    return value


def _finite(name: str, value: object) -> float:
    _require(
        isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value),
        f"{name} must be a finite number",
    )
    return float(value)


def _check_mapping(
    data: object, required: Sequence[str], optional: Sequence[str] = ()
) -> Mapping[str, object]:
    _require(isinstance(data, Mapping), "expected a mapping")
    required_set = set(required)
    unknown = set(data) - required_set - set(optional)
    _require(not unknown, f"unknown field(s): {sorted(map(str, unknown))}")
    missing = required_set - set(data)
    _require(not missing, f"missing field(s): {sorted(missing)}")
    return data


def _canonical_json(value: object) -> str:
    import json

    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _content_hash(payload: object) -> str:
    import hashlib

    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class Rating:
    """One player's Glicko-2 state on the standard 1500/350 scale."""

    r: float = DEFAULT_RATING
    rd: float = DEFAULT_RD
    sigma: float = DEFAULT_SIGMA

    def __post_init__(self) -> None:
        object.__setattr__(self, "r", _finite("r", self.r))
        object.__setattr__(self, "rd", _finite("rd", self.rd))
        object.__setattr__(self, "sigma", _finite("sigma", self.sigma))
        _require(self.rd > 0.0, "rd must be positive")
        _require(self.sigma > 0.0, "sigma must be positive")

    def to_dict(self) -> dict[str, float]:
        return {"r": self.r, "rd": self.rd, "sigma": self.sigma}

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> Rating:
        _check_mapping(data, (), ("r", "rd", "sigma"))
        return cls(
            r=data.get("r", DEFAULT_RATING),
            rd=data.get("rd", DEFAULT_RD),
            sigma=data.get("sigma", DEFAULT_SIGMA),
        )


@dataclass(frozen=True, slots=True)
class GateGame:
    """One immutable, candidate-perspective game record."""

    index: int
    result: Result
    termination: str
    candidate_color: Literal["white", "black"]
    stage: str = "gate"
    opening_fen: str | None = None
    censored: bool = False

    def __post_init__(self) -> None:
        _require(
            isinstance(self.index, int) and not isinstance(self.index, bool) and self.index >= 0,
            "index must be a non-negative integer",
        )
        _require(self.result in ("win", "draw", "loss"), "result must be win, draw, or loss")
        _text("termination", self.termination)
        _require(self.candidate_color in ("white", "black"), "candidate_color must be white or black")
        _text("stage", self.stage)
        if self.opening_fen is not None:
            _text("opening_fen", self.opening_fen)
        _require(isinstance(self.censored, bool), "censored must be a boolean")

    @property
    def score(self) -> float:
        return {"win": 1.0, "draw": 0.5, "loss": 0.0}[self.result]

    def to_dict(self) -> dict[str, object]:
        return {
            "index": self.index,
            "result": self.result,
            "termination": self.termination,
            "candidate_color": self.candidate_color,
            "stage": self.stage,
            "opening_fen": self.opening_fen,
            "censored": self.censored,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> GateGame:
        _check_mapping(
            data,
            ("index", "result", "termination", "candidate_color"),
            ("stage", "opening_fen", "censored"),
        )
        return cls(
            index=data["index"],
            result=data["result"],
            termination=data["termination"],
            candidate_color=data["candidate_color"],
            stage=data.get("stage", "gate"),
            opening_fen=data.get("opening_fen"),
            censored=data.get("censored", False),
        )


@dataclass(frozen=True, slots=True)
class GateEvidence:
    """Immutable, content-addressed evidence for one gate decision."""

    gate_id: str
    candidate_id: str
    champion_id: str
    games: tuple[GateGame, ...] = ()
    schema_version: int = MEASUREMENT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        _text("gate_id", self.gate_id)
        _text("candidate_id", self.candidate_id)
        _text("champion_id", self.champion_id)
        _require(
            isinstance(self.schema_version, int)
            and not isinstance(self.schema_version, bool)
            and self.schema_version >= 1,
            "schema_version must be a positive integer",
        )
        games = tuple(self.games)
        for game in games:
            _require(isinstance(game, GateGame), "games must contain GateGame records")
        indices = [game.index for game in games]
        _require(len(indices) == len(set(indices)), "game indices must be unique")
        object.__setattr__(self, "games", games)

    @property
    def total_games(self) -> int:
        return len(self.games)

    @property
    def censored_games(self) -> int:
        return sum(game.censored for game in self.games)

    def counted_games(self, policy: CensoredPolicy = "exclude") -> tuple[GateGame, ...]:
        if policy == "include":
            return self.games
        _require(policy == "exclude", "censored policy must be exclude or include")
        return tuple(game for game in self.games if not game.censored)

    def counts(self, policy: CensoredPolicy = "exclude") -> tuple[int, int, int]:
        games = self.counted_games(policy)
        wins = sum(game.result == "win" for game in games)
        draws = sum(game.result == "draw" for game in games)
        losses = sum(game.result == "loss" for game in games)
        return wins, draws, losses

    @property
    def wins(self) -> int:
        return self.counts()[0]

    @property
    def draws(self) -> int:
        return self.counts()[1]

    @property
    def losses(self) -> int:
        return self.counts()[2]

    @property
    def games_played(self) -> int:
        return len(self.counted_games())

    @property
    def decisive_games(self) -> int:
        return self.wins + self.losses

    @property
    def score_rate(self) -> float:
        return score_rate(self.wins, self.draws, self.games_played)

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "gate_id": self.gate_id,
            "candidate_id": self.candidate_id,
            "champion_id": self.champion_id,
            "games": [game.to_dict() for game in self.games],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> GateEvidence:
        _check_mapping(
            data, ("schema_version", "gate_id", "candidate_id", "champion_id", "games")
        )
        raw_games = data["games"]
        _require(isinstance(raw_games, (list, tuple)), "games must be a sequence")
        return cls(
            schema_version=data["schema_version"],
            gate_id=data["gate_id"],
            candidate_id=data["candidate_id"],
            champion_id=data["champion_id"],
            games=tuple(GateGame.from_dict(game) for game in raw_games),
        )

    @property
    def content_hash(self) -> str:
        return _content_hash(self.to_dict())


@dataclass(frozen=True, slots=True)
class PromotionPolicy:
    """Versioned, pure inputs to the promotion decision."""

    threshold: float = 0.55
    rd_cap: float = 150.0
    min_games: int = 0
    min_decisive_games: int = 0
    sprt_elo0: float = 0.0
    sprt_elo1: float = 10.0
    alpha: float = 0.05
    beta: float = 0.05
    wilson_floor: float = 0.0
    wilson_z: float = 1.96
    censored: CensoredPolicy = "exclude"
    schema_version: int = MEASUREMENT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        for name in ("threshold", "rd_cap", "sprt_elo0", "sprt_elo1", "alpha", "beta", "wilson_floor", "wilson_z"):
            object.__setattr__(self, name, _finite(name, getattr(self, name)))
        _require(0.5 < self.threshold <= 1.0, "threshold must be in (0.5, 1]")
        _require(self.rd_cap > 0.0, "rd_cap must be positive")
        for name in ("min_games", "min_decisive_games"):
            value = getattr(self, name)
            _require(
                isinstance(value, int) and not isinstance(value, bool) and value >= 0,
                f"{name} must be a non-negative integer",
            )
        _require(0.0 <= self.sprt_elo0 < self.sprt_elo1, "require 0 <= sprt_elo0 < sprt_elo1")
        _require(0.0 < self.alpha < 1.0 and 0.0 < self.beta < 1.0, "alpha/beta must be in (0, 1)")
        _require(0.0 <= self.wilson_floor <= 1.0, "wilson_floor must be in [0, 1]")
        _require(self.wilson_z > 0.0, "wilson_z must be positive")
        _require(self.censored in ("exclude", "include"), "censored must be exclude or include")
        _require(
            isinstance(self.schema_version, int)
            and not isinstance(self.schema_version, bool)
            and self.schema_version >= 1,
            "schema_version must be a positive integer",
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "threshold": self.threshold,
            "rd_cap": self.rd_cap,
            "min_games": self.min_games,
            "min_decisive_games": self.min_decisive_games,
            "sprt_elo0": self.sprt_elo0,
            "sprt_elo1": self.sprt_elo1,
            "alpha": self.alpha,
            "beta": self.beta,
            "wilson_floor": self.wilson_floor,
            "wilson_z": self.wilson_z,
            "censored": self.censored,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> PromotionPolicy:
        fields = (
            "schema_version",
            "threshold",
            "rd_cap",
            "min_games",
            "min_decisive_games",
            "sprt_elo0",
            "sprt_elo1",
            "alpha",
            "beta",
            "wilson_floor",
            "wilson_z",
            "censored",
        )
        _check_mapping(data, (), fields)
        return cls(**{name: data[name] for name in fields if name in data})


@dataclass(frozen=True, slots=True)
class SPRTState:
    llr: float
    lower: float
    upper: float
    games: int

    @property
    def verdict(self) -> Literal["accept_h1", "accept_h0", "undecided"]:
        if self.llr >= self.upper:
            return "accept_h1"
        if self.llr <= self.lower:
            return "accept_h0"
        return "undecided"

    def to_dict(self) -> dict[str, object]:
        return {
            "llr": round(self.llr, 4),
            "lower": round(self.lower, 4),
            "upper": round(self.upper, 4),
            "games": self.games,
            "verdict": self.verdict,
        }


@dataclass(frozen=True, slots=True)
class PromotionVerdict:
    """The complete, replayable output of a gate decision."""

    promote: bool
    reason: str
    score_rate: float
    threshold: float
    rd: float
    rd_cap: float
    llr: float
    lower: float
    upper: float
    sprt_verdict: str
    wilson_lower: float
    games: int
    decisive_games: int
    censored_games: int

    def to_dict(self) -> dict[str, object]:
        return {
            "promote": self.promote,
            "reason": self.reason,
            "score_rate": self.score_rate,
            "threshold": self.threshold,
            "rd": self.rd,
            "rd_cap": self.rd_cap,
            "llr": self.llr,
            "lower": self.lower,
            "upper": self.upper,
            "sprt_verdict": self.sprt_verdict,
            "wilson_lower": self.wilson_lower,
            "games": self.games,
            "decisive_games": self.decisive_games,
            "censored_games": self.censored_games,
        }


def score_rate(wins: int, draws: int, games: int) -> float:
    """Candidate score share; 0.0 for an empty sample."""

    if games <= 0:
        return 0.0
    return (wins + 0.5 * draws) / games


def wilson_lower_bound(score: float, games: int, z: float = 1.96) -> float:
    """Wilson lower bound for a score in [0, 1] over ``games`` samples."""

    if games <= 0:
        return 0.0
    p = min(max(score, 0.0), 1.0)
    n = float(games)
    denom = 1.0 + z * z / n
    centre = p + z * z / (2.0 * n)
    margin = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n))
    return max(0.0, (centre - margin) / denom)


def expected_score_for(elo_delta: float) -> float:
    return 1.0 / (1.0 + 10.0 ** (-elo_delta / 400.0))


def sprt_bounds(alpha: float = 0.05, beta: float = 0.05) -> tuple[float, float]:
    _require(0.0 < alpha < 1.0 and 0.0 < beta < 1.0, "alpha and beta must be in (0, 1)")
    # Wald bounds: A = (1-beta)/alpha (accept H1), B = beta/(1-alpha).
    return math.log(beta / (1.0 - alpha)), math.log((1.0 - beta) / alpha)


def trinomial_llr(
    wins: int,
    draws: int,
    losses: int,
    elo0: float = 0.0,
    elo1: float = 10.0,
    draw_rate: float | None = None,
) -> float:
    """Fixed-draw-rate trinomial log-likelihood ratio (H1 vs H0)."""

    games = wins + draws + losses
    if games <= 0:
        return 0.0
    observed_draw_rate = draws / games if draw_rate is None else float(draw_rate)
    if observed_draw_rate >= 1.0:
        return 0.0
    half_draws = observed_draw_rate / 2.0
    s0, s1 = expected_score_for(elo0), expected_score_for(elo1)
    w0 = max(s0 - half_draws, _CELL_EPSILON)
    w1 = max(s1 - half_draws, _CELL_EPSILON)
    l0 = max(1.0 - s0 - half_draws, _CELL_EPSILON)
    l1 = max(1.0 - s1 - half_draws, _CELL_EPSILON)
    llr = 0.0
    if wins:
        llr += wins * math.log(w1 / w0)
    if losses:
        llr += losses * math.log(l1 / l0)
    return llr


def sprt_state(
    wins: int,
    draws: int,
    losses: int,
    *,
    elo0: float = 0.0,
    elo1: float = 10.0,
    alpha: float = 0.05,
    beta: float = 0.05,
) -> SPRTState:
    lower, upper = sprt_bounds(alpha, beta)
    return SPRTState(
        llr=trinomial_llr(wins, draws, losses, elo0, elo1),
        lower=lower,
        upper=upper,
        games=wins + draws + losses,
    )


def _g(phi: float) -> float:
    return 1.0 / math.sqrt(1.0 + 3.0 * phi * phi / (math.pi * math.pi))


def _expected(mu: float, mu_opponent: float, phi_opponent: float) -> float:
    return 1.0 / (1.0 + math.exp(-_g(phi_opponent) * (mu - mu_opponent)))


def expected_score(rating: Rating, opponent: Rating) -> float:
    mu = (rating.r - DEFAULT_RATING) / GLICKO2_SCALE
    mu_j = (opponent.r - DEFAULT_RATING) / GLICKO2_SCALE
    phi_j = min(opponent.rd, _MAX_RD) / GLICKO2_SCALE
    return _expected(mu, mu_j, phi_j)


def _volatility(delta: float, phi: float, v: float, sigma: float, tau: float) -> float:
    a = math.log(sigma * sigma)
    phi_sq = phi * phi

    def f(x: float) -> float:
        exp_x = math.exp(x)
        numerator = exp_x * (delta * delta - phi_sq - v - exp_x)
        denominator = 2.0 * (phi_sq + v + exp_x) ** 2
        return numerator / denominator - (x - a) / (tau * tau)

    big_a = a
    if delta * delta > phi_sq + v:
        big_b = math.log(delta * delta - phi_sq - v)
    else:
        k = 1
        while f(a - k * tau) < 0.0 and k < _MAX_ILLINOIS_ITERATIONS:
            k += 1
        big_b = a - k * tau
    f_a, f_b = f(big_a), f(big_b)
    iterations = 0
    while abs(big_b - big_a) > _VOLATILITY_EPSILON and iterations < _MAX_ILLINOIS_ITERATIONS:
        big_c = big_a + (big_a - big_b) * f_a / (f_b - f_a)
        f_c = f(big_c)
        if f_c * f_b <= 0.0:
            big_a, f_a = big_b, f_b
        else:
            f_a = f_a / 2.0
        big_b, f_b = big_c, f_c
        iterations += 1
    return math.exp(big_a / 2.0)


def rate_player(
    rating: Rating, results: Sequence[tuple[Rating, float]], *, tau: float = DEFAULT_TAU
) -> Rating:
    """One Glicko-2 rating period; empty input returns the rating unchanged."""

    if not results:
        return rating
    _require(tau > 0.0, "tau must be positive")
    mu = (rating.r - DEFAULT_RATING) / GLICKO2_SCALE
    phi = min(rating.rd, _MAX_RD) / GLICKO2_SCALE
    v_inverse = 0.0
    delta_sum = 0.0
    for opponent, score in results:
        _require(isinstance(opponent, Rating), "opponent must be a Rating")
        score = _finite("score", score)
        mu_j = (opponent.r - DEFAULT_RATING) / GLICKO2_SCALE
        phi_j = min(opponent.rd, _MAX_RD) / GLICKO2_SCALE
        g_j = _g(phi_j)
        expected = _expected(mu, mu_j, phi_j)
        v_inverse += g_j * g_j * expected * (1.0 - expected)
        delta_sum += g_j * (score - expected)
    v = 1.0 / v_inverse
    delta = v * delta_sum
    sigma_prime = _volatility(delta, phi, v, rating.sigma, tau)
    phi_star = math.sqrt(phi * phi + sigma_prime * sigma_prime)
    phi_prime = 1.0 / math.sqrt(1.0 / (phi_star * phi_star) + 1.0 / v)
    mu_prime = mu + phi_prime * phi_prime * delta_sum
    return Rating(
        r=DEFAULT_RATING + GLICKO2_SCALE * mu_prime,
        rd=min(GLICKO2_SCALE * phi_prime, _MAX_RD),
        sigma=sigma_prime,
    )


def rate_inactive(rating: Rating) -> Rating:
    phi = min(rating.rd, _MAX_RD) / GLICKO2_SCALE
    phi_prime = math.sqrt(phi * phi + rating.sigma * rating.sigma)
    return Rating(r=rating.r, rd=min(GLICKO2_SCALE * phi_prime, _MAX_RD), sigma=rating.sigma)


def rate_match(
    candidate: Rating,
    champion: Rating,
    evidence: GateEvidence,
    *,
    censored: CensoredPolicy = "exclude",
    tau: float = DEFAULT_TAU,
) -> tuple[Rating, Rating]:
    """Rate both sides from the same immutable evidence, candidate perspective."""

    games = evidence.counted_games(censored)
    if not games:
        return candidate, champion
    candidate_scores = [game.score for game in games]
    champion_scores = [1.0 - score for score in candidate_scores]
    return (
        rate_player(candidate, [(champion, score) for score in candidate_scores], tau=tau),
        rate_player(champion, [(candidate, score) for score in champion_scores], tau=tau),
    )


def decide(
    evidence: GateEvidence, candidate_rating: Rating, policy: PromotionPolicy
) -> PromotionVerdict:
    """Pure promotion decision over all stages of immutable gate evidence."""

    _require(isinstance(evidence, GateEvidence), "evidence must be GateEvidence")
    _require(isinstance(candidate_rating, Rating), "candidate_rating must be a Rating")
    _require(isinstance(policy, PromotionPolicy), "policy must be PromotionPolicy")
    games = evidence.counted_games(policy.censored)
    wins = sum(game.result == "win" for game in games)
    draws = sum(game.result == "draw" for game in games)
    losses = sum(game.result == "loss" for game in games)
    total = len(games)
    decisive = wins + losses
    score = score_rate(wins, draws, total)
    wilson = wilson_lower_bound(score, total, policy.wilson_z)
    lower, upper = sprt_bounds(policy.alpha, policy.beta)
    common = {
        "score_rate": score,
        "threshold": policy.threshold,
        "rd": candidate_rating.rd,
        "rd_cap": policy.rd_cap,
        "wilson_lower": wilson,
        "games": total,
        "decisive_games": decisive,
        "censored_games": evidence.censored_games,
    }
    if total == 0:
        return PromotionVerdict(
            promote=False,
            reason="no_games",
            llr=0.0,
            lower=lower,
            upper=upper,
            sprt_verdict="undecided",
            **common,
        )
    if total < policy.min_games:
        return PromotionVerdict(
            promote=False,
            reason="insufficient_games",
            llr=0.0,
            lower=lower,
            upper=upper,
            sprt_verdict="undecided",
            **common,
        )
    if decisive < policy.min_decisive_games:
        return PromotionVerdict(
            promote=False,
            reason="insufficient_decisive_games",
            llr=0.0,
            lower=lower,
            upper=upper,
            sprt_verdict="undecided",
            **common,
        )
    state = sprt_state(
        wins,
        draws,
        losses,
        elo0=policy.sprt_elo0,
        elo1=policy.sprt_elo1,
        alpha=policy.alpha,
        beta=policy.beta,
    )
    verdict_common = {
        **common,
        "llr": state.llr,
        "lower": state.lower,
        "upper": state.upper,
        "sprt_verdict": state.verdict,
    }
    if wilson < policy.wilson_floor:
        return PromotionVerdict(promote=False, reason="hold_wilson_below_floor", **verdict_common)
    if state.verdict == "accept_h1":
        return PromotionVerdict(promote=True, reason="sprt_accept_h1", **verdict_common)
    if score >= policy.threshold and candidate_rating.rd <= policy.rd_cap:
        return PromotionVerdict(promote=True, reason="threshold_with_rd_ok", **verdict_common)
    if state.verdict == "accept_h0":
        return PromotionVerdict(promote=False, reason="hold_sprt_accept_h0", **verdict_common)
    if score >= policy.threshold:
        return PromotionVerdict(promote=False, reason="hold_rd_above_cap", **verdict_common)
    return PromotionVerdict(promote=False, reason="hold_below_threshold", **verdict_common)