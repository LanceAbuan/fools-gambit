"""Stockfish-anchored Elo estimation feed.

Reads the results ``scripts/bench_sf.py`` appends to ``data/sf_bench.jsonl``
(kind ``sf_bench``) and the SF-vs-SF ladder calibration it writes to
``data/sf_calibration.json`` (kind ``sf_calibration``). The fit mirrors
``scripts/bench_sf.py --mode fit`` (Bernoulli MLE over r_bot, bracket +
golden-section refinement, Fisher-information 95% CI) but serves one honest
JSON snapshot for the backend: ``GET /api/stockfish/elo`` and the additive
``stockfish_elo`` key on ``GET /api/metrics``.

Both files are written by an offline benchmark script and may be absent,
truncated, appended mid-write, or hold malformed rows. Nothing in this module
raises to its callers: every messy state maps to an explicit status
(``estimated`` / ``unmeasured`` / ``binary_missing`` / ``error``) plus a note
that says what is actually known.
"""
from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel

from . import config, stockfish

log = logging.getLogger(__name__)

SF_BENCH_KIND = "sf_bench"
CALIBRATION_KIND = "sf_calibration"
SOURCE = "data/sf_bench.jsonl"

STATUS_ESTIMATED: Literal["estimated"] = "estimated"
STATUS_UNMEASURED: Literal["unmeasured"] = "unmeasured"
STATUS_BINARY_MISSING: Literal["binary_missing"] = "binary_missing"
STATUS_ERROR: Literal["error"] = "error"
Status = Literal["estimated", "unmeasured", "binary_missing", "error"]

# Fit constants mirror scripts/bench_sf.py exactly (pure stdlib math).
ELO_SCALE = 400.0
ELO_LOG_BASE = 10.0
BOUND_LOW_SCORE = 0.02
BOUND_HIGH_SCORE = 0.98
CI95_Z = 1.96
FIT_START_ELO = 800.0
FIT_INITIAL_STEP = 200.0
FIT_MAX_BRACKET_STEPS = 64
FIT_BRACKET_GROWTH = 2.0
GOLDEN_MIN_WIDTH = 0.05
GOLDEN_MAX_ITERS = 200
# Only activates for pathological (but finite) calibration ratings; normal
# fits are numerically identical to the benchmark script.
EXPONENT_OVERFLOW_GUARD = 300.0
LOG_PROB_FLOOR = 1e-300


class EloBound(BaseModel):
    """One-sided honest Elo bound when the point estimate is saturated."""

    kind: Literal["upper", "lower"]
    elo: float


class CalibrationMeta(BaseModel):
    """Anchor description of the SF calibration ladder used for the fit."""

    anchor_rung: str
    anchor_elo: float
    updated_at: float | None


class RungResult(BaseModel):
    """One calibrated Stockfish rung's aggregated benchmark result."""

    preset: str
    games: int
    wins: int
    draws: int
    losses: int
    score_rate: float
    opponent_elo: float
    skill: int | None
    nodes: int | None


class StockfishEloSnapshot(BaseModel):
    """Full payload served by ``GET /api/stockfish/elo``."""

    available: bool
    status: Status
    elo: float | None
    ci95: list[float] | None
    elo_se: float | None
    bound: EloBound | None
    games: int
    score_rate: float | None
    checkpoint: str | None
    tag: str | None
    sims: int | None
    updated_at: float | None
    calibration: CalibrationMeta | None
    rungs: list[RungResult]
    source: str
    note: str


class StockfishEloSummary(BaseModel):
    """Compact summary embedded additively in ``/api/metrics``."""

    available: bool
    status: Status
    elo: float | None
    ci95: list[float] | None
    bound: EloBound | None
    games: int
    score_rate: float | None
    checkpoint: str | None
    updated_at: float | None
    note: str


@dataclass(frozen=True)
class _BenchRow:
    """One validated ``sf_bench`` row matched to a calibrated preset."""

    preset: str
    games: int
    wins: int
    draws: int
    losses: int
    opponent_elo: float
    ts: float | None
    tag: str | None
    checkpoint: str | None
    sims: int | None
    skill: int | None
    nodes: int | None
    line_index: int

    @property
    def score_sum(self) -> float:
        """Points scored in this bench row (win = 1, draw = 0.5)."""
        return self.wins + 0.5 * self.draws


@dataclass(frozen=True)
class _CalibrationLoad:
    """Result of parsing the calibration file (never raises)."""

    ratings: dict[str, float]
    info: CalibrationMeta | None
    missing: bool = False
    error: str | None = None


@dataclass(frozen=True)
class _BenchLoad:
    """Result of parsing the benchmark JSONL file (never raises)."""

    rows: list[_BenchRow]
    missing: bool = False
    error: str | None = None
    malformed: int = 0


def _as_finite_float(value: Any) -> float | None:
    """Finite float from a JSON number, else None (bool/NaN/Inf/strings rejected)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _as_int(value: Any) -> int | None:
    """Integral JSON number as int, else None (bool/non-integral/NaN rejected)."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and math.isfinite(value) and value.is_integer():
        return int(value)
    return None


def _as_nonneg_int(value: Any) -> int | None:
    """Non-negative integral value, else None."""
    number = _as_int(value)
    if number is None or number < 0:
        return None
    return number


def _as_positive_int(value: Any) -> int | None:
    """Strictly positive integral value, else None."""
    number = _as_int(value)
    if number is None or number <= 0:
        return None
    return number


def _as_str_or_none(value: Any) -> str | None:
    """Non-empty string value, else None."""
    if isinstance(value, str) and value:
        return value
    return None


def _binary_available() -> bool:
    """True when server.stockfish can resolve a binary; never raises."""
    try:
        return stockfish.resolve_binary() is not None
    except Exception:
        log.warning("stockfish binary resolution failed", exc_info=True)
        return False


def _elo_gap(score: float) -> float:
    """Elo difference implied by a score in [0, 1] (clamped away from 0/1)."""
    s = min(max(score, BOUND_LOW_SCORE), BOUND_HIGH_SCORE)
    return -ELO_SCALE * math.log10(1.0 / s - 1.0)


def _expected_score(r_bot: float, opp: float) -> float:
    """Expected score of a bot rated ``r_bot`` against an opponent rated ``opp``."""
    exponent = (opp - r_bot) / ELO_SCALE
    if exponent >= EXPONENT_OVERFLOW_GUARD:
        return 0.0
    if exponent <= -EXPONENT_OVERFLOW_GUARD:
        return 1.0
    return 1.0 / (1.0 + ELO_LOG_BASE ** exponent)


def _neg_log_likelihood(r_bot: float, games: list[tuple[float, int, float]]) -> float:
    """Negative Bernoulli log-likelihood of the observed scores at ``r_bot``."""
    ll = 0.0
    for score_sum, n, opp in games:
        expected = _expected_score(r_bot, opp)
        if score_sum > 0.0:
            ll += score_sum * math.log(max(expected, LOG_PROB_FLOOR))
        if score_sum < n:
            ll += (n - score_sum) * math.log(max(1.0 - expected, LOG_PROB_FLOOR))
    return -ll


def _fit_bot_elo(games: list[tuple[float, int, float]]) -> float:
    """MLE Elo via exponential bracket expansion + golden-section refine.

    Copied from ``scripts/bench_sf.py --mode fit`` so the server and the CLI
    agree on the point estimate.
    """
    center = FIT_START_ELO
    f_center = _neg_log_likelihood(center, games)
    step = FIT_INITIAL_STEP
    bracket: tuple[float, float] | None = None
    for _ in range(FIT_MAX_BRACKET_STEPS):
        left = center - step
        right = center + step
        f_left = _neg_log_likelihood(left, games)
        f_right = _neg_log_likelihood(right, games)
        if f_left > f_center and f_right > f_center:
            bracket = (left, right)
            break
        if f_left <= f_center:
            center = left
            f_center = f_left
        else:
            center = right
            f_center = f_right
        step *= FIT_BRACKET_GROWTH
    if bracket is None:  # defensive: NLL is convex for non-saturated games
        bracket = (center - step, center + step)
    lo, hi = bracket
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    c = hi - phi * (hi - lo)
    d = lo + phi * (hi - lo)
    fc = _neg_log_likelihood(c, games)
    fd = _neg_log_likelihood(d, games)
    for _ in range(GOLDEN_MAX_ITERS):
        if hi - lo < GOLDEN_MIN_WIDTH:
            break
        if fc < fd:
            hi, d, fd = d, c, fc
            c = hi - phi * (hi - lo)
            fc = _neg_log_likelihood(c, games)
        else:
            lo, c, fc = c, d, fd
            d = lo + phi * (hi - lo)
            fd = _neg_log_likelihood(d, games)
    return (lo + hi) / 2.0


def _fisher_se(r_bot: float, games: list[tuple[float, int, float]]) -> float | None:
    """Fisher-information standard error of the fitted Elo, or None if invalid."""
    information = 0.0
    for _score_sum, n, opp in games:
        p = _expected_score(r_bot, opp)
        information += n * p * (1.0 - p)
    if not math.isfinite(information) or information <= 0.0:
        return None
    se = (ELO_SCALE / math.log(ELO_LOG_BASE)) / math.sqrt(information)
    if not math.isfinite(se):
        return None
    return se


def _load_calibration(path: Path) -> _CalibrationLoad:
    """Parse the SF calibration file into usable ratings + anchor metadata."""
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return _CalibrationLoad({}, None, missing=True)
    except (OSError, UnicodeError) as exc:
        log.warning("stockfish elo: cannot read calibration %s: %s", path, exc)
        return _CalibrationLoad({}, None, error=f"calibration file unreadable: {exc}")
    try:
        data = json.loads(raw)
    except ValueError as exc:
        return _CalibrationLoad({}, None, error=f"calibration file is not valid JSON: {exc}")
    if not isinstance(data, dict):
        return _CalibrationLoad({}, None, error="calibration file is not a JSON object")
    kind = data.get("kind")
    if kind is not None and kind != CALIBRATION_KIND:
        return _CalibrationLoad({}, None, error=f"calibration file has unexpected kind {kind!r}")
    ratings_raw = data.get("ratings")
    if not isinstance(ratings_raw, dict):
        return _CalibrationLoad({}, None, error="calibration file has no ratings mapping")
    ratings: dict[str, float] = {}
    for preset, value in ratings_raw.items():
        if not isinstance(preset, str) or not preset:
            continue
        elo = _as_finite_float(value)
        if elo is not None:
            ratings[preset] = elo
    info: CalibrationMeta | None = None
    anchor = data.get("anchor")
    if isinstance(anchor, dict):
        rung = _as_str_or_none(anchor.get("rung"))
        elo = _as_finite_float(anchor.get("elo"))
        if rung is not None and elo is not None:
            info = CalibrationMeta(
                anchor_rung=rung,
                anchor_elo=elo,
                updated_at=_as_finite_float(data.get("ts")),
            )
    return _CalibrationLoad(ratings, info)


def _parse_bench_row(
    rec: dict[str, Any],
    *,
    ratings: dict[str, float],
    line_index: int,
) -> _BenchRow | None:
    """Validate one JSON object into a matched bench row, else None."""
    if rec.get("kind") != SF_BENCH_KIND:
        return None
    preset = rec.get("preset")
    if not isinstance(preset, str) or preset not in ratings:
        return None
    games = _as_positive_int(rec.get("games"))
    wins = _as_nonneg_int(rec.get("wins"))
    draws = _as_nonneg_int(rec.get("draws"))
    losses = _as_nonneg_int(rec.get("losses"))
    if games is None or wins is None or draws is None or losses is None:
        return None
    if wins + draws + losses != games:
        return None
    return _BenchRow(
        preset=preset,
        games=games,
        wins=wins,
        draws=draws,
        losses=losses,
        opponent_elo=ratings[preset],
        ts=_as_finite_float(rec.get("ts")),
        tag=_as_str_or_none(rec.get("tag")),
        checkpoint=_as_str_or_none(rec.get("checkpoint")),
        sims=_as_positive_int(rec.get("sims")),
        skill=_as_nonneg_int(rec.get("skill")),
        nodes=_as_nonneg_int(rec.get("nodes")),
        line_index=line_index,
    )


def _load_bench(path: Path, ratings: dict[str, float]) -> _BenchLoad:
    """Parse benchmark JSONL, skipping malformed lines/rows without raising."""
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return _BenchLoad([], missing=True)
    except (OSError, UnicodeError) as exc:
        log.warning("stockfish elo: cannot read bench %s: %s", path, exc)
        return _BenchLoad([], error=f"benchmark file unreadable: {exc}")
    rows: list[_BenchRow] = []
    malformed = 0
    for line_index, line in enumerate(text.splitlines()):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            rec = json.loads(stripped)
        except (ValueError, TypeError):
            malformed += 1
            continue
        if not isinstance(rec, dict):
            malformed += 1
            continue
        if rec.get("kind") != SF_BENCH_KIND:
            continue
        row = _parse_bench_row(rec, ratings=ratings, line_index=line_index)
        if row is None:
            # Rows for uncalibrated presets are valid records we simply don't
            # use; only records that claimed sf_bench but failed validation are
            # counted as malformed.
            preset = rec.get("preset")
            if not isinstance(preset, str) or preset in ratings:
                malformed += 1
            continue
        rows.append(row)
    return _BenchLoad(rows, malformed=malformed)


def _row_rank(row: _BenchRow) -> tuple[float, int]:
    """Chronological ordering key: finite ``ts`` then line order (latest wins)."""
    return (row.ts if row.ts is not None else float("-inf"), row.line_index)


def _select_latest_group(rows: list[_BenchRow]) -> list[_BenchRow]:
    """Newest tag/checkpoint group's latest row per preset, weak->strong order."""
    groups: dict[tuple[str | None, str | None], dict[str, _BenchRow]] = {}
    group_rank: dict[tuple[str | None, str | None], tuple[float, int]] = {}
    for row in rows:
        key = (row.tag, row.checkpoint)
        bucket = groups.setdefault(key, {})
        existing = bucket.get(row.preset)
        if existing is None or _row_rank(row) >= _row_rank(existing):
            bucket[row.preset] = row
        rank = _row_rank(bucket[row.preset])
        if key not in group_rank or rank > group_rank[key]:
            group_rank[key] = rank
    if not groups:
        return []
    newest_key = max(group_rank, key=lambda key: group_rank[key])
    selected = list(groups[newest_key].values())
    return sorted(selected, key=lambda row: (row.opponent_elo, row.preset))


def _payload(
    *,
    available: bool,
    status: Status,
    note: str,
    elo: float | None = None,
    ci95: list[float] | None = None,
    elo_se: float | None = None,
    bound: EloBound | None = None,
    games: int = 0,
    score_rate: float | None = None,
    checkpoint: str | None = None,
    tag: str | None = None,
    sims: int | None = None,
    updated_at: float | None = None,
    calibration: CalibrationMeta | None = None,
    rungs: list[RungResult] | None = None,
) -> StockfishEloSnapshot:
    """Build a fully shaped snapshot model with contract defaults."""
    return StockfishEloSnapshot(
        available=available,
        status=status,
        elo=elo,
        ci95=ci95,
        elo_se=elo_se,
        bound=bound,
        games=games,
        score_rate=score_rate,
        checkpoint=checkpoint,
        tag=tag,
        sims=sims,
        updated_at=updated_at,
        calibration=calibration,
        rungs=rungs if rungs is not None else [],
        source=SOURCE,
        note=note,
    )


def _build_snapshot() -> StockfishEloSnapshot:
    """Assemble the snapshot from the calibration + benchmark files."""
    available = _binary_available()
    idle_status: Status = STATUS_UNMEASURED if available else STATUS_BINARY_MISSING

    calibration = _load_calibration(config.SF_CALIBRATION_PATH)
    if calibration.error is not None:
        return _payload(
            available=available,
            status=STATUS_ERROR,
            note=calibration.error,
        )
    calibration_info = calibration.info
    if not calibration.ratings:
        if calibration.missing:
            data_note = "calibration file missing (run scripts/bench_sf.py --mode calibrate)"
        else:
            data_note = "calibration file has no usable ratings"
        if not available:
            data_note = f"stockfish binary not found; {data_note}"
        return _payload(
            available=available,
            status=idle_status,
            note=data_note,
            calibration=calibration_info,
        )

    bench = _load_bench(config.SF_BENCH_PATH, calibration.ratings)
    if bench.error is not None:
        return _payload(
            available=available,
            status=STATUS_ERROR,
            note=bench.error,
            calibration=calibration_info,
        )
    if not bench.rows:
        if bench.missing:
            data_note = "benchmark results missing (run scripts/bench_sf.py --mode bench)"
        else:
            data_note = "benchmark file has no usable sf_bench rows for calibrated presets"
        if bench.malformed:
            data_note += f"; {bench.malformed} malformed line(s) ignored"
        if not available:
            data_note = f"stockfish binary not found; {data_note}"
        return _payload(
            available=available,
            status=idle_status,
            note=data_note,
            calibration=calibration_info,
        )

    selected = _select_latest_group(bench.rows)
    total_n = sum(row.games for row in selected)
    if not selected or total_n <= 0:
        data_note = "benchmark file has no usable sf_bench rows for calibrated presets"
        if not available:
            data_note = f"stockfish binary not found; {data_note}"
        return _payload(
            available=available,
            status=idle_status,
            note=data_note,
            calibration=calibration_info,
        )

    total_score = sum(row.score_sum for row in selected)
    overall_rate = total_score / total_n
    rungs = [
        RungResult(
            preset=row.preset,
            games=row.games,
            wins=row.wins,
            draws=row.draws,
            losses=row.losses,
            score_rate=row.score_sum / row.games,
            opponent_elo=row.opponent_elo,
            skill=row.skill,
            nodes=row.nodes,
        )
        for row in selected
    ]
    ranked = sorted(selected, key=_row_rank, reverse=True)
    latest = ranked[0]
    updated_at = max((row.ts for row in selected if row.ts is not None), default=None)
    sims = next((row.sims for row in ranked if row.sims is not None), None)
    malformed_note = (
        f"; {bench.malformed} malformed line(s) ignored" if bench.malformed else ""
    )
    binary_note = "" if available else "; stockfish binary not found (stored results served)"
    common: dict[str, Any] = {
        "available": available,
        "games": total_n,
        "score_rate": overall_rate,
        "checkpoint": latest.checkpoint,
        "tag": latest.tag,
        "sims": sims,
        "updated_at": updated_at,
        "calibration": calibration_info,
        "rungs": rungs,
    }
    if total_score == 0.0:
        weakest = min(row.opponent_elo for row in selected)
        bound = EloBound(kind="upper", elo=weakest + _elo_gap(BOUND_LOW_SCORE))
        note = (
            f"0/{total_n} scored - point estimate undefined (NLL saturated); "
            f"honest upper bound vs weakest rung played{malformed_note}{binary_note}"
        )
        return _payload(status=STATUS_ESTIMATED, note=note, bound=bound, **common)
    if total_score == float(total_n):
        strongest = max(row.opponent_elo for row in selected)
        bound = EloBound(kind="lower", elo=strongest + _elo_gap(BOUND_HIGH_SCORE))
        note = (
            f"{total_n}/{total_n} scored - point estimate undefined (NLL saturated); "
            f"honest lower bound vs strongest rung played{malformed_note}{binary_note}"
        )
        return _payload(status=STATUS_ESTIMATED, note=note, bound=bound, **common)

    fit_games = [(row.score_sum, row.games, row.opponent_elo) for row in selected]
    fitted = _fit_bot_elo(fit_games)
    elo_se = _fisher_se(fitted, fit_games)
    ci95 = (
        [fitted - CI95_Z * elo_se, fitted + CI95_Z * elo_se]
        if elo_se is not None
        else None
    )
    note = (
        f"estimated by Bernoulli MLE from {total_n} games across "
        f"{len(selected)} rung(s){malformed_note}{binary_note}"
    )
    return _payload(
        status=STATUS_ESTIMATED,
        note=note,
        elo=round(fitted, 1),
        ci95=ci95,
        elo_se=elo_se,
        **common,
    )


def snapshot() -> dict[str, Any]:
    """Full Stockfish Elo snapshot (never raises; failures become status error)."""
    try:
        return _build_snapshot().model_dump()
    except Exception:
        log.exception("stockfish elo snapshot failed")
        return _payload(
            available=_binary_available(),
            status=STATUS_ERROR,
            note="stockfish elo snapshot failed; see server logs",
        ).model_dump()


def summary() -> dict[str, Any]:
    """Compact Stockfish Elo summary for the additive ``/api/metrics`` key."""
    try:
        payload = snapshot()
        return StockfishEloSummary(
            available=payload["available"],
            status=payload["status"],
            elo=payload["elo"],
            ci95=payload["ci95"],
            bound=payload["bound"],
            games=payload["games"],
            score_rate=payload["score_rate"],
            checkpoint=payload["checkpoint"],
            updated_at=payload["updated_at"],
            note=payload["note"],
        ).model_dump()
    except Exception:
        log.exception("stockfish elo summary failed")
        return StockfishEloSummary(
            available=_binary_available(),
            status=STATUS_ERROR,
            elo=None,
            ci95=None,
            bound=None,
            games=0,
            score_rate=None,
            checkpoint=None,
            updated_at=None,
            note="stockfish elo summary failed; see server logs",
        ).model_dump()