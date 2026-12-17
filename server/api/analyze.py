"""Position analysis API: evaluate any FEN with the Fool's NN and Stockfish.

``POST /api/analyze`` returns one normalized, client-friendly report for a
position (the pinned analysis contract, §14.0 style). The Fool runs a short
PUCT MCTS at the requested visit budget; Stockfish runs a dedicated, kept-warm
UCI engine at the requested depth. Either engine can be omitted, and either
engine failing degrades to ``{"available": false, "error": ...}`` for that
engine instead of failing the request — the client calls this while the user
edits/plays, so one broken dependency must never blank the panel.

Successful payloads are cached in-process by
``(fen, sorted engines, visits, depth, multipv)`` (LRU 256, 10 min TTL) and
error payloads are never cached, so a debounced client re-analysis of the same
position is essentially free.

Blocking work (torch MCTS, UCI round-trips) always runs on a dedicated
bounded analysis executor, never on the default executor that gameplay
persistence uses. Two module-level locks keep the box sane:
:data:`_FOOL_LOCK` serializes MCTS searches (one GPU evaluator, one search at
a time) and :data:`_SF_LOCK` serializes the single warm analysis engine. An
admission semaphore in front of both engine paths fails fast instead of
parking an unbounded queue of worker threads.
"""
from __future__ import annotations

import asyncio
import logging
import math
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Literal

import chess
import chess.engine
from fastapi import APIRouter, HTTPException
from pydantic import (
    BaseModel,
    Field,
    SerializationInfo,
    SerializerFunctionWrapHandler,
    field_validator,
    model_serializer,
)

from .. import model_server, stockfish

router = APIRouter()
log = logging.getLogger(__name__)

EngineName = Literal["fool", "stockfish"]
TerminalKind = Literal["checkmate", "stalemate", "insufficient", "seventyfive", "fivefold"]

DEFAULT_ENGINES: tuple[EngineName, ...] = ("fool", "stockfish")
DEFAULT_VISITS = 96
MIN_VISITS = 8
MAX_VISITS = 400
DEFAULT_DEPTH = 16
MIN_DEPTH = 6
MAX_DEPTH = 22
DEFAULT_MULTIPV = 3
MIN_MULTIPV = 1
MAX_MULTIPV = 5
# Input bounds validated on the event loop before any FEN parsing/admission.
MAX_FEN_LENGTH = 128
MAX_ANALYZE_ENGINES = 2

FOOL_LABEL = "The Fool (trained)"
STOCKFISH_LABEL = "Stockfish"
NO_CHAMPION_ERROR = "no trained champion yet"
NO_BINARY_ERROR = "stockfish binary not found"

CACHE_MAX_ENTRIES = 256
CACHE_TTL_S = 600.0  # 10 minutes
MAX_PV_PLIES = 6  # keep the payload small; the first plies carry the story
ANALYSIS_ENGINE_OPTIONS: dict[str, int] = {"Threads": 1, "Hash": 32}  # stay off the box's back
MIN_EXPECTED_WHITE = 0.002
MAX_EXPECTED_WHITE = 0.998

# One search at a time: the champion evaluator is a single model instance.
_FOOL_LOCK = threading.Lock()
# Admission control: the engine locks serialise the actual work, but an
# unbounded queue of callers would still park a worker thread each. Two engine
# calls in flight, the rest fail fast with an in-band "queue full" report.
_ANALYZE_SLOTS = 2
# One admitted request can run both engines concurrently, so the pool holds
# two requests' worth of work. Bounded: analysis must never grow the default
# executor that gameplay persistence depends on.
_ANALYZE_WORKERS = 4
_ANALYZE_ADMIT_TIMEOUT_S = 0.05
QUEUE_FULL_ERROR = "analysis queue is full; retry shortly"

ANALYSIS_TIME_LIMIT_S = 30.0
ANALYSIS_HARD_TIMEOUT_S = 45.0
STOCKFISH_REQUEST_TIMEOUT_S = ANALYSIS_HARD_TIMEOUT_S + 5.0
SHUTDOWN_LOCK_TIMEOUT_S = 2.0
SHUTDOWN_DRAIN_TIMEOUT_S = 3.0
FOOL_LOCK_TIMEOUT_S = ANALYSIS_TIME_LIMIT_S
STOCKFISH_LOCK_TIMEOUT_S = ANALYSIS_TIME_LIMIT_S

_analyze_semaphore: asyncio.Semaphore | None = None
_ANALYZE_EXECUTOR: ThreadPoolExecutor | None = None
_closing = threading.Event()
_inflight: set[asyncio.Future[Any]] = set()


def _executor() -> ThreadPoolExecutor:
    global _ANALYZE_EXECUTOR
    if _ANALYZE_EXECUTOR is None:
        _ANALYZE_EXECUTOR = ThreadPoolExecutor(
            max_workers=_ANALYZE_WORKERS, thread_name_prefix="fsg-analyze"
        )
    return _ANALYZE_EXECUTOR


def _semaphore() -> asyncio.Semaphore:
    """Lazily bind the semaphore to the running loop (module import is loop-free)."""
    global _analyze_semaphore
    if _analyze_semaphore is None:
        _analyze_semaphore = asyncio.Semaphore(_ANALYZE_SLOTS)
    return _analyze_semaphore


async def _admit() -> bool:
    """Take one analysis slot, failing fast instead of queueing a worker."""
    if _closing.is_set():
        return False
    try:
        await asyncio.wait_for(_semaphore().acquire(), timeout=_ANALYZE_ADMIT_TIMEOUT_S)
    except TimeoutError:
        return False
    return True


async def _run_admitted_analysis(
    func: Callable[..., Any],
    timeout: float,
    *args: Any,
) -> Any:
    """Run one blocking engine call on the dedicated analysis executor.

    The caller must already hold one admission slot. The slot is released only
    when the worker thread actually exits: an async timeout bounds the HTTP
    response but a still-running thread must not free capacity for another
    worker to pile up behind it.
    """
    loop = asyncio.get_running_loop()
    semaphore = _semaphore()
    released = False

    def _release_once() -> None:
        nonlocal released
        if not released:
            released = True
            semaphore.release()

    try:
        future = loop.run_in_executor(_executor(), func, *args)
    except BaseException:
        _release_once()
        raise
    _inflight.add(future)
    future.add_done_callback(_inflight.discard)

    def _release_later(done: asyncio.Future[Any]) -> None:
        # Retrieve the exception so asyncio does not warn "never retrieved";
        # exception() only raises CancelledError when the future is cancelled.
        if not done.cancelled():
            done.exception()
        _release_once()

    try:
        return await asyncio.wait_for(asyncio.shield(future), timeout=timeout)
    finally:
        if future.done():
            _release_once()
        else:
            future.add_done_callback(_release_later)


# One UCI round-trip at a time on the shared warm analysis engine.
_SF_LOCK = threading.Lock()
# Short metadata lock for the engine/spawn slots so shutdown/force-drop can
# observe and take over an in-progress spawn even while _SF_LOCK is held
# across popen_uci/configure.
_SF_STATE_LOCK = threading.Lock()
_sf_engine: chess.engine.SimpleEngine | None = None
_sf_spawning: chess.engine.SimpleEngine | None = None

CacheKey = tuple[str, tuple[str, ...], int, int, int, str]


class _NoChampionError(RuntimeError):
    """No trained champion is available for the Fool engine."""


class _SearchCapacityError(RuntimeError):
    """The shared evaluator is busy or the Fool search timed out."""


class _StockfishUnavailableError(RuntimeError):
    """Stockfish cannot be used (missing binary, failed spawn, crash)."""


# ---------------------------------------------------------------------------
# Request / response models
# ---------------------------------------------------------------------------


class AnalyzeIn(BaseModel):
    """One analysis request. Out-of-range visits/depth are clamped, not rejected."""

    fen: str = Field(
        min_length=1,
        max_length=MAX_FEN_LENGTH,
        description="Position to analyze, as a FEN string.",
    )
    engines: list[EngineName] = Field(
        default_factory=lambda: list(DEFAULT_ENGINES),
        min_length=1,
        max_length=MAX_ANALYZE_ENGINES,
        description="Which engines to run (default: both). Duplicates are ignored.",
    )
    visits: int = Field(
        default=DEFAULT_VISITS,
        description=f"Fool MCTS simulations, clamped to {MIN_VISITS}..{MAX_VISITS}.",
    )
    depth: int = Field(
        default=DEFAULT_DEPTH,
        description=f"Stockfish search depth, clamped to {MIN_DEPTH}..{MAX_DEPTH}.",
    )
    multipv: int = Field(
        default=DEFAULT_MULTIPV,
        ge=MIN_MULTIPV,
        le=MAX_MULTIPV,
        description=f"Top moves reported per engine ({MIN_MULTIPV}..{MAX_MULTIPV}).",
    )

    @field_validator("visits", mode="before")
    @classmethod
    def _clamp_visits(cls, value: Any) -> int:
        """Clamp the Fool visit budget to the contract range."""
        return _clamp_int(value, MIN_VISITS, MAX_VISITS)

    @field_validator("depth", mode="before")
    @classmethod
    def _clamp_depth(cls, value: Any) -> int:
        """Clamp the Stockfish depth to the contract range."""
        return _clamp_int(value, MIN_DEPTH, MAX_DEPTH)

    @field_validator("engines")
    @classmethod
    def _dedupe_engines(cls, value: list[EngineName]) -> list[EngineName]:
        """Drop duplicate engine names while preserving request order."""
        deduped: list[EngineName] = []
        for name in value:
            if name not in deduped:
                deduped.append(name)
        return deduped


class FoolTopMove(BaseModel):
    """One root move from the Fool's MCTS."""

    uci: str = Field(description="Move in UCI notation.")
    san: str = Field(description="Move in SAN notation.")
    visits: int = Field(description="MCTS visit count for this root move.")
    q: float = Field(description="Mover-POV expected value after this move, [-1, 1].")


class FoolAnalysis(BaseModel):
    """The Fool's report. ``available=false`` carries only ``error`` meaningfully."""

    available: bool = Field(description="Whether the Fool produced a real analysis.")
    label: str = Field(default=FOOL_LABEL, description="Display name.")
    checkpoint: str | None = Field(default=None, description="Champion checkpoint tag.")
    elo: float | None = Field(default=None, description="Champion Elo, when known.")
    visits: int | None = Field(default=None, description="MCTS simulations actually run.")
    root_value: float | None = Field(
        default=None, description="Side-to-move POV root value, [-1, 1]."
    )
    score_cp: int | None = Field(default=None, description="White-POV centipawns.")
    mate: int | None = Field(default=None, description="Always null: the Fool has no mate score.")
    expected_white: float | None = Field(default=None, description="White expected score, [0, 1].")
    best_move: str | None = Field(default=None, description="Best move in UCI, null when terminal.")
    best_san: str | None = Field(default=None, description="Best move in SAN.")
    pv: list[str] = Field(default_factory=list, description="Principal variation in SAN (best move only).")
    top: list[FoolTopMove] = Field(default_factory=list, description="Top moves by visit count.")
    elapsed_ms: int | None = Field(default=None, description="Analysis wall time in milliseconds.")
    error: str | None = Field(default=None, description="Failure reason when unavailable.")


class StockfishTopMove(BaseModel):
    """One MultiPV line from Stockfish."""

    uci: str = Field(description="First move of the line, in UCI.")
    san: str | None = Field(default=None, description="First move of the line, in SAN.")
    score_cp: int | None = Field(default=None, description="White-POV centipawns (null on mate).")
    mate: int | None = Field(default=None, description="White-POV mate distance in moves, or null.")
    pv: list[str] = Field(default_factory=list, description="Line continuation in SAN.")


class StockfishAnalysis(BaseModel):
    """Stockfish's report. ``available=false`` carries only ``error`` meaningfully."""

    available: bool = Field(description="Whether Stockfish produced a real analysis.")
    label: str = Field(default=STOCKFISH_LABEL, description="Display name.")
    depth: int | None = Field(default=None, description="Requested search depth.")
    score_cp: int | None = Field(default=None, description="White-POV centipawns (null on mate).")
    mate: int | None = Field(default=None, description="White-POV mate distance in moves, or null.")
    expected_white: float | None = Field(default=None, description="White expected score, [0, 1].")
    best_move: str | None = Field(default=None, description="Best move in UCI, null when terminal.")
    best_san: str | None = Field(default=None, description="Best move in SAN.")
    pv: list[str] = Field(default_factory=list, description="Principal variation in SAN.")
    top: list[StockfishTopMove] = Field(default_factory=list, description="Top MultiPV lines.")
    elapsed_ms: int | None = Field(default=None, description="Analysis wall time in milliseconds.")
    error: str | None = Field(default=None, description="Failure reason when unavailable.")


class AnalyzeEngines(BaseModel):
    """Per-engine reports; only requested engines appear in the response."""

    fool: FoolAnalysis | None = Field(default=None, description="The Fool's analysis, when requested.")
    stockfish: StockfishAnalysis | None = Field(
        default=None, description="Stockfish's analysis, when requested."
    )

    @model_serializer(mode="wrap")
    def _drop_unrequested(
        self,
        handler: SerializerFunctionWrapHandler,
        info: SerializationInfo,
    ) -> dict[str, Any]:
        """Serialize only the engines that were requested (no ``null`` placeholders)."""
        data = handler(self)
        return {name: value for name, value in data.items() if value is not None}


class AnalyzeOut(BaseModel):
    """Normalized analysis payload for one position."""

    fen: str = Field(description="Normalized FEN of the analyzed position.")
    turn: Literal["white", "black"] = Field(description="Side to move.")
    terminal: TerminalKind | None = Field(
        default=None, description="Terminal state, or null when the position is live."
    )
    engines: AnalyzeEngines = Field(description="Per-engine reports (requested engines only).")


# ---------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------


class _ResponseCache:
    """Tiny thread-safe LRU + TTL cache for successful analysis payloads."""

    def __init__(self, max_entries: int = CACHE_MAX_ENTRIES, ttl: float = CACHE_TTL_S) -> None:
        self._max_entries = max_entries
        self._ttl = ttl
        self._entries: OrderedDict[CacheKey, tuple[float, dict[str, Any]]] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: CacheKey) -> dict[str, Any] | None:
        """Return the cached payload for ``key`` or None when absent/expired."""
        now = time.monotonic()
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return None
            expires_at, payload = entry
            if expires_at <= now:
                del self._entries[key]
                return None
            self._entries.move_to_end(key)
            return payload

    def put(self, key: CacheKey, payload: dict[str, Any]) -> None:
        """Store ``payload`` for ``key``, dropping the least recently used entries."""
        with self._lock:
            self._entries[key] = (time.monotonic() + self._ttl, payload)
            self._entries.move_to_end(key)
            while len(self._entries) > self._max_entries:
                self._entries.popitem(last=False)

    def clear(self) -> None:
        """Drop every cached payload."""
        with self._lock:
            self._entries.clear()


_CACHE = _ResponseCache()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _clamp_int(value: Any, low: int, high: int) -> int:
    """Coerce ``value`` to int and clamp it into ``[low, high]``."""
    try:
        number = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("must be an integer") from exc
    return max(low, min(high, number))


def _elapsed_ms(started: float) -> int:
    """Milliseconds elapsed since a ``time.perf_counter()`` reading."""
    return round((time.perf_counter() - started) * 1000.0)


def _parse_fen(fen: str) -> chess.Board:
    """Parse a FEN into a board; 422 with a generic detail when invalid.

    Never echo the submitted FEN (or parser exception text that may include
    it) back in the error response.
    """
    try:
        return chess.Board(fen)
    except (ValueError, RecursionError):
        raise HTTPException(status_code=422, detail="invalid fen: malformed FEN") from None


def _terminal_kind(board: chess.Board) -> TerminalKind | None:
    """Classify a terminal position, or None when play continues."""
    if board.is_checkmate():
        return "checkmate"
    if board.is_stalemate():
        return "stalemate"
    if board.is_insufficient_material():
        return "insufficient"
    if board.is_seventyfive_moves():
        return "seventyfive"
    if board.is_fivefold_repetition():
        return "fivefold"
    return None


def _cp_from_expected(expected_white: float) -> int:
    """White-POV centipawns from a white expected score (pinned logistic inverse).

    ``cp = round(-400 * log10(1/E - 1))`` with E clamped so the log is finite and
    E=0.5 maps to 0.
    """
    expected = min(max(float(expected_white), MIN_EXPECTED_WHITE), MAX_EXPECTED_WHITE)
    return round(-400.0 * math.log10(1.0 / expected - 1.0))


def _expected_from_score(score_cp: int | None, mate: int | None) -> float:
    """White expected score from a white-POV cp / mate score."""
    if mate is not None:
        return 1.0 if mate > 0 else 0.0
    if score_cp is None:
        return 0.5
    return 1.0 / (1.0 + 10.0 ** (-score_cp / 400.0))


def _unavailable_fool(error: str, elapsed_ms: int) -> dict[str, Any]:
    """The Fool's failure shape (full stable keys, error set)."""
    return {
        "available": False,
        "label": FOOL_LABEL,
        "checkpoint": None,
        "elo": None,
        "visits": None,
        "root_value": None,
        "score_cp": None,
        "mate": None,
        "expected_white": None,
        "best_move": None,
        "best_san": None,
        "pv": [],
        "top": [],
        "elapsed_ms": elapsed_ms,
        "error": error,
    }


def _unavailable_stockfish(error: str, depth: int, elapsed_ms: int) -> dict[str, Any]:
    """Stockfish's failure shape (full stable keys, error set)."""
    return {
        "available": False,
        "label": STOCKFISH_LABEL,
        "depth": depth,
        "score_cp": None,
        "mate": None,
        "expected_white": None,
        "best_move": None,
        "best_san": None,
        "pv": [],
        "top": [],
        "elapsed_ms": elapsed_ms,
        "error": error,
    }


def _terminal_entries(board: chess.Board, engines: list[EngineName], depth: int) -> dict[str, Any]:
    """Engine entries for a terminal position: no search, fixed draw/mate values."""
    checkmate = board.is_checkmate()
    # Pinned terminal values: draws are 0.5 for White; a checkmate is won for the
    # side that is NOT to move, so White's expectation is 0 when White is mated.
    expected_white = (0.0 if board.turn == chess.WHITE else 1.0) if checkmate else 0.5
    mate = 0 if checkmate else None
    root_value = -1.0 if checkmate else 0.0  # side-to-move POV
    reports: dict[str, Any] = {}
    for name in engines:
        if name == "fool":
            reports[name] = {
                "available": True,
                "label": FOOL_LABEL,
                "checkpoint": None,
                "elo": None,
                "visits": 0,
                "root_value": root_value,
                "score_cp": None,
                "mate": mate,
                "expected_white": expected_white,
                "best_move": None,
                "best_san": None,
                "pv": [],
                "top": [],
                "elapsed_ms": 0,
                "error": None,
            }
        else:
            reports[name] = {
                "available": True,
                "label": STOCKFISH_LABEL,
                "depth": depth,
                "score_cp": None,
                "mate": mate,
                "expected_white": expected_white,
                "best_move": None,
                "best_san": None,
                "pv": [],
                "top": [],
                "elapsed_ms": 0,
                "error": None,
            }
    return reports


# ---------------------------------------------------------------------------
# Fool engine
# ---------------------------------------------------------------------------


def _fool_analyze_sync(
    board: chess.Board,
    visits: int,
    multipv: int,
    champion: Any = None,
) -> dict[str, Any]:
    """Blocking Fool analysis: one MCTS root, then mover-POV q for each top move.

    Runs on a worker thread under :data:`_FOOL_LOCK`. Values follow the training
    convention: every evaluator value is from the side-to-move's perspective at
    that board, so the mover's expectation after pushing a move is ``-value``.
    """
    # Lazy: importing training pulls torch; API boot and non-NN games never pay it.
    from training.selfplay import MCTSSearch, SearchConfig, encode_move, terminal_value

    if not _FOOL_LOCK.acquire(timeout=FOOL_LOCK_TIMEOUT_S):
        raise _SearchCapacityError("fool analysis busy; retry shortly")
    try:
        if _closing.is_set():
            raise _SearchCapacityError("analysis engine is shutting down")
        if champion is None:
            champion = model_server.current()
        if champion is None:
            raise _NoChampionError(NO_CHAMPION_ERROR)
        # Share model_server's evaluator search slots with live NN games so an
        # analysis request and two game searches cannot over-subscribe the GPU.
        if not model_server.acquire_search_slot(timeout=0.05):
            raise _SearchCapacityError("fool analysis capacity reached; retry shortly")
        try:
            search = MCTSSearch(
                champion.evaluator,
                SearchConfig(num_simulations=visits, root_noise=False),
            )
            result = search.search(board)

            legal = list(board.legal_moves)
            visits_by_move = {
                move: float(result.visit_counts[encode_move(board, move)]) for move in legal
            }
            ranked = sorted(legal, key=lambda move: visits_by_move[move], reverse=True)[:multipv]

            top: list[dict[str, Any]] = []
            for move in ranked:
                san = board.san(move)
                child = board.copy(stack=False)
                child.push(move)
                if child.is_game_over(claim_draw=True):
                    # Terminal children have exact values; never ask the value head.
                    q = -terminal_value(child)
                else:
                    _logits, values = champion.evaluator.evaluate([child])
                    q = -float(values[0])  # child is the opponent's turn: negate
                top.append(
                    {
                        "uci": move.uci(),
                        "san": san,
                        "visits": int(visits_by_move[move]),
                        "q": round(q, 4),
                    }
                )

            best = result.chosen_move
            if best is None and ranked:
                best = ranked[0]
            best_san = board.san(best) if best is not None else None
            best_uci = best.uci() if best is not None else None

            root_value = float(result.root_value)
            expected_white = (
                (root_value + 1.0) / 2.0 if board.turn == chess.WHITE else (1.0 - root_value) / 2.0
            )

            return {
                "available": True,
                "label": FOOL_LABEL,
                "checkpoint": str(champion.tag),
                "elo": float(champion.elo),
                "visits": visits,
                "root_value": round(root_value, 4),
                "score_cp": _cp_from_expected(expected_white),
                "mate": None,
                "expected_white": round(expected_white, 4),
                "best_move": best_uci,
                "best_san": best_san,
                "pv": [best_san] if best_san else [],
                "top": top,
                "elapsed_ms": None,  # the async wrapper measures wall time
                "error": None,
            }
        finally:
            model_server.release_search_slot()
    finally:
        _FOOL_LOCK.release()


async def _fool_entry(
    board: chess.Board,
    visits: int,
    multipv: int,
    champion: Any = None,
) -> dict[str, Any]:
    """Fool report for one board; failures become an unavailable entry, never a 500."""
    started = time.perf_counter()
    if not await _admit():
        return _unavailable_fool(QUEUE_FULL_ERROR, _elapsed_ms(started))
    try:
        payload = await _run_admitted_analysis(
            _fool_analyze_sync,
            ANALYSIS_HARD_TIMEOUT_S,
            board,
            visits,
            multipv,
            champion,
        )
    except TimeoutError:
        log.error("fool analysis timed out after %.1fs", ANALYSIS_HARD_TIMEOUT_S)
        return _unavailable_fool("fool analysis timed out", _elapsed_ms(started))
    except _NoChampionError as exc:
        return _unavailable_fool(str(exc), _elapsed_ms(started))
    except _SearchCapacityError as exc:
        return _unavailable_fool(str(exc), _elapsed_ms(started))
    except Exception as exc:
        log.exception("fool analysis failed")
        detail = str(exc) or exc.__class__.__name__
        return _unavailable_fool(f"fool analysis failed: {detail}", _elapsed_ms(started))
    payload["elapsed_ms"] = _elapsed_ms(started)
    return payload


# ---------------------------------------------------------------------------
# Stockfish engine
# ---------------------------------------------------------------------------


def _analysis_engine_locked() -> chess.engine.SimpleEngine:
    """Return the warm analysis engine, spawning it on first use (lock held)."""
    global _sf_engine, _sf_spawning
    if _closing.is_set():
        raise _StockfishUnavailableError("analysis engine is shutting down")
    with _SF_STATE_LOCK:
        if _sf_engine is not None:
            return _sf_engine
    path = stockfish.resolve_binary()
    if path is None:
        raise _StockfishUnavailableError(NO_BINARY_ERROR)
    proc = chess.engine.SimpleEngine.popen_uci(path, timeout=stockfish.PROCESS_TIMEOUT_S)
    with _SF_STATE_LOCK:
        if _closing.is_set():
            registered = False
        else:
            _sf_spawning = proc
            registered = True
    if not registered:
        _close_hard(proc)
        raise _StockfishUnavailableError("analysis engine is shutting down")
    try:
        proc.configure(ANALYSIS_ENGINE_OPTIONS)
        with _SF_STATE_LOCK:
            if _closing.is_set():
                close_here = _sf_spawning is proc
                if close_here:
                    _sf_spawning = None
                published = False
            elif _sf_spawning is proc:
                _sf_engine = proc
                _sf_spawning = None
                published = True
                close_here = False
            else:
                # shutdown/force-drop already took ownership of the spawn.
                published = False
                close_here = False
        if not published:
            if close_here:
                _close_hard(proc)
            raise _StockfishUnavailableError("analysis engine is shutting down")
        log.info("analysis stockfish started")
        return proc
    except _StockfishUnavailableError:
        raise
    except BaseException:
        with _SF_STATE_LOCK:
            close_here = _sf_spawning is proc
            if close_here:
                _sf_spawning = None
        if close_here:
            _close_hard(proc)
        raise


def _drop_engine_locked() -> None:
    """Close + hard-kill the warm engine after a crash (lock held)."""
    global _sf_engine
    with _SF_STATE_LOCK:
        proc, _sf_engine = _sf_engine, None
    if proc is None:
        return
    log.warning("dropping crashed analysis stockfish")
    _close_hard(proc)


def _close_hard(proc: chess.engine.SimpleEngine) -> None:
    """Best-effort OS-level kill + close of a misbehaving engine process."""
    # Kill FIRST: a wedged close() must never prevent the process from dying.
    try:
        stockfish._kill_hard(proc)  # shared package helper (same kill policy as game engines)
    except Exception:
        log.debug("analysis stockfish kill failed", exc_info=True)
    try:
        proc.close()
    except Exception:
        log.debug("analysis stockfish close failed", exc_info=True)


def _collect_lines(
    engine: chess.engine.SimpleEngine,
    board: chess.Board,
    depth: int,
    multipv: int,
) -> dict[int, dict[str, Any]]:
    """Run MultiPV analysis and keep the deepest info line per multipv index.

    The pinned contract says "first info line per multipv index"; with a
    streaming ``analysis()`` iterator that literal reading would keep the
    depth-1 lines. The stream re-emits every index at each depth, so the
    *first line at the final depth* is the last line received — which this
    keeps. (Flagged as an interpretation in the task report.)
    """
    lines: dict[int, dict[str, Any]] = {}
    completion_lock = threading.Lock()
    completed = False
    timed_out = threading.Event()

    def _abort() -> None:
        with completion_lock:
            if completed:
                return
            timed_out.set()
        _close_hard(engine)

    watchdog = threading.Timer(ANALYSIS_HARD_TIMEOUT_S, _abort)
    watchdog.daemon = True
    watchdog.start()
    try:
        try:
            limit = chess.engine.Limit(depth=depth, time=ANALYSIS_TIME_LIMIT_S)
            with engine.analysis(board, limit, multipv=multipv) as analysis:
                for info in analysis:
                    score = info.get("score")
                    pv = info.get("pv")
                    if score is None or not pv:
                        continue
                    index = int(info.get("multipv", 1))
                    if 1 <= index <= multipv:
                        lines[index] = info  # later (deeper) lines supersede earlier ones
        except TimeoutError:
            raise
        except Exception:
            # _abort kills the engine, so python-chess raises
            # EngineTerminatedError out of the iterator before the post-loop
            # check; report the watchdog timeout rather than a generic crash.
            if timed_out.is_set():
                raise TimeoutError("stockfish analysis timed out") from None
            raise
        with completion_lock:
            if timed_out.is_set():
                raise TimeoutError("stockfish analysis timed out")
            completed = True
    finally:
        watchdog.cancel()
        watchdog.join(timeout=1.0)
    return lines


def _pv_sans(board: chess.Board, moves: list[chess.Move]) -> list[str]:
    """Convert a PV move list to SAN, truncated and defensively capped."""
    probe = board.copy(stack=False)
    sans: list[str] = []
    for move in moves[:MAX_PV_PLIES]:
        if move not in probe.legal_moves:
            break
        sans.append(probe.san(move))
        probe.push(move)
    return sans


def _build_stockfish_payload(
    lines: dict[int, dict[str, Any]],
    board: chess.Board,
    depth: int,
    multipv: int,
) -> dict[str, Any]:
    """Shape collected MultiPV lines into the pinned Stockfish report."""
    top: list[dict[str, Any]] = []
    for index in sorted(lines)[:multipv]:
        info = lines[index]
        pov = info["score"].pov(chess.WHITE)
        sans = _pv_sans(board, info["pv"])
        top.append(
            {
                "uci": info["pv"][0].uci(),
                "san": sans[0] if sans else None,
                "score_cp": pov.score(),
                "mate": pov.mate(),
                "pv": sans,
            }
        )
    if not top:
        # Defensive: a live position always yields at least one line, but never
        # let an odd engine reply fail the request.
        return {
            "available": True,
            "label": STOCKFISH_LABEL,
            "depth": depth,
            "score_cp": None,
            "mate": None,
            "expected_white": 0.5,
            "best_move": None,
            "best_san": None,
            "pv": [],
            "top": [],
            "elapsed_ms": None,
            "error": None,
        }
    best = top[0]
    return {
        "available": True,
        "label": STOCKFISH_LABEL,
        "depth": depth,
        "score_cp": best["score_cp"],
        "mate": best["mate"],
        "expected_white": round(_expected_from_score(best["score_cp"], best["mate"]), 4),
        "best_move": best["uci"],
        "best_san": best["san"],
        "pv": best["pv"],
        "top": top,
        "elapsed_ms": None,  # the async wrapper measures wall time
        "error": None,
    }


def _stockfish_analyze_sync(board: chess.Board, depth: int, multipv: int) -> dict[str, Any]:
    """Blocking Stockfish analysis on the warm engine (worker thread, lock held)."""
    if not _SF_LOCK.acquire(timeout=STOCKFISH_LOCK_TIMEOUT_S):
        raise _StockfishUnavailableError("stockfish analysis busy; retry shortly")
    try:
        if _closing.is_set():
            raise _StockfishUnavailableError("analysis engine is shutting down")
        try:
            engine = _analysis_engine_locked()
            lines = _collect_lines(engine, board, depth, multipv)
        except _StockfishUnavailableError:
            raise
        except Exception:
            # Dead/hung/timed-out process: drop it so the next request respawns.
            _drop_engine_locked()
            raise
    finally:
        _SF_LOCK.release()
    return _build_stockfish_payload(lines, board, depth, multipv)


async def _stockfish_entry(board: chess.Board, depth: int, multipv: int) -> dict[str, Any]:
    """Stockfish report for one board; failures become an unavailable entry."""
    started = time.perf_counter()
    if not await _admit():
        return _unavailable_stockfish(QUEUE_FULL_ERROR, depth, _elapsed_ms(started))
    try:
        payload = await _run_admitted_analysis(
            _stockfish_analyze_sync,
            STOCKFISH_REQUEST_TIMEOUT_S,
            board,
            depth,
            multipv,
        )
    except TimeoutError:
        log.error("stockfish analysis timed out after %.1fs", STOCKFISH_REQUEST_TIMEOUT_S)
        return _unavailable_stockfish("stockfish analysis timed out", depth, _elapsed_ms(started))
    except _StockfishUnavailableError as exc:
        return _unavailable_stockfish(str(exc), depth, _elapsed_ms(started))
    except Exception as exc:
        log.exception("stockfish analysis failed")
        detail = str(exc) or exc.__class__.__name__
        return _unavailable_stockfish(f"stockfish analysis failed: {detail}", depth, _elapsed_ms(started))
    payload["elapsed_ms"] = _elapsed_ms(started)
    return payload


# ---------------------------------------------------------------------------
# Lifecycle (registered in server.main's lifespan)
# ---------------------------------------------------------------------------


def _pop_engine(timeout: float = SHUTDOWN_LOCK_TIMEOUT_S) -> chess.engine.SimpleEngine | None:
    """Take the warm engine out of the registry (bounded wait for in-flight analysis)."""
    global _sf_engine
    if not _SF_LOCK.acquire(timeout=timeout):
        log.warning("analysis stockfish busy; leaving engine for process teardown")
        return None
    try:
        with _SF_STATE_LOCK:
            proc, _sf_engine = _sf_engine, None
        return proc
    finally:
        _SF_LOCK.release()


def _force_drop_engine() -> bool:
    """Best-effort force-drop when the warm engine lock cannot be acquired.

    Also takes an in-progress spawn (popen/configure) so shutdown cannot miss
    a process that has not been published to ``_sf_engine`` yet; the spawner
    re-checks ``_closing`` before publishing and closes its own process if it
    still owns it (or shutdown closes the owned spawn here).
    """
    global _sf_engine, _sf_spawning
    procs: list[chess.engine.SimpleEngine] = []
    if _SF_LOCK.acquire(blocking=False):
        try:
            with _SF_STATE_LOCK:
                for proc in (_sf_engine, _sf_spawning):
                    if proc is not None:
                        procs.append(proc)
                _sf_engine = None
                _sf_spawning = None
        finally:
            _SF_LOCK.release()
    else:
        # A worker is wedged holding the command lock; kill the process(es) so
        # it unblocks, then clear the registry/spawn slots.
        with _SF_STATE_LOCK:
            for proc in (_sf_engine, _sf_spawning):
                if proc is not None:
                    procs.append(proc)
            _sf_engine = None
            _sf_spawning = None
    if not procs:
        return False
    log.warning("force-dropping busy analysis stockfish")
    for proc in procs:
        _close_hard(proc)
    return True


def startup() -> None:
    """Reset lifespan-scoped state for a fresh application start."""
    global _analyze_semaphore
    _closing.clear()
    _analyze_semaphore = None
    # A prior lifespan whose shutdown timed out on a busy engine must not leak
    # that process into the new lifespan.
    _force_drop_engine()


async def shutdown() -> bool:
    """Quit the warm analysis engine; True when one was stopped. Idempotent."""
    global _ANALYZE_EXECUTOR
    _closing.set()
    inflight = [future for future in list(_inflight) if not future.done()]
    if inflight:
        try:
            await asyncio.wait_for(
                asyncio.gather(
                    *(asyncio.shield(future) for future in inflight),
                    return_exceptions=True,
                ),
                timeout=SHUTDOWN_DRAIN_TIMEOUT_S,
            )
        except TimeoutError:
            log.warning(
                "analysis workers still running after %.1fs shutdown drain",
                SHUTDOWN_DRAIN_TIMEOUT_S,
            )
    proc = await asyncio.to_thread(_pop_engine)
    executor, _ANALYZE_EXECUTOR = _ANALYZE_EXECUTOR, None
    if executor is not None:
        executor.shutdown(wait=False, cancel_futures=True)
    if proc is None:
        return bool(await asyncio.to_thread(_force_drop_engine))
    try:
        await asyncio.wait_for(asyncio.to_thread(proc.quit), stockfish.QUIT_TIMEOUT_S)
    except Exception:
        log.warning("analysis stockfish quit failed; killing", exc_info=True)
        try:
            await asyncio.wait_for(
                asyncio.to_thread(_close_hard, proc), stockfish.QUIT_TIMEOUT_S
            )
        except Exception:
            log.debug("analysis stockfish hard kill failed", exc_info=True)
    return True


def reset_for_tests() -> None:
    """Test isolation: drop the warm engine + cached payloads (not for production)."""
    global _sf_engine, _sf_spawning, _analyze_semaphore
    _closing.clear()
    with _SF_LOCK, _SF_STATE_LOCK:
        proc, _sf_engine = _sf_engine, None
        spawning, _sf_spawning = _sf_spawning, None
    for item in (proc, spawning):
        if item is not None:
            try:
                item.close()
                stockfish._kill_hard(item)
            except Exception:
                log.warning("analysis stockfish cleanup failed", exc_info=True)
    _CACHE.clear()
    _analyze_semaphore = None
    _inflight.clear()


# ---------------------------------------------------------------------------
# Route
# ---------------------------------------------------------------------------


@router.post("/analyze", response_model=AnalyzeOut)
async def analyze(body: AnalyzeIn) -> dict[str, Any]:
    """Evaluate one FEN with the Fool and/or Stockfish and return a normalized report.

    422 for an invalid FEN; per-engine failures are reported in-band as
    ``available: false`` so one unavailable engine never blanks the payload.
    Successful responses are cached (LRU 256, 10 min); error responses are not.
    """
    board = _parse_fen(body.fen)
    fen = board.fen()
    engines = tuple(sorted(body.engines))  # stable engine order (and cache identity)
    # Fool analysis depends on the loaded champion, so a promotion must not
    # serve the previous champion's cached best moves/Elo for the TTL window.
    # Probe with the cheap cached champion identity before taking an analysis
    # slot: cache hits must neither wait for admission nor load the model.
    champion_token = "fool=none"
    if "fool" in engines:
        cheap_token = model_server.cached_champion_token()
        if cheap_token is not None:
            champion_token = cheap_token
    cache_key: CacheKey = (
        fen,
        engines,
        body.visits,
        body.depth,
        body.multipv,
        champion_token,
    )
    cached = _CACHE.get(cache_key)
    if cached is not None:
        log.debug("analyze cache hit: %s", fen)
        return cached

    terminal = _terminal_kind(board)
    if terminal is not None:
        # Terminal values are search-free and independent of the champion.
        reports = _terminal_entries(board, list(engines), body.depth)
        payload: dict[str, Any] = {
            "fen": fen,
            "turn": "white" if board.turn == chess.WHITE else "black",
            "terminal": terminal,
            "engines": reports,
        }
        _CACHE.put(cache_key, payload)
        return payload

    champion = None
    fool_pre_error: str | None = None
    if "fool" in engines:
        # Resolve/load on the admitted analysis path (dedicated executor), so a
        # flood of unauthenticated /api/analyze calls cannot saturate the
        # default executor that gameplay persistence depends on.
        if not await _admit():
            fool_pre_error = QUEUE_FULL_ERROR
        else:
            try:
                champion = await _run_admitted_analysis(
                    model_server.current,
                    ANALYSIS_HARD_TIMEOUT_S,
                )
            except TimeoutError:
                log.error(
                    "champion resolution timed out after %.1fs",
                    ANALYSIS_HARD_TIMEOUT_S,
                )
                fool_pre_error = "fool analysis timed out"
            except Exception as exc:
                log.exception("champion resolution failed")
                detail = str(exc) or exc.__class__.__name__
                fool_pre_error = f"fool analysis failed: {detail}"
            if champion is not None:
                champion_token = (
                    f"fool={getattr(champion, 'model_id', '') or f'{champion.tag}:{champion.mtime}'}"
                )
                # The cheap pre-admission token may have been absent/stale; a
                # previously cached entry for the resolved champion still hits.
                cache_key = (
                    fen,
                    engines,
                    body.visits,
                    body.depth,
                    body.multipv,
                    champion_token,
                )
                cached = _CACHE.get(cache_key)
                if cached is not None:
                    log.debug("analyze cache hit after champion resolution: %s", fen)
                    return cached

    tasks: dict[str, Any] = {}
    if "fool" in engines and fool_pre_error is None:
        tasks["fool"] = _fool_entry(board, body.visits, body.multipv, champion)
    if "stockfish" in engines:
        tasks["stockfish"] = _stockfish_entry(board, body.depth, body.multipv)
    results = await asyncio.gather(*tasks.values()) if tasks else []
    by_name = dict(zip(tasks.keys(), results))
    if "fool" in engines and fool_pre_error is not None:
        by_name["fool"] = _unavailable_fool(fool_pre_error, 0)
    reports = {name: by_name[name] for name in engines}

    payload = {
        "fen": fen,
        "turn": "white" if board.turn == chess.WHITE else "black",
        "terminal": terminal,
        "engines": reports,
    }
    if all(bool(entry.get("available")) for entry in reports.values()):
        _CACHE.put(cache_key, payload)
    log.debug(
        "analyze %s engines=%s terminal=%s elapsed_ms=%s",
        fen,
        ",".join(engines),
        terminal,
        {name: entry.get("elapsed_ms") for name, entry in reports.items()},
    )
    return payload
