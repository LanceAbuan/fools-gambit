"""Live game sessions: python-chess rules + pluggable opponents.

Opponents: the demo Fool (material-greedy, random tiebreaks) and a UCI
Stockfish subprocess (see :mod:`server.stockfish`, one process per active
game, stopped on finish/resign/shutdown). All HTTP-mapped failures raise
GameError subclasses whose ``status`` maps to an HTTP code.

Every mutating handler (move/undo/resign/opening reply) runs under the
session's asyncio lock; the blocking opponent search runs inside
``asyncio.to_thread`` so a thinking UCI engine never blocks the event loop.
"""
from __future__ import annotations

import asyncio
import hashlib
import hmac
import logging
import os
import random
import secrets
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import chess
import chess.engine

from . import config, db, model_server, stockfish
from .persistence import PersistenceSnapshot

log = logging.getLogger(__name__)

MAX_UNDO_PLIES = 2  # a human undo pops the opponent's reply too
DEFAULT_STRENGTH = "curious"  # fallback for legacy rows predating games.strength
# Admission bounds: the server is single-box and every live game may own a
# Stockfish process and/or NN search. These caps keep anonymous traffic from
# exhausting RAM/CPU/GPU. Tune via config when deployment sizing is known.
MAX_ACTIVE_SESSIONS = 64
MAX_STOCKFISH_SESSIONS = 8
MAX_NN_SESSIONS = model_server.NN_SEARCH_SLOTS
MAX_ACTIVE_SESSIONS_PER_IP = config.MAX_ACTIVE_GAMES_PER_IP
# Bounded dedicated pool for game opponent searches (NN MCTS, Stockfish
# move, Fool demo) so gameplay never contends with the default executor used
# by persistence/auth/reaper/stockfish stop calls.
OPPONENT_EXECUTOR_WORKERS = 8
# Bound on draining the dedicated opponent pool at shutdown: long NN searches
# observe ``_opponents_closing`` through the wrapped evaluator and abort, so
# this is only a hard ceiling against wedged workers.
OPPONENT_SHUTDOWN_TIMEOUT_S = 3.0
_opponent_executor_instance: ThreadPoolExecutor | None = None
_opponent_executor_lock = threading.Lock()
# Closing flag captured by each opponent search. Replaced (not cleared) at app
# startup/reset so a late worker from a previous lifespan still observes its
# own set event instead of being un-cancelled by the next app instance.
_opponents_closing = threading.Event()
_RESTORE_ORIENTATIONS = frozenset({"white", "black"})
_RESTORE_OPPONENTS = frozenset({"fool", "stockfish", "nn"})
_RESTORE_WINNERS = frozenset({"white", "black", "draw"})


def new_play_token() -> str:
    """High-entropy capability token for one game's mutations."""
    return secrets.token_urlsafe(24)


def hash_play_token(token: str) -> str:
    """Stable SHA-256 digest stored server-side (the raw token is never stored)."""
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


_CLIENT_KEY_SECRETS: dict[str, bytes] = {}
_CLIENT_KEY_LOCK = threading.Lock()


def _client_key_secret() -> bytes:
    """Server-side pepper for client admission buckets.

    Prefers FSG_CLIENT_KEY_SECRET; otherwise persists a random secret next to
    the SQLite DB so rehydrated games keep matching their client after restart.
    """
    configured = os.environ.get("FSG_CLIENT_KEY_SECRET", "").strip()
    if configured:
        return configured.encode("utf-8")
    secret_path = Path(str(config.DB_PATH) + ".client_key_secret")
    cache_key = str(secret_path)
    with _CLIENT_KEY_LOCK:
        cached = _CLIENT_KEY_SECRETS.get(cache_key)
        if cached is not None:
            return cached
        try:
            secret_path.parent.mkdir(parents=True, exist_ok=True)
            if secret_path.is_file():
                text = secret_path.read_text(encoding="utf-8").strip()
                if text:
                    secret = text.encode("utf-8")
                    _CLIENT_KEY_SECRETS[cache_key] = secret
                    return secret
            generated = secrets.token_hex(32)
            try:
                fd = os.open(secret_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            except FileExistsError:
                text = secret_path.read_text(encoding="utf-8").strip()
                if text:
                    secret = text.encode("utf-8")
                else:
                    secret_path.write_text(generated, encoding="utf-8")
                    secret = generated.encode("utf-8")
            else:
                with os.fdopen(fd, "w", encoding="utf-8") as handle:
                    handle.write(generated)
                secret = generated.encode("utf-8")
        except OSError:
            log.warning(
                "client key secret file unavailable at %s; using process-local secret",
                secret_path,
                exc_info=True,
            )
            secret = secrets.token_hex(32).encode("utf-8")
        _CLIENT_KEY_SECRETS[cache_key] = secret
        return secret


def client_key_for(client_ip: str | None) -> str | None:
    """Keyed client admission bucket persisted with the game row."""
    if not client_ip:
        return None
    digest = hmac.new(
        _client_key_secret(), client_ip.encode("utf-8"), hashlib.sha256
    )
    return digest.hexdigest()


def legacy_client_key_for(client_ip: str | None) -> str | None:
    """Pre-HMAC bare client hash still stored on restored round-4 rows."""
    if not client_ip:
        return None
    return hashlib.sha256(client_ip.encode("utf-8")).hexdigest()


def verify_play_token(session: Session, token: str | None) -> bool:
    """Constant-time capability check.

    A missing hash is NOT an open capability: legacy rows are backfilled with
    an unguessable hash at migration and must be recovered through the
    admin-authenticated token-rotation endpoint. This closes the old
    ``play_token_hash IS NULL`` mutation bypass.
    """
    if not session.play_token_hash or not token:
        return False
    return secrets.compare_digest(hash_play_token(token), session.play_token_hash)


class GameError(Exception):
    """Base class: `status` maps to an HTTP error code."""

    status = 400


class NotFound(GameError):
    status = 404


class IllegalMove(GameError):
    status = 422


class Conflict(GameError):
    """Wrong turn or finished game."""

    status = 409


class EngineUnavailable(GameError):
    """Opponent engine binary missing (e.g. no stockfish installed)."""

    status = 503


class Forbidden(GameError):
    """Invalid/missing per-game play capability."""

    status = 403


def authorize_play_game_sync(gid: str, token: str | None) -> None:
    """Cheap capability check before full session restore/cache insertion."""
    cached = _sessions.get(gid)
    if cached is not None:
        if not verify_play_token(cached, token):
            raise Forbidden("invalid play token")
        return
    row = db.capability_for_game(gid)
    if row is None or row[0] != "play":
        raise NotFound(f"game {gid} not found")
    token_hash = row[1]
    if (
        not token_hash
        or not token
        or not secrets.compare_digest(hash_play_token(token), token_hash)
    ):
        raise Forbidden("invalid play token")


@dataclass
class Session:
    id: str
    kind: str  # 'play' | 'selfplay'
    orientation: str  # the human's color: 'white' | 'black'
    opponent: str  # 'fool' | 'stockfish'
    strength: str = "curious"  # wandering | curious | enlightened (stockfish only)
    sans: list[str] = field(default_factory=list)
    ucis: list[str] = field(default_factory=list)
    fens: list[str] = field(default_factory=list)
    board: chess.Board = field(default_factory=chess.Board)
    status: str = "active"
    winner: str | None = None
    reason: str | None = None
    created_at: float = field(default_factory=time.time)
    last_activity: float = field(default_factory=time.time)  # TTL-reaper clock (FS-9)
    sf: chess.engine.SimpleEngine | None = field(default=None, repr=False, compare=False)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock, repr=False, compare=False)
    # Serializes the whole API mutation: engine change -> durable write ->
    # broadcast. Without this, a failed persist could discard a session while a
    # concurrent mutation was using it, and a slow older broadcast could
    # overwrite a newer snapshot on the client.
    mutation_lock: asyncio.Lock = field(
        default_factory=asyncio.Lock, repr=False, compare=False
    )
    # Hashed client identity for per-IP admission (persisted with the row so
    # rehydrated active sessions still count against the client's cap).
    client_key: str | None = field(default=None, repr=False, compare=False)
    # Monotonic per-session write version. Captured into PersistenceSnapshot
    # under ``lock`` so the DB can reject an older racing writer.
    persist_version: int = 0
    # Capability token: the raw value exists only in memory for newly created
    # games; SQLite stores only its SHA-256 hash. Restored sessions have the
    # hash but not the raw token.
    play_token: str | None = field(default=None, repr=False, compare=False)
    play_token_hash: str | None = None
    # Pinned serving identity for NN games. None for non-NN games and for
    # legacy rows written before model pinning existed.
    model_id: str | None = None

    @property
    def human_color(self) -> chess.Color:
        return chess.WHITE if self.orientation == "white" else chess.BLACK

    @property
    def persistence_version(self) -> int:
        """Alias for :attr:`persist_version`."""
        return self.persist_version

    def snapshot(self) -> dict[str, object]:
        last = self.board.move_stack[-1] if self.board.move_stack else None
        return {
            "game_id": self.id,
            "fen": self.board.fen(),
            "moves": list(self.sans),
            "status": self.status,
            "winner": self.winner,
            # F-11 follow-up (additive): why the game ended — "resign",
            # "abandoned" (idle auto-resign), or a chess termination name
            # (e.g. "checkmate"). None while active. Lets the client render
            # "Claimed by time" on reload instead of probing undo's 409.
            "reason": self.reason,
            "in_check": self.board.is_check(),
            "last_move": last.uci() if last is not None else None,
        }

    def persistence_snapshot(self) -> PersistenceSnapshot:
        """Capture an immutable write-through snapshot. Caller holds ``lock``.

        The version is bumped here (under the same lock as the mutation that
        preceded it), so snapshots are totally ordered per session. PGN is
        rendered now, outside the DB transaction, from the same move list that
        is stored in the snapshot.
        """
        self.persist_version += 1
        last = self.board.move_stack[-1] if self.board.move_stack else None
        sans = tuple(self.sans)
        ucis = tuple(self.ucis)
        fens = tuple(self.fens)
        return PersistenceSnapshot(
            game_id=self.id,
            kind=self.kind,
            orientation=self.orientation,
            opponent=self.opponent,
            strength=self.strength,
            status=self.status,
            winner=self.winner,
            reason=self.reason,
            created_at=self.created_at,
            updated_at=time.time(),
            fen=self.board.fen(),
            in_check=self.board.is_check(),
            last_move=last.uci() if last is not None else None,
            sans=sans,
            ucis=ucis,
            fens=fens,
            moves=tuple(zip(sans, ucis, fens, strict=True)),
            pgn=self.pgn if self.status == "finished" else None,
            version=self.persist_version,
            play_token_hash=self.play_token_hash,
            model_id=self.model_id,
            client_key=self.client_key,
        )

    def persist_snapshot(self) -> PersistenceSnapshot:
        """Alias for :meth:`persistence_snapshot`."""
        return self.persistence_snapshot()

    def record(self) -> list[tuple[str, str, str]]:
        """(san, uci, fen_after) triples for persistence."""
        return list(zip(self.sans, self.ucis, self.fens))

    @property
    def pgn(self) -> str:
        result = {None: "*", "white": "1-0", "black": "0-1", "draw": "1/2-1/2"}[self.winner]
        return build_pgn(
            self.sans,
            self.orientation,
            result,
            _OPPONENT_LABELS.get(self.opponent, "The Fool"),
        )


_sessions: dict[str, Session] = {}
# Bounded: archived games are rehydrated on demand; without a cap the dict and
# the lobby payload built from it grow for the process lifetime.
MAX_CACHED_SESSIONS = 200
_lock = threading.Lock()


def _evict_finished_sessions_locked(*, keep_id: str | None = None) -> None:
    """Drop oldest finished sessions until within MAX_CACHED_SESSIONS.

    Caller holds ``_lock``. Active sessions are never evicted (correctness
    beats the cache bound; active-only overflow is bounded by the active cap
    and logged).
    """
    overflow = len(_sessions) - MAX_CACHED_SESSIONS
    if overflow <= 0:
        return
    finished = sorted(
        (
            (sess.last_activity, key)
            for key, sess in _sessions.items()
            if key != keep_id
            and sess.status == "finished"
            # Never evict a session mid-mutation/await: a holder may be about
            # to commit its snapshot after the DB write completes.
            and not sess.mutation_lock.locked()
            and not sess.lock.locked()
        ),
        key=lambda item: (item[0], item[1]),
    )
    for _activity, key in finished[:overflow]:
        _sessions.pop(key, None)
    remaining = len(_sessions) - MAX_CACHED_SESSIONS
    if remaining > 0:
        log.warning(
            "session cache above cap (%d > %d): %d active session(s) retained",
            len(_sessions),
            MAX_CACHED_SESSIONS,
            remaining,
        )


def _insert_session_locked(session: Session, *, keep_existing: bool = False) -> Session:
    """Insert one session under ``_lock`` and enforce the cache bound."""
    existing = _sessions.get(session.id)
    if existing is not None and keep_existing:
        return existing
    _sessions[session.id] = session
    _evict_finished_sessions_locked(keep_id=session.id)
    return session

_PIECE_VALUES = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}


_OPPONENT_LABELS = {
    "fool": "The Fool",
    "stockfish": "Stockfish",
    "nn": "The Fool (NN)",
}


def build_pgn(
    sans: list[str],
    orientation: str,
    result: str = "*",
    opponent: str = "The Fool",
) -> str:
    import chess.pgn

    game = chess.pgn.Game()
    game.headers["Event"] = "The Fool's Gambit"
    game.headers["White"] = "You" if orientation == "white" else opponent
    game.headers["Black"] = opponent if orientation == "white" else "You"
    game.headers["Result"] = result
    node: chess.pgn.GameNode = game
    board = chess.Board()
    for san in sans:
        move = board.parse_san(san)
        node = node.add_variation(move)
        board.push(move)
    return str(game)


def startup() -> None:
    """Reset lifespan-scoped opponent search state for a fresh app start."""
    global _opponents_closing
    stale = _detach_opponent_executor()
    if stale is not None:
        stale.shutdown(wait=False, cancel_futures=True)
    _opponents_closing = threading.Event()


def reset_for_tests() -> None:
    """Drop cached sessions/secrets and reset the opponent search executor."""
    global _opponents_closing
    with _lock:
        _sessions.clear()
    with _CLIENT_KEY_LOCK:
        _CLIENT_KEY_SECRETS.clear()
    _opponents_closing.set()
    executor = _detach_opponent_executor()
    if executor is not None:
        executor.shutdown(wait=False, cancel_futures=True)
    _opponents_closing = threading.Event()


def all_sessions() -> list[Session]:
    with _lock:
        return list(_sessions.values())


def is_current_session(session: Session) -> bool:
    """True when ``session`` is still the registry's live object for its id.

    Mutation endpoints hold a session reference across awaits. If a failed
    durable write evicted that object, a waiter must not continue mutating the
    detached state; callers re-check after acquiring ``mutation_lock``.
    """
    with _lock:
        return _sessions.get(session.id) is session


def _finish_if_over(session: Session) -> None:
    if not session.board.is_game_over(claim_draw=True):
        return
    # Same claim_draw semantics as the guard above: a claimable threefold / fifty-
    # move draw is "over" for is_game_over(claim_draw=True) but outcome() without
    # the flag returns None for it, which used to trip the assert below.
    outcome = session.board.outcome(claim_draw=True)
    if outcome is None:  # defensive: is_game_over(claim_draw=True) implies one
        return
    session.status = "finished"
    if outcome.winner is chess.WHITE:
        session.winner, session.reason = "white", outcome.termination.name.lower()
    elif outcome.winner is chess.BLACK:
        session.winner, session.reason = "black", outcome.termination.name.lower()
    else:
        session.winner, session.reason = "draw", outcome.termination.name.lower()


def _fool_move(board: chess.Board) -> chess.Move | None:
    """Demo engine: 1-ply material-greedy with random tiebreaks."""
    legal = list(board.legal_moves)
    if not legal:
        return None
    sign = 1 if board.turn == chess.WHITE else -1

    def score(move: chess.Move) -> float:
        probe = board.copy(stack=False)
        probe.push(move)
        material = sum(
            len(probe.pieces(piece_type, color)) * value * (1 if color == chess.WHITE else -1)
            for piece_type, value in _PIECE_VALUES.items()
            for color in (chess.WHITE, chess.BLACK)
        )
        value = sign * material
        if probe.is_checkmate():
            value += 100.0
        elif probe.is_check():
            value += 0.3
        return value + random.random() * 0.01

    return max(legal, key=score)


def _push(session: Session, move: chess.Move) -> str:
    san = session.board.san(move)
    session.board.push(move)
    session.sans.append(san)
    session.ucis.append(move.uci())
    session.fens.append(session.board.fen())
    session.last_activity = time.time()
    return san


def _opponent_executor() -> ThreadPoolExecutor:
    """Lazily create the bounded dedicated executor for opponent searches."""
    global _opponent_executor_instance
    with _opponent_executor_lock:
        if _opponent_executor_instance is None:
            _opponent_executor_instance = ThreadPoolExecutor(
                max_workers=OPPONENT_EXECUTOR_WORKERS,
                thread_name_prefix="fsg-opponent",
            )
        return _opponent_executor_instance


def _detach_opponent_executor() -> ThreadPoolExecutor | None:
    """Remove the global executor reference under its lock (returns old pool)."""
    global _opponent_executor_instance
    with _opponent_executor_lock:
        executor, _opponent_executor_instance = _opponent_executor_instance, None
    return executor


def _opponent_move_sync(session: Session) -> chess.Move | None:
    """Blocking opponent move computation. Runs on a worker thread.

    A crashed/missing Stockfish degrades to the Fool for that move (logged) so
    a live game is never stranded; the dead process is deregistered and the
    next move respawns if the binary is available again. NN search-slot
    capacity is NOT a model failure and propagates as
    :class:`model_server.SearchCapacityError` so the caller can report a
    retryable 503 instead of silently substituting the Fool.
    """
    stop_event = _opponents_closing
    if stop_event.is_set() or session.status != "active":
        return None
    if session.board.is_game_over(claim_draw=True):
        return None
    if session.opponent == "fool":
        return _fool_move(session.board)
    if session.opponent == "nn":
        try:
            return model_server.best_move(session, stop_event=stop_event)
        except model_server.SearchCapacityError:
            raise
        except RuntimeError as exc:
            if "capacity" in str(exc).lower():
                raise model_server.SearchCapacityError(str(exc)) from exc
            if stop_event.is_set():
                return None
            log.exception("nn model failed for game %s; falling back to the Fool", session.id)
            return _fool_move(session.board)
        except Exception:
            if stop_event.is_set():
                return None
            log.exception("nn model failed for game %s; falling back to the Fool", session.id)
            return _fool_move(session.board)
    if session.opponent == "stockfish":
        try:
            return stockfish.best_move(session)
        except Exception:
            if stop_event.is_set():
                return None
            log.exception("stockfish failed for game %s; falling back to the Fool", session.id)
            stockfish.drop(session)
            return _fool_move(session.board)
    return None


OPPONENT_CANCEL_DRAIN_S = 2.0


async def _opponent_turn(session: Session) -> None:
    """Compute + apply the opponent's reply; stop the UCI process when the game ends.

    Caller must hold ``session.lock`` and the game must be active.
    """
    if session.status != "active" or _opponents_closing.is_set():
        return
    # The blocking search runs on an immutable snapshot so a cancelled request
    # cannot race a later mutation on the live session board. Keep the move
    # history (stack=True) so claimable repetition/fifty-move draws agree with
    # the live board's is_game_over(claim_draw=True) check.
    search_session = replace(session, board=session.board.copy(stack=True))
    loop = asyncio.get_running_loop()
    future = loop.run_in_executor(
        _opponent_executor(), _opponent_move_sync, search_session
    )

    def _consume(done: asyncio.Future[Any]) -> None:
        if not done.cancelled():
            done.exception()

    future.add_done_callback(_consume)
    try:
        reply = await asyncio.shield(future)
    except model_server.SearchCapacityError as exc:
        # Retryable capacity exhaustion: never substitute a Fool move into a
        # game labelled opponent "nn".
        raise EngineUnavailable("nn search capacity reached; retry shortly") from exc
    except asyncio.CancelledError:
        if session.opponent == "stockfish":
            with suppress(Exception):
                await asyncio.to_thread(stockfish.drop, session)
        if not future.done():
            try:
                await asyncio.wait_for(
                    asyncio.shield(future), timeout=OPPONENT_CANCEL_DRAIN_S
                )
            except Exception:  # noqa: BLE001 - cancellation drain is best-effort
                log.debug(
                    "opponent worker still running after cancel for %s", session.id
                )
        raise
    if reply is not None:
        _push(session, reply)
        _finish_if_over(session)
    if session.status != "active":
        await stockfish.stop(session)


def prepare_game(
    color: str,
    opponent: str,
    strength: str = "curious",
    *,
    client_ip: str | None = None,
) -> Session:
    """Resolve resources and build a session WITHOUT registering it.

    Runs filesystem/binary/model lookups (call from a worker thread in async
    handlers so the event loop is never blocked). A cancelled request that
    never reaches :func:`register_game` leaves no live session or process.
    Raises EngineUnavailable (503) for unavailable opponents.
    """
    if opponent == "stockfish" and stockfish.resolve_binary() is None:
        raise EngineUnavailable("stockfish binary not found")
    model_id: str | None = None
    if opponent == "nn":
        ref = model_server.resolve_model()
        if ref is None:
            raise EngineUnavailable("no trained model yet - run scripts/train.py")
        model_id = ref.model_id
    orientation = color if color != "random" else random.choice(["white", "black"])
    token = new_play_token()
    client_key = client_key_for(client_ip)
    return Session(
        id=uuid.uuid4().hex[:12],
        kind="play",
        orientation=orientation,
        opponent=opponent,
        strength=strength,
        client_key=client_key,
        play_token=token,
        play_token_hash=hash_play_token(token),
        model_id=model_id,
    )


def register_game(session: Session, *, client_ip: str | None = None) -> Session:
    """Capacity-check and publish a prepared session (caller on event loop)."""
    client_key = session.client_key
    legacy_client_key = legacy_client_key_for(client_ip)
    with _lock:
        active = [s for s in _sessions.values() if s.status == "active"]
        if len(active) >= MAX_ACTIVE_SESSIONS:
            raise EngineUnavailable("server is at active-game capacity")
        if client_key is not None:
            # Restored round-4 rows carry the bare sha256(client_ip); count
            # them alongside new HMAC rows so a deploy/restart cannot double a
            # client's per-IP active-game allowance.
            accepted_keys = {client_key}
            if legacy_client_key is not None:
                accepted_keys.add(legacy_client_key)
            same_client = sum(1 for s in active if s.client_key in accepted_keys)
            if same_client >= MAX_ACTIVE_SESSIONS_PER_IP:
                raise EngineUnavailable("too many active games for this client")
        if session.opponent == "stockfish":
            sf_active = sum(1 for s in active if s.opponent == "stockfish")
            if sf_active >= MAX_STOCKFISH_SESSIONS:
                raise EngineUnavailable("stockfish capacity reached; try The Fool")
        if session.opponent == "nn":
            nn_active = sum(1 for s in active if s.opponent == "nn")
            if nn_active >= MAX_NN_SESSIONS:
                raise EngineUnavailable("nn capacity reached; try again shortly")
        _insert_session_locked(session)
    return session


def create_game(
    color: str,
    opponent: str,
    strength: str = "curious",
    *,
    client_ip: str | None = None,
) -> Session:
    """Create a session; raises EngineUnavailable (503) for unavailable opponents.

    - ``stockfish``: 503 when no UCI binary resolves.
    - ``nn``: 503 when no trained champion exists in any ``runs/<regime>/``
      ("no trained model yet - run scripts/train.py").

    The opponent's opening reply (human plays Black) is applied by the caller
    via :func:`opening_reply`, keeping the blocking UCI round-trip off the
    event loop and out of this sync function.
    """
    session = prepare_game(
        color, opponent, strength, client_ip=client_ip
    )
    return register_game(session, client_ip=client_ip)


async def _opening_reply_locked(session: Session) -> str | None:
    """Apply the opener if needed. Caller must hold ``session.lock``."""
    if session.status != "active" or session.board.turn == session.human_color:
        return None  # human moves first — nothing to open with
    await _opponent_turn(session)
    return session.sans[-1] if session.sans else None


async def opening_reply(session: Session) -> str | None:
    """Apply the opponent's opening reply when the human plays Black. Returns its SAN."""
    async with session.lock:
        return await _opening_reply_locked(session)


async def opening_reply_snapshot(session: Session) -> PersistenceSnapshot:
    """Apply the opening reply (if any) and snapshot under one lock."""
    async with session.lock:
        await _opening_reply_locked(session)
        return session.persistence_snapshot()


async def discard_session(session: Session) -> None:
    """Remove a partially initialized session after a failed creation.

    Stops any UCI process that may have been started for the opening reply,
    then drops the session so it cannot consume admission slots or appear in
    the lobby.
    """
    await stockfish.stop(session)
    with _lock:
        # A failed writer may have been rehydrated/replaced already; never
        # remove a different live session that happens to share the id.
        if _sessions.get(session.id) is session:
            _sessions.pop(session.id, None)


async def capture_persistence_snapshot(session: Session) -> PersistenceSnapshot:
    """Capture the current durable state without mutating the game."""
    async with session.lock:
        return session.persistence_snapshot()


def _apply_human_move(session: Session, from_sq: str, to_sq: str, promotion: str | None) -> str:
    """Validate + apply the human's move. Caller must hold ``session.lock``."""
    if session.status != "active":
        raise Conflict("game is finished")
    if session.board.turn != session.human_color:
        raise Conflict("not your turn")
    uci = from_sq + to_sq + (promotion or "")
    try:
        move = chess.Move.from_uci(uci)
        if move not in session.board.legal_moves:
            raise ValueError(uci)
    except ValueError as exc:
        raise IllegalMove(f"illegal move {uci}") from exc
    san = _push(session, move)
    _finish_if_over(session)
    return san


async def _player_move_locked(
    session: Session, from_sq: str, to_sq: str, promotion: str | None
) -> str:
    """Apply one human turn. Caller must hold ``session.lock``."""
    san = _apply_human_move(session, from_sq, to_sq, promotion)
    if session.status != "active":
        # The human move ended the game (mate, stalemate, claimable
        # repetition/fifty-move draw). Never search or append an opponent
        # reply to a finished game; just release the UCI process if any.
        await stockfish.stop(session)
        return san
    try:
        await _opponent_turn(session)
    except EngineUnavailable:
        # The opponent could not search (capacity). Roll the human move back
        # so the game stays on the human's turn for a retry and is never
        # persisted with a substitute Fool reply.
        _pop_plies(session, 1)
        raise
    return san


async def player_move(session: Session, from_sq: str, to_sq: str, promotion: str | None) -> str:
    """Validate + apply the human move, then the opponent's reply. Returns the human's SAN."""
    async with session.lock:
        return await _player_move_locked(session, from_sq, to_sq, promotion)


async def player_move_snapshot(
    session: Session, from_sq: str, to_sq: str, promotion: str | None
) -> PersistenceSnapshot:
    """Apply one human turn and return its persistence snapshot atomically."""
    async with session.lock:
        await _player_move_locked(session, from_sq, to_sq, promotion)
        return session.persistence_snapshot()


def _pop_plies(session: Session, pops: int) -> None:
    """Pop ``pops`` plies off the board and every parallel move record.

    Caller must hold ``session.lock``. The board's internal stack and the
    sans/ucis/fens records are always mutated together so ``record()`` and a
    rehydrate replay stay consistent with the board.
    """
    for _ in range(max(pops, 0)):
        session.board.pop()
        session.sans.pop()
        session.ucis.pop()
        session.fens.pop()


def _pops_for_human_turn(session: Session) -> int:
    """Ply count to pop so the human is on turn afterwards, capped at MAX_UNDO_PLIES.

    The parity trim keeps the game from ever being stranded before the
    opponent's opening reply (e.g. undoing with only the engine's 1st move on
    the board pops nothing).
    """
    total = len(session.sans)
    pops = min(MAX_UNDO_PLIES, total)
    human_to_move_after = 0 if session.human_color is chess.WHITE else 1
    if (total - pops) % 2 != human_to_move_after:
        pops -= 1
    return max(pops, 0)


def _undo_finished(session: Session) -> None:
    """Take-back after game over: revert the finish and resume as an active game.

    Resignations have no finishing board position — the move list is untouched
    and only the result is cleared (un-resign). Board finishes (mate,
    stalemate, ...) revert the finishing plies with the same MAX_UNDO_PLIES
    parity rule as mid-game undo, so the human is on turn when play resumes.
    Abandoned games raise Conflict: the TTL reaper's retirement is final —
    undo must not resurrect a game the reaper closed precisely because it was
    left idle.

    Caller must hold ``session.lock``. The cleared result state is written
    back by the API layer's persist; the rehydrate layer trusts the stored
    result for finished games, so the persist is what makes an undone game
    stay undone across restarts.
    """
    if session.reason == "abandoned":
        raise Conflict("abandoned games cannot take back")
    if session.reason != "resign":
        _pop_plies(session, _pops_for_human_turn(session))
    session.status = "active"
    session.winner = None
    session.reason = None


async def _undo_locked(session: Session) -> None:
    """Undo one human turn. Caller must hold ``session.lock``."""
    if session.status != "active":
        _undo_finished(session)
    else:
        if not session.sans or session.board.turn != session.human_color:
            return  # nothing of the human's to undo yet
        _pop_plies(session, _pops_for_human_turn(session))
    session.last_activity = time.time()


async def undo(session: Session) -> None:
    """Pop the human's last move (+ the opponent's reply), landing on the human's turn.

    Active games no-op when there is nothing of the human's to undo yet.
    Finished games take back too (casual play, user story #10): a board finish
    reverts the finishing plies and clears the result, a resignation is
    un-resigned with the move list untouched, and only abandoned (reaped)
    games stay final.
    """
    async with session.lock:
        await _undo_locked(session)


async def undo_snapshot(session: Session) -> PersistenceSnapshot:
    """Undo one human turn and return the resulting persistence snapshot."""
    async with session.lock:
        await _undo_locked(session)
        return session.persistence_snapshot()


async def _resign_locked(session: Session) -> None:
    """Finish the game as a resignation. Caller must hold ``session.lock``."""
    if session.status != "active":
        raise Conflict("game is finished")
    session.status = "finished"
    session.winner = "black" if session.human_color is chess.WHITE else "white"
    session.reason = "resign"
    await stockfish.stop(session)


async def resign(session: Session) -> None:
    """The human resigns; the UCI opponent process (if any) is stopped."""
    async with session.lock:
        await _resign_locked(session)


async def resign_snapshot(session: Session) -> PersistenceSnapshot:
    """Resign and return the finished game's persistence snapshot."""
    async with session.lock:
        await _resign_locked(session)
        return session.persistence_snapshot()


async def shutdown_engines() -> int:
    """Stop every live stockfish process (app shutdown). Returns the count stopped.

    Each stop is isolated: one failing/cancelled session must not leave the
    remaining Stockfish processes running. A pending cancellation is re-raised
    only after every session has been attempted.
    """
    stopped = 0
    cancelled: asyncio.CancelledError | None = None
    for session in all_sessions():
        try:
            if await stockfish.stop(session):
                stopped += 1
        except asyncio.CancelledError as exc:
            cancelled = exc
            log.warning("shutdown: stockfish stop cancelled for game %s", session.id)
        except BaseException:
            log.exception("shutdown: stockfish stop failed for game %s", session.id)
    if cancelled is not None:
        raise cancelled
    return stopped


async def shutdown_opponent_executor(timeout: float | None = None) -> bool:
    """Abort + boundedly drain the dedicated opponent executor before model shutdown.

    Sets the closing event (long NN searches observe it through the wrapped
    evaluator and abort at their next evaluation), detaches the executor so a
    later app startup creates a fresh pool, then waits up to ``timeout``
    seconds for running worker threads to exit. Returns True when an executor
    existed.
    """
    global _opponents_closing
    if timeout is None:
        timeout = OPPONENT_SHUTDOWN_TIMEOUT_S
    _opponents_closing.set()
    executor = _detach_opponent_executor()
    if executor is None:
        return False
    executor.shutdown(wait=False, cancel_futures=True)
    try:
        await asyncio.wait_for(
            asyncio.to_thread(executor.shutdown, wait=True),
            timeout=timeout,
        )
    except TimeoutError:
        log.warning(
            "opponent searches still running after %.1fs shutdown drain", timeout
        )
    except Exception:
        log.warning("opponent executor shutdown drain failed", exc_info=True)
    return True


def get_session(gid: str) -> Session:
    """The live session for ``gid``, rehydrating from SQLite on a memory miss.

    Boot (:func:`rehydrate_active`) restores still-active games at startup; any
    other persisted play game — typically a finished archive row — is rebuilt
    here on first access so a server restart never 404s a persisted game. The
    miss path is one small indexed SQLite read, only paid once per game per
    process. Corrupt rows restore as absent (404), never a crash.
    """
    session = _sessions.get(gid)
    if session is not None:
        return session
    source = db.restore_one(gid)
    if source is None:
        raise NotFound(f"game {gid} not found")
    row, ucis = source
    if str(row.get("kind") or "") != "play":
        raise NotFound(f"game {gid} not found")
    restored = _session_from_row(row, ucis)
    if restored is None:
        raise NotFound(f"game {gid} not found")
    with _lock:  # a concurrent miss may have raced us; first insert wins
        existing = _sessions.get(gid)
        if existing is not None:
            return existing
        _insert_session_locked(restored)
    return restored


async def aget_session(gid: str) -> Session:
    """Async variant of :func:`get_session` for request handlers.

    A cache miss runs ``db.restore_one`` (including its idempotent legacy
    migration PRAGMA check and SQLite I/O) off the event loop. Cache hits stay
    synchronous and cheap.
    """
    session = _sessions.get(gid)
    if session is not None:
        return session
    return await asyncio.to_thread(get_session, gid)


def _parse_iso_ts(value: object) -> float:
    """Epoch seconds from an ISO-8601 ``db._iso`` timestamp; unparseable → now."""
    text = str(value or "")
    try:
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        parsed = datetime.fromisoformat(text)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=UTC)
        return parsed.timestamp()
    except ValueError:
        log.debug("rehydrate: unparseable timestamp %r; using now", value)
        return time.time()


def _session_from_row(row: dict[str, Any], ucis: list[str]) -> Session | None:
    """Rebuild a Session from its persisted games row + ordered UCIs.

    Corrupt rows (bad enum, malformed or position-illegal stored UCI) return
    ``None`` with a warning — rehydration never crashes boot and never turns a
    request into a 500. The stored result state is trusted for finished games
    (resign/abandon endings are not derivable from the board). The engine
    process (stockfish) is intentionally not resurrected: it respawns lazily on
    the next move via :func:`server.stockfish.ensure`.
    """
    gid = str(row.get("id") or "")
    try:
        orientation = str(row.get("orientation"))
        opponent = str(row.get("opponent"))
        status = str(row.get("status"))
        if orientation not in _RESTORE_ORIENTATIONS:
            raise ValueError(f"bad orientation {orientation!r}")
        if opponent not in _RESTORE_OPPONENTS:
            raise ValueError(f"bad opponent {opponent!r}")
        if status not in ("active", "finished"):
            raise ValueError(f"bad status {status!r}")
        winner = row.get("winner")
        reason = row.get("reason")
        if status == "finished" and winner not in _RESTORE_WINNERS:
            raise ValueError(f"bad winner {winner!r}")
        board = chess.Board()
        sans: list[str] = []
        played: list[str] = []
        fens: list[str] = []
        for raw in ucis:
            move = chess.Move.from_uci(str(raw).strip())  # ValueError on malformed UCI
            if move not in board.legal_moves:
                raise ValueError(f"stored move illegal in position: {raw!r}")
            sans.append(board.san(move))
            board.push(move)
            played.append(move.uci())
            fens.append(board.fen())
    except (TypeError, ValueError) as exc:
        log.warning("rehydrate: skipping corrupt game row %s (%s)", gid or "(no id)", exc)
        return None
    finished = status == "finished"
    return Session(
        id=gid,
        kind=str(row.get("kind") or "play"),
        orientation=orientation,
        opponent=opponent,
        strength=str(row.get("strength") or DEFAULT_STRENGTH),
        sans=sans,
        ucis=played,
        fens=fens,
        board=board,
        status=status,
        winner=winner if finished else None,
        reason=reason if finished else None,
        created_at=_parse_iso_ts(row.get("created_at")),
        last_activity=_parse_iso_ts(row.get("updated_at")),
        # Continue the per-session write sequence from the durable games row
        # (falling back to the process version cache for legacy rows/direct
        # callers), so restore continues monotonically across restarts.
        play_token_hash=(
            str(row["play_token_hash"]) if row.get("play_token_hash") else None
        ),
        model_id=(str(row["model_id"]) if row.get("model_id") else None),
        client_key=(str(row["client_key"]) if row.get("client_key") else None),
        persist_version=(
            int(row["persist_version"])
            if isinstance(row.get("persist_version"), int)
            else db.persisted_version(gid)
        ),
    )


def rehydrate_active() -> int:
    """Boot-time (lifespan): rebuild every still-active play session from SQLite.

    Games replay their stored UCIs in order; ``last_activity`` comes from the
    persisted ``updated_at`` so rehydrated sessions obey the TTL reaper's
    unchanged semantics (idle before the restart ⇒ reaped after it). Corrupt or
    duplicate rows are skipped with a warning. Returns the count restored. The
    restore layer self-migrates (``games.strength``) so this is order-safe.
    """
    restored = 0
    for gid, (row, ucis) in db.restore_active().items():
        if str(row.get("kind") or "") != "play":
            log.warning("rehydrate: skipping non-play game %s (kind=%r)", gid, row.get("kind"))
            continue
        session = _session_from_row(row, ucis)
        if session is None:
            continue
        with _lock:
            _insert_session_locked(session, keep_existing=True)
        restored += 1
    if restored:
        log.info("rehydrated %d active game session(s) from the database", restored)
    return restored
