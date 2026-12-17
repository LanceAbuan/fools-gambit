"""Stockfish UCI opponent: one subprocess per active game.

Binary resolution (docs/UPGRADE_PLAN.md §2): ``FSG_STOCKFISH`` env → repo-local
``tools/stockfish.exe`` (gitignored) → ``PATH``. When nothing resolves, creating
a stockfish game fails with 503 (see :func:`server.engine.create_game`).

Strength presets map the API's ``strength`` string onto Stockfish's Skill Level
(0-20) plus a search-depth cap. Stockfish's low skill levels inject deliberate
move noise, so no extra randomness is layered on top:

===============  ==============  ========  ==================================
API string       Skill Level     depth     character
===============  ==============  ========  ==================================
``wandering``    2               1         barely coherent, near-instant
``curious``      6               4         default; novice club player
``enlightened``  12              12        solid tactician, still beatable
===============  ==============  ========  ==================================

Every process is pinned to one thread and a 16 MB hash so concurrent games
cannot saturate the box. All blocking UCI round-trips (spawn, play, quit) are
invoked from :mod:`server.engine` inside ``asyncio.to_thread`` — never on the
event loop. The ``_processes`` registry is keyed by session id; CPython's GIL
makes its single dict operations atomic, and per-game asyncio locks in
server.engine serialize access to any one process.
"""
from __future__ import annotations

import asyncio
import logging
import os
import shutil
import threading
from pathlib import Path
from typing import TYPE_CHECKING

import chess
import chess.engine
import psutil

if TYPE_CHECKING:
    from .engine import Session

log = logging.getLogger(__name__)

ENV_VAR = "FSG_STOCKFISH"
TOOLS_DIR = Path(__file__).resolve().parent.parent / "tools"
PROCESS_TIMEOUT_S = 10.0  # SimpleEngine per-command timeout (spawn, move, quit)
MOVE_TIMEOUT_S = 30.0  # wall-clock cap for one depth-limited move search
QUIT_TIMEOUT_S = 5.0  # graceful-quit budget before a hard kill
CONFIG_OPTIONS: dict[str, int] = {"Threads": 1, "Hash": 16}  # keep games light
DEFAULT_STRENGTH = "curious"
# Hard ceiling on live UCI subprocesses (each is one game). The engine-level
# active-game cap is the first line; this is the final process-level guard.
MAX_PROCESSES = 8

STRENGTH_PRESETS: dict[str, dict[str, int]] = {
    "wandering": {"skill": 2, "depth": 1},
    "curious": {"skill": 6, "depth": 4},
    "enlightened": {"skill": 12, "depth": 12},
}

_CANDIDATE_NAMES = ("stockfish.exe", "stockfish") if os.name == "nt" else ("stockfish", "stockfish.exe")

_processes: dict[str, chess.engine.SimpleEngine] = {}
_process_lock = threading.Lock()
_process_cond = threading.Condition(_process_lock)
# Sessions currently spawning/configureing outside the registry lock. Counted
# against MAX_PROCESSES so concurrent spawns cannot oversubscribe the box.
_spawning: set[str] = set()
_spawn_cancelled: set[str] = set()


def resolve_binary() -> str | None:
    """Locate a Stockfish binary: FSG_STOCKFISH → tools/ → PATH → None.

    A set-but-invalid ``FSG_STOCKFISH`` falls through to the next source so a
    stale env var can never shadow a working local binary.
    """
    env = os.environ.get(ENV_VAR, "").strip()
    if env and Path(env).is_file():
        return env
    for name in _CANDIDATE_NAMES:
        local = TOOLS_DIR / name
        if local.is_file():
            return str(local)
    return shutil.which("stockfish")


def preset(strength: str) -> dict[str, int]:
    """Resolve a strength string to its ``{"skill", "depth"}`` preset (unknown → curious)."""
    if strength not in STRENGTH_PRESETS:
        log.debug("unknown strength %r; using %r", strength, DEFAULT_STRENGTH)
        return STRENGTH_PRESETS[DEFAULT_STRENGTH]
    return STRENGTH_PRESETS[strength]


def live_count() -> int:
    """Number of currently registered (live) stockfish processes."""
    return len(_processes)


def pid_for(session_id: str) -> int | None:
    """OS pid of the session's engine process, or None when none is registered."""
    proc = _processes.get(session_id)
    if proc is None:
        return None
    try:
        pid: int | None = proc.transport.get_pid()
    except AttributeError:  # transport already closed
        return None
    return pid


def ensure(session: Session) -> chess.engine.SimpleEngine:
    """Return the session's engine, spawning + configuring it on first use.

    Blocking (process spawn + UCI handshake) — call from a worker thread.
    Raises :class:`chess.engine.EngineError` when no binary resolves.

    The registry lock is NOT held across the process spawn/configure; a slot
    is reserved while spawning so capacity stays bounded and other sessions
    (and shutdown/drop) do not block for seconds behind a slow UCI start.
    """
    path = resolve_binary()
    with _process_cond:
        while True:
            existing = _processes.get(session.id)
            if existing is not None:
                return existing
            if session.id not in _spawning:
                if len(_processes) + len(_spawning) >= MAX_PROCESSES:
                    raise chess.engine.EngineError("stockfish process capacity reached")
                if path is None:
                    raise chess.engine.EngineError("stockfish binary not found")
                _spawning.add(session.id)
                _spawn_cancelled.discard(session.id)
                break
            # Same-session concurrent ensure: wait for the winner, then reuse.
            _process_cond.wait(timeout=PROCESS_TIMEOUT_S)

    proc: chess.engine.SimpleEngine | None = None
    try:
        proc = chess.engine.SimpleEngine.popen_uci(path, timeout=PROCESS_TIMEOUT_S)
        options = {**CONFIG_OPTIONS, "Skill Level": preset(session.strength)["skill"]}
        proc.configure(options)
    except Exception:
        if proc is not None:
            # A half-configured engine never reaches the registry; kill it now
            # or its OS process leaks for the lifetime of the server.
            log.warning(
                "stockfish configure failed for game %s; killing", session.id, exc_info=True
            )
            _kill_hard(proc)
            try:
                proc.close()
            except Exception:
                log.debug("stockfish close after configure failure failed", exc_info=True)
        with _process_cond:
            _spawning.discard(session.id)
            _spawn_cancelled.discard(session.id)
            _process_cond.notify_all()
        raise

    with _process_cond:
        _spawning.discard(session.id)
        cancelled = session.id in _spawn_cancelled
        _spawn_cancelled.discard(session.id)
        existing = _processes.get(session.id)
        if not cancelled and existing is None:
            _processes[session.id] = proc
            session.sf = proc
        _process_cond.notify_all()
    if cancelled:
        _kill_hard(proc)
        try:
            proc.close()
        except Exception:
            log.debug("stockfish close of cancelled spawn failed", exc_info=True)
        raise chess.engine.EngineError("stockfish session stopped during spawn")
    if existing is not None:
        # A racing registrar won (defensive: _spawning normally prevents it).
        _kill_hard(proc)
        try:
            proc.close()
        except Exception:
            log.debug("stockfish close of duplicate spawn failed", exc_info=True)
        return existing
    log.info(
        "stockfish spawned for game %s (pid %s, strength %r)",
        session.id,
        pid_for(session.id),
        session.strength,
    )
    return proc


def best_move(session: Session) -> chess.Move | None:
    """Blocking: the engine's move for the side to move (spawns on first use)."""
    board = session.board
    if board.is_game_over():
        return None
    proc = ensure(session)
    # python-chess only applies its command timeout when limit.time is set;
    # include a wall-clock cap so a stalled depth-only search cannot hang the
    # game lock forever (the caller drops and kills the engine on failure).
    limit = chess.engine.Limit(
        depth=preset(session.strength)["depth"], time=MOVE_TIMEOUT_S
    )
    result = proc.play(board, limit, info=chess.engine.INFO_NONE)
    return result.move


def drop(session: Session) -> None:
    """Deregister + best-effort hard-stop the session's engine (crash path)."""
    with _process_cond:
        if session.id in _spawning:
            _spawn_cancelled.add(session.id)
        proc = _processes.pop(session.id, None)
    if proc is None:
        return
    try:
        proc.close()
    except Exception:
        log.debug("stockfish close failed for game %s", session.id, exc_info=True)
    _kill_hard(proc)
    session.sf = None


def _pop_process(session_id: str) -> chess.engine.SimpleEngine | None:
    with _process_cond:
        if session_id in _spawning:
            _spawn_cancelled.add(session_id)
        return _processes.pop(session_id, None)


def _hard_close(proc: chess.engine.SimpleEngine) -> None:
    """Kill then close one engine process without waiting for a graceful quit."""
    _kill_hard(proc)
    try:
        proc.close()
    except Exception:
        log.debug("stockfish transport close after failure failed", exc_info=True)


async def _hard_close_async(proc: chess.engine.SimpleEngine, session_id: str) -> None:
    """Hard-close on a worker thread, still best-effort if this task is cancelled."""
    try:
        await asyncio.wait_for(asyncio.to_thread(_hard_close, proc), QUIT_TIMEOUT_S)
    except asyncio.CancelledError:
        # Cancellation must not lose the popped process: run the kill/close
        # synchronously, then propagate the cancellation.
        try:
            _hard_close(proc)
        except Exception:
            log.warning("stockfish cleanup failed for game %s", session_id, exc_info=True)
        raise
    except Exception:
        log.warning("stockfish hard close timed out/failed for game %s", session_id, exc_info=True)
        try:
            _kill_hard(proc)
        except Exception:
            log.warning("stockfish fallback kill failed for game %s", session_id, exc_info=True)


async def stop(session: Session) -> bool:
    """Gracefully quit the session's engine, hard-killing on refusal. Idempotent.

    Returns True when a registered process was stopped. Once the process has
    been popped from the registry, every exit path (including cancellation)
    guarantees it is killed/closed and ``session.sf`` is cleared in ``finally``.
    """
    try:
        # Pop on a worker thread: registry access must not block the event loop.
        # Shield so a cancellation racing the pop does not lose the popped
        # process: the done callback kills/closes whatever the pop returns.
        pop_future = asyncio.to_thread(_pop_process, session.id)

        def _late_cleanup(done: asyncio.Future[chess.engine.SimpleEngine | None]) -> None:
            try:
                popped = done.result()
            except BaseException:  # noqa: BLE001 - late cleanup must not leak worker errors
                return
            if popped is not None:
                try:
                    _hard_close(popped)
                except Exception:
                    log.warning(
                        "stockfish late cleanup failed for game %s",
                        session.id,
                        exc_info=True,
                    )

        try:
            proc = await asyncio.shield(pop_future)
        except asyncio.CancelledError:
            if pop_future.done():
                _late_cleanup(pop_future)
            else:
                pop_future.add_done_callback(_late_cleanup)
            raise
        if proc is None:
            return False

        def _quit() -> None:
            proc.quit()  # sends "quit" and waits for the process to exit

        try:
            try:
                await asyncio.wait_for(asyncio.to_thread(_quit), QUIT_TIMEOUT_S)
            except TimeoutError:
                log.warning("stockfish quit timed out for game %s; killing", session.id)
                await _hard_close_async(proc, session.id)
            except Exception:
                log.exception("stockfish quit failed for game %s; killing", session.id)
                await _hard_close_async(proc, session.id)
        except asyncio.CancelledError:
            log.warning("stockfish stop cancelled for game %s; killing", session.id)
            await _hard_close_async(proc, session.id)
            raise
        return True
    finally:
        session.sf = None


def reset_for_tests() -> None:
    """Force-stop every registered engine (test isolation only, not for production)."""
    with _process_cond:
        procs = list(_processes.items())
        _processes.clear()
        _spawning.clear()
        _spawn_cancelled.clear()
        _process_cond.notify_all()
    for session_id, proc in procs:
        try:
            proc.close()
            _kill_hard(proc)
        except Exception:
            log.warning("stockfish cleanup failed for game %s", session_id, exc_info=True)


def _kill_hard(proc: chess.engine.SimpleEngine) -> None:
    """Terminate the engine's OS process without waiting for a graceful exit."""
    try:
        pid = proc.transport.get_pid()
    except AttributeError:  # transport already closed
        return
    if not pid:
        return
    try:
        psutil.Process(pid).kill()
    except psutil.Error as exc:
        log.debug("failed to kill stockfish pid %s: %s", pid, exc)
