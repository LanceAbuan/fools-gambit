"""Background telemetry feeds onto the WS ``train`` topic.

Two loops, both idle (no broadcast) when nobody is subscribed to ``train``:

- metrics (§14.0): pushes the ``GET /api/metrics`` snapshot every 10 seconds
  (no file reads while idle, as before).
- journal (FS-6/FS-6b): tails ``data/train_log.jsonl`` and pushes every new
  complete line, classified (see :mod:`server.journal`), every
  ``JOURNAL_INTERVAL_SECONDS`` — flushing multiple queued frames per wake is
  expected (~2-4 frames/sec peak at 16 games). The tail cursor advances only
  on flushes; a fresh subscriber is protected from stale replay by
  :func:`server.journal.seek_to_now` (called from the WS subscribe path).

Frame schemas on the ``train`` topic (§14.0 + FS-6b, additive — client
workers code against THIS docstring; every frame also carries the standard
``seq``/``topic``/``ts`` envelope):

- ``metrics``: payload mirrors ``GET /api/metrics`` (elo, loss, win_rate,
  games_played, elo_by_regime, plus the additive gate-visibility keys
  last_arena_ts / last_journal_ts / trainer_alive / gate_in_progress — see
  :mod:`server.api.train`). Unchanged shape otherwise.
- ``log``: ``{"level": <str>, "message": <str>}`` — journal lines that are
  not live/game_end events (iteration/arena/aggregates), plus any
  unparseable/unknown line. Unchanged on the live tail; backlog-replayed
  lines (subscribe time only, see :mod:`server.ws`) additionally carry
  ``replayed: true``.
- ``live``: ``{"game": <int>, "ply": <int>, "move": <uci str>, "fen": <str>,
  "run_id": <str>, "source": <str>, "ts": <num>}`` — one frame per
  flushed training-game position event. NOT replayed on subscribe.
- ``game_end``: ``{"game": <int>, "result": <str>, "plies": <int>,
  "run_id": <str>, "source": <str>, "ts": <num>}`` — terminal event for
  a game slot. NOT replayed on subscribe.

Subscribe-time delivery: metrics snapshot first, then the aggregate-log
backlog (last ≤50 journal lines, live/game_end excluded), then live frames
from subscription time onward.
"""
from __future__ import annotations

import asyncio
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from typing import Any

from . import config, journal
from .api.train import metrics_snapshot
from .ws import hub, train_feed_lock

log = logging.getLogger(__name__)

INTERVAL_SECONDS = 10.0
JOURNAL_INTERVAL_SECONDS = 2.0
# Coalesce metrics snapshots (the slow trainer process scan is cached 30s, but
# subscriber churn used to fan out repeated full snapshots on the shared
# default executor used by gameplay persistence).
METRICS_CACHE_TTL_SECONDS = 1.0
# Cap one flush at 64 bounded chunks (64 MiB / 256k lines) so a pathological
# journal cannot pin the train-feed lock forever; normal appends are 1 chunk.
MAX_DELTA_CHUNKS_PER_FLUSH = 64
# Bound emitted frames per tick well under the per-subscriber queue cap (512)
# and bound intermediate accumulation across chunks. game_end frames are
# terminal and exempt from trimming/capping (never dropped).
MAX_LOG_FRAMES_PER_FLUSH = 100
MAX_LIVE_FRAMES_PER_FLUSH = 56
# Kept for readability/docs: terminal frames are NOT capped/dropped; a flush
# may emit more than this if a burst genuinely contains more game_end events.
MAX_GAME_END_FRAMES_PER_FLUSH = 100
MAX_JOURNAL_EVENTS_BUFFERED = 8192

_train_executor: ThreadPoolExecutor | None = None
_train_executor_lock = threading.Lock()
_metrics_lock = threading.Lock()
_metrics_cached_at = -1e18
_metrics_cached: dict[str, Any] | None = None


def _get_train_executor() -> ThreadPoolExecutor:
    global _train_executor
    with _train_executor_lock:
        if _train_executor is None:
            _train_executor = ThreadPoolExecutor(
                max_workers=2, thread_name_prefix="fsg-train-io"
            )
        return _train_executor


async def _run_train_io(func: Any, *args: Any, **kwargs: Any) -> Any:
    """Run train-feed file/process scans on a dedicated executor.

    Keeping these off the shared default executor prevents a slow trainer
    liveness scan from starving gameplay persistence / reaper writes.
    """
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(
        _get_train_executor(), lambda: func(*args, **kwargs)
    )


def _cached_metrics_snapshot() -> dict[str, Any]:
    global _metrics_cached_at, _metrics_cached
    with _metrics_lock:
        now = time.monotonic()
        if (
            _metrics_cached is not None
            and (now - _metrics_cached_at) < METRICS_CACHE_TTL_SECONDS
        ):
            return dict(_metrics_cached)
        payload = metrics_snapshot()
        _metrics_cached = dict(payload)
        # Start the TTL at completion: the snapshot itself can be slower than
        # the TTL (trainer process scan), which previously expired it at once.
        _metrics_cached_at = time.monotonic()
        return payload


async def load_metrics_snapshot() -> dict[str, Any]:
    """Single-flight cached metrics snapshot for train-topic consumers."""
    return await _run_train_io(_cached_metrics_snapshot)


async def load_journal_backlog(end_offset: int) -> list[dict[str, str]]:
    """Backlog read on the dedicated train I/O executor."""
    return await _run_train_io(
        journal.backlog, journal.BACKLOG_LINES, None, end_offset=end_offset
    )


def reset_metrics_cache() -> None:
    """Drop the cached metrics snapshot (tests)."""
    global _metrics_cached_at, _metrics_cached
    with _metrics_lock:
        _metrics_cached_at = -1e18
        _metrics_cached = None


# FS-6b frame-rate safety valve: ~10 live frames/sec per connection. The
# train topic is a single broadcast stream, so capping the stream caps every
# connection. Per flush the budget is int(cap * interval) live frames; live
# events first coalesce per game (newest fen wins — dropping intermediate
# plies is CORRECT, the client always holds the newest position per game
# slot), then the oldest are dropped if still over budget. game_end frames
# are exempt: they are terminal and low-rate, and dropping one would strand
# the client's game slot.
LIVE_FRAME_CAP_PER_SECOND = 10.0

_task: asyncio.Task[None] | None = None
_journal_task: asyncio.Task[None] | None = None


def throttle_frames(
    events: list[tuple[str, dict[str, Any]]], interval: float
) -> list[tuple[str, dict[str, Any]]]:
    """Coalesce + cap one flush's journal events (see the cap comment above).

    Log frames pass through untouched, ahead of the live/game_end batch;
    kept live frames are ordered by event ts; game_end frames always come
    last (after their game's final position) and are NEVER dropped.
    """
    budget = max(1, int(LIVE_FRAME_CAP_PER_SECOND * max(interval, 0.001)))
    newest_by_game: dict[tuple[str, str, int], tuple[str, dict[str, Any]]] = {}
    ends: list[tuple[str, dict[str, Any]]] = []
    logs: list[tuple[str, dict[str, Any]]] = []
    for frame_type, payload in events:
        if frame_type == journal.LIVE_FRAME:
            # Slot identity is (run_id, source, game): trainer and feeder slot
            # numbers are independent namespaces and must not coalesce.
            slot_key = (
                str(payload.get("run_id", "") or ""),
                str(payload.get("source") or "trainer"),
                int(payload["game"]),
            )
            newest_by_game[slot_key] = (frame_type, payload)  # newest wins
        elif frame_type == journal.GAME_END_FRAME:
            ends.append((frame_type, payload))
        else:
            logs.append((frame_type, payload))
    live = sorted(newest_by_game.values(), key=lambda item: float(item[1]["ts"]))
    live_budget = min(budget, MAX_LIVE_FRAMES_PER_FLUSH)
    if len(logs) > MAX_LOG_FRAMES_PER_FLUSH:
        logs = logs[-MAX_LOG_FRAMES_PER_FLUSH:]
    return logs + live[-live_budget:] + ends


def _trim_journal_buffer(
    events: list[tuple[str, dict[str, Any]]], limit: int
) -> list[tuple[str, dict[str, Any]]]:
    """Drop oldest non-terminal events over ``limit``; never drop game_end."""
    overflow = len(events) - limit
    if overflow <= 0:
        return events
    kept: list[tuple[str, dict[str, Any]]] = []
    for frame in events:
        if overflow > 0 and frame[0] != journal.GAME_END_FRAME:
            overflow -= 1
            continue
        kept.append(frame)
    return kept


async def _loop(interval: float) -> None:
    """Push a metrics snapshot every ``interval`` seconds while ``train`` has subscribers."""
    while True:
        try:
            await asyncio.sleep(interval)
            if hub.subscriber_count("train") == 0:
                continue  # idle: no file read, no broadcast
            # File reads (metrics file + ledger replay + journal tail window)
            # stay off the event loop — see server.ws subscribe path.
            payload: dict[str, Any] = await load_metrics_snapshot()
            await hub.send("train", "metrics", payload)
        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception("metrics feed tick failed; retrying")
            continue


async def flush_journal(interval: float | None = None) -> None:
    """Drain the shared journal tail and fan out any resulting frames.

    Called by the tail loop and, under ``train_feed_lock()``, by the train
    subscribe path. Each read/classification step is bounded and runs
    off-loop, then the flush continues from the returned cursor until caught
    up (or ``MAX_DELTA_CHUNKS_PER_FLUSH``). Cursor ownership stays on the
    event loop and is committed only after the loop, so cancellation mid-drain
    re-reads instead of losing lines. The cursor advances even with no
    subscribers: idle lines are deliberately discarded (the subscribe-time
    backlog is the history surface), so a later subscriber never needs to seek
    the shared cursor out from under existing clients.
    """
    cursor, identity = journal.snapshot_cursor()
    next_cursor, next_identity = cursor, identity
    has_subscribers = hub.subscriber_count("train") > 0
    events: list[tuple[str, dict[str, Any]]] = []
    for _ in range(MAX_DELTA_CHUNKS_PER_FLUSH):
        chunk_cursor, chunk_events, chunk_identity = await _run_train_io(
            journal.read_delta, config.TRAIN_LOG_PATH, next_cursor, next_identity
        )
        if chunk_identity is not None:
            next_identity = chunk_identity
        if chunk_cursor == next_cursor:
            break
        next_cursor = chunk_cursor
        if has_subscribers and chunk_events:
            events.extend(chunk_events)
            if len(events) > MAX_JOURNAL_EVENTS_BUFFERED:
                events = _trim_journal_buffer(events, MAX_JOURNAL_EVENTS_BUFFERED)
    journal.advance_cursor(next_cursor, next_identity)
    if not events or hub.subscriber_count("train") == 0:
        return
    window = JOURNAL_INTERVAL_SECONDS if interval is None else interval
    for frame_type, payload in throttle_frames(events, window):
        await hub.send("train", frame_type, payload)


async def _journal_loop() -> None:
    """Push classified journal events every ``JOURNAL_INTERVAL_SECONDS``.

    The interval is re-read each tick (tests tighten it mid-flight). The cursor
    advances every tick, including idle ones; the lock makes that advance
    atomic with train subscribe's flush/backlog/registration handoff.
    """
    async with train_feed_lock():
        journal.reset_cursor()
    while True:
        try:
            interval = JOURNAL_INTERVAL_SECONDS  # re-read each tick (tests tighten it mid-flight)
            await asyncio.sleep(interval)
            async with train_feed_lock():
                await flush_journal(interval)
        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception("journal feed tick failed; retrying")
            continue


def start() -> None:
    """Start both feeds (idempotent; no-op while already running)."""
    global _task, _journal_task
    reset_metrics_cache()
    if _task is None or _task.done():
        _task = asyncio.create_task(_loop(INTERVAL_SECONDS), name="telemetry-feed")
        log.info("telemetry feed started (interval %.1fs)", INTERVAL_SECONDS)
    if _journal_task is None or _journal_task.done():
        _journal_task = asyncio.create_task(_journal_loop(), name="journal-feed")
        log.info("journal feed started (interval %.1fs)", JOURNAL_INTERVAL_SECONDS)


def _shutdown_train_executor() -> None:
    global _train_executor
    with _train_executor_lock:
        executor, _train_executor = _train_executor, None
    if executor is not None:
        executor.shutdown(wait=False, cancel_futures=True)


async def stop() -> None:
    """Cancel both feeds (idempotent; safe before start)."""
    global _task, _journal_task
    tasks = (_task, _journal_task)
    _task = None
    _journal_task = None
    for task in tasks:
        if task is not None:
            task.cancel()
    for task in tasks:
        if task is None:
            continue
        with suppress(asyncio.CancelledError):
            try:
                await task
            except Exception:
                log.warning("telemetry task stop failed", exc_info=True)
    _shutdown_train_executor()
    log.info("telemetry + journal feeds stopped")
