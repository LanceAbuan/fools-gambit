"""WebSocket hub: one connection per client, topic subscriptions, seq-numbered messages.

Fan-out architecture (slow-consumer isolation): every subscriber gets a
bounded outbound queue drained by its own pump task, so ``send()`` never
awaits a socket — one wedged/throttled connection (background tab, suspended
process, half-closed TCP) can never delay frames to the others (head-of-line
blocking). A consumer that overflows its queue is beyond interactive
catch-up: it is dropped with a warning, its transport is closed with code 1013
("Try Again Later"), and the client's reconnect+resubscribe path recovers it.
Closing the socket is what makes the drop observable: the endpoint's
``receive_json`` loop only ends when the transport closes, so without it a
dropped consumer would stay connected — permanently deaf rather than briefly
behind.
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
import threading
import time
from collections.abc import Awaitable
from contextlib import suppress
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlsplit
from weakref import WeakKeyDictionary

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from . import config, engine, journal
from .clientip import resolve_client_ip

router = APIRouter()
log = logging.getLogger(__name__)

_TOPIC = re.compile(r"^(lobby|train|game:[A-Za-z0-9]+)$")

# Per-subscriber outbound queue depth. At the production shape (~10 live
# frames/s/topic after throttling + a 10s metrics tick) this holds ~a minute
# of catch-up; a consumer behind by more than that is dropped rather than
# allowed to stall the topic.
SUBSCRIBER_QUEUE_LIMIT = 512
# A single socket send taking longer than this logs a warning (evidence for
# transport-level wedges that survive until the drop).
SLOW_SEND_WARN_SECONDS = 1.0
# WebSocket close code for an overflow drop: RFC 6455 "Try Again Later". It is
# the explicit retry signal that ends the endpoint's receive loop, so the
# client's onclose reconnect path fires instead of leaving a deaf socket open.
OVERFLOW_CLOSE_CODE = 1013
# Upper bound on the overflow drop's close handshake: a wedged transport must
# not leak the `_drop` task forever.
OVERFLOW_CLOSE_TIMEOUT_SECONDS = 5.0

# WebSocket admission state (SRV-008). Guarded by ``_conn_lock``; the counts
# include sockets that are accepted but not yet subscribed.
_connections_total = 0
_connections_by_ip: dict[str, int] = {}
# The admission counters are plain synchronous critical sections (no awaits),
# so a threading.Lock is both sufficient and safe across app/test loops.
_conn_lock = threading.Lock()

# Serializes train-topic subscription (flush + backlog + registration) against
# the journal tail loop. Without one lock, a subscribe could advance the shared
# cursor and then lose the lines appended before its registration, or receive
# the same lines both as backlog and as live frames. Locks are per event loop:
# the app/tests may create several loops in one process, and an asyncio.Lock
# must never be shared across them.
_train_feed_locks: WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Lock] = (
    WeakKeyDictionary()
)
# One send lock per socket: multiple topic pumps and direct control frames
# must not call ws.send_json concurrently on the same Starlette WebSocket.
_send_locks: WeakKeyDictionary[WebSocket, asyncio.Lock] = WeakKeyDictionary()


def _send_lock(ws: WebSocket) -> asyncio.Lock:
    lock = _send_locks.get(ws)
    if lock is None:
        lock = asyncio.Lock()
        _send_locks[ws] = lock
    return lock


async def _ws_send_json(ws: WebSocket, payload: dict[str, Any]) -> None:
    async with _send_lock(ws):
        await ws.send_json(payload)


async def _ws_close(ws: WebSocket, code: int) -> None:
    async with _send_lock(ws):
        await ws.close(code=code)


async def _close_socket_direct(ws: WebSocket, code: int) -> None:
    """Close a socket without waiting on the shared per-socket send lock."""
    await ws.close(code=code)


async def _force_close_transport(ws: WebSocket, code: int) -> None:
    """Best-effort transport close bypassing locks after a timed-out close.

    Starlette's WebSocket exposes the raw ASGI ``_send`` callable; invoking it
    directly with ``websocket.close`` avoids both the shared send lock (which a
    stalled sibling pump might still hold) and a wedged ``close()`` state
    machine. Non-Starlette/test doubles without ``_send`` are left alone.
    """
    send = getattr(ws, "_send", None)
    if not callable(send):
        return
    try:
        await asyncio.wait_for(
            send({"type": "websocket.close", "code": code}),
            timeout=OVERFLOW_CLOSE_TIMEOUT_SECONDS,
        )
    except Exception:
        log.debug("hub: force transport close failed", exc_info=True)


async def _cancel_and_await_tasks(
    tasks: list[asyncio.Task[Any]], *, timeout: float | None = None
) -> list[asyncio.Task[Any]]:
    """Cancel tasks and await termination; returns tasks still running after timeout."""
    current = asyncio.current_task()
    pending = [task for task in tasks if task is not current and not task.done()]
    for task in pending:
        task.cancel()
    if not pending:
        return []
    done, still = await asyncio.wait(pending, timeout=timeout)
    for task in still:
        task.cancel()
    for task in done:
        if not task.cancelled():
            with suppress(Exception):
                task.result()
    return list(still)


async def _close_wedged_transport(ws: WebSocket, code: int) -> None:
    """Close a transport whose pump ignored cancellation (bounded + raw fallback)."""
    try:
        await asyncio.wait_for(
            _close_socket_direct(ws, code), timeout=OVERFLOW_CLOSE_TIMEOUT_SECONDS
        )
    except Exception:
        log.warning(
            "hub: close of wedged transport failed or timed out (code %d); forcing transport close",
            code,
            exc_info=True,
        )
        with suppress(Exception):
            await _force_close_transport(ws, code)


def train_feed_lock() -> asyncio.Lock:
    """The train-feed handoff lock for the running event loop."""
    loop = asyncio.get_running_loop()
    lock = _train_feed_locks.get(loop)
    if lock is None:
        lock = asyncio.Lock()
        _train_feed_locks[loop] = lock
    return lock


class _FrameTooLarge(Exception):
    """Inbound WebSocket frame exceeded WS_MAX_FRAME_BYTES."""


def _origin_allowed(ws: WebSocket) -> bool:
    """Allow non-browser clients, configured dev origins, and same-origin.

    A browser sends Origin on the WebSocket handshake. A missing Origin is a
    non-browser client (CLI/tests) and is allowed. A present Origin must be in
    FSG_ORIGINS or match the request Host (same-origin production).
    """
    origin = ws.headers.get("origin")
    if not origin:
        return True
    if origin in config.ALLOWED_ORIGINS:
        return True
    host = ws.headers.get("host")
    if not host:
        return False
    try:
        return urlsplit(origin).netloc == host
    except ValueError:
        return False


def _admit_connection(ws: WebSocket) -> str | None:
    """Reserve a connection slot, returning the client IP or None if full."""
    global _connections_total
    peer = ws.client.host if ws.client else None
    ip = resolve_client_ip(peer, getattr(ws, "headers", None))
    with _conn_lock:
        if _connections_total >= config.WS_MAX_CONNECTIONS:
            return None
        if _connections_by_ip.get(ip, 0) >= config.WS_MAX_CONNECTIONS_PER_IP:
            return None
        _connections_total += 1
        _connections_by_ip[ip] = _connections_by_ip.get(ip, 0) + 1
        return ip


def _release_connection(ip: str) -> None:
    global _connections_total
    with _conn_lock:
        _connections_total = max(0, _connections_total - 1)
        remaining = _connections_by_ip.get(ip, 0) - 1
        if remaining > 0:
            _connections_by_ip[ip] = remaining
        else:
            _connections_by_ip.pop(ip, None)


async def _receive_json(ws: WebSocket) -> object:
    """Receive one JSON frame with an explicit size cap.

    Starlette's ``receive_json`` has no frame limit, so a single oversized
    message could be buffered before validation. Read the raw ASGI message,
    enforce the cap, then decode.
    """
    message = await ws.receive()
    if message["type"] == "websocket.disconnect":
        raise WebSocketDisconnect(message.get("code", 1000))
    text = message.get("text")
    if text is None:
        data = message.get("bytes") or b""
        if len(data) > config.WS_MAX_FRAME_BYTES:
            raise _FrameTooLarge
        text = data.decode("utf-8")
    if len(text.encode("utf-8")) > config.WS_MAX_FRAME_BYTES:
        raise _FrameTooLarge
    return json.loads(text)


def _now() -> str:
    return datetime.now(UTC).isoformat()


def lobby_state() -> list[dict[str, Any]]:
    """Active games for the Watch tab. ``opponent``/``strength`` added in WP-A slice 2;
    ``id`` is an additive alias of ``game_id`` aligning with the REST archive shape.

    Finished sessions stay in the process cache (bounded, lazily rehydrated) but
    are not live games, so they are excluded from the lobby payload."""
    return [
        {
            "game_id": s.id,
            "id": s.id,
            "orientation": s.orientation,
            "status": s.status,
            "opponent": s.opponent,
            "strength": s.strength,
        }
        for s in engine.all_sessions()
        if s.status == "active"
    ]


class _Subscriber:
    """One connection's outbound mailbox + its pump task."""

    def __init__(self, ws: WebSocket) -> None:
        self.ws = ws
        self.queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=SUBSCRIBER_QUEUE_LIMIT)
        self.task: asyncio.Task[None] | None = None
        self.dropped = False  # overflow drop in flight; skip further enqueues silently


async def _pump(owner: Hub, topic: str, sub: _Subscriber) -> None:
    """Drain one subscriber's mailbox to its socket, forever.

    Blocking here (transport backpressure from a consumer that stopped
    reading) stalls ONLY this connection; the hub's queue puts are
    non-awaiting, so the topic keeps flowing to everyone else. A send error
    (disconnect mid-flight) unsubscribes the dead connection.
    """
    while True:
        message = await sub.queue.get()
        started = time.perf_counter()
        try:
            await _ws_send_json(sub.ws, message)
        except Exception:
            log.warning("hub: send failed on %s; dropping subscriber", topic, exc_info=True)
            await owner.unsubscribe(topic, sub.ws)
            return
        elapsed = time.perf_counter() - started
        if elapsed >= SLOW_SEND_WARN_SECONDS:
            log.warning(
                "hub: slow send on %s took %.1fs (seq=%s) — consumer not reading",
                topic, elapsed, message.get("seq"),
            )


class Hub:
    """Topic → subscribers registry with per-topic monotonic sequence numbers."""

    def __init__(self) -> None:
        self._subs: dict[str, dict[WebSocket, _Subscriber]] = {}
        self._seq: dict[str, int] = {}
        # The event loop keeps only weak task references. Hold overflow-drop
        # tasks until completion so a close cannot be garbage-collected
        # mid-handshake; the done callback then releases the strong reference.
        self._drop_tasks: set[asyncio.Task[None]] = set()
        self._lock = asyncio.Lock()

    async def subscribe(self, topic: str, ws: WebSocket) -> None:
        async with self._lock:
            existing = self._subs.setdefault(topic, {})
            if ws in existing:
                # Re-subscribing (a client re-mounting a view sends it again)
                # used to build a SECOND _Subscriber with its own pump task and
                # leak the old one forever - 100k frames => 100k orphan tasks.
                return
            sub = _Subscriber(ws)
            existing[ws] = sub
            # Create the pump while still holding the lock so a concurrent
            # fan-out cannot observe a registered subscriber with no pump.
            sub.task = asyncio.create_task(
                _pump(self, topic, sub), name=f"hub-pump-{topic}"
            )

    async def subscribe_snapshot(
        self,
        topic: str,
        ws: WebSocket,
        mtype: str,
        payload: dict[str, Any],
    ) -> None:
        """Atomically register a subscriber and enqueue its snapshot.

        The snapshot is placed on the per-subscriber queue while holding the
        hub lock, before the pump task starts, so a concurrent live fan-out can
        never arrive ahead of it. Re-subscribing an existing connection keeps
        its single pump and appends a fresh snapshot to the current stream.
        """
        async with self._lock:
            existing = self._subs.setdefault(topic, {})
            sub = existing.get(ws)
            if sub is None:
                sub = _Subscriber(ws)
                existing[ws] = sub
                # Same registration/pump atomicity as subscribe().
                sub.task = asyncio.create_task(
                    _pump(self, topic, sub), name=f"hub-pump-{topic}"
                )
            seq = self._seq.get(topic, 0) + 1
            self._seq[topic] = seq
            # Route through _enqueue so a full queue drops the slow consumer
            # (1013 + unsubscribe) instead of raising QueueFull out of the
            # subscribe endpoint.
            self._enqueue(
                sub,
                {"seq": seq, "topic": topic, "type": mtype, "payload": payload, "ts": _now()},
                topic,
            )
            # Keep the task reference assignment inside the lock: a queue
            # overflow drop must never see a registered subscriber with no pump.
            if sub.task is None:
                sub.task = asyncio.create_task(
                    _pump(self, topic, sub), name=f"hub-pump-{topic}"
                )

    async def unsubscribe(self, topic: str, ws: WebSocket) -> None:
        async with self._lock:
            connections = self._subs.get(topic)
            if connections is None:
                return
            sub = connections.pop(ws, None)
            if not connections:
                self._subs.pop(topic, None)
                # Keep the sequence counter for long-lived feeds: reconnect/
                # resubscribe must resume the topic's monotonic stream, not
                # restart at seq 1. Per-game topics are ephemeral; drop their
                # counter once nobody is listening so churn cannot grow _seq.
                if topic.startswith("game:"):
                    self._seq.pop(topic, None)
        if sub is not None and sub.task is not None:
            task = sub.task
            if task is not asyncio.current_task():
                wedged = await _cancel_and_await_tasks(
                    [task], timeout=OVERFLOW_CLOSE_TIMEOUT_SECONDS
                )
                if wedged:
                    log.warning(
                        "hub: pump task for %s did not stop after cancel; closing transport",
                        topic,
                    )
                    await _close_wedged_transport(ws, OVERFLOW_CLOSE_CODE)

    async def unsubscribe_all(self, ws: WebSocket) -> None:
        """Remove every topic subscription for one socket (overflow drop).

        Cancels all of the socket's pumps without touching the shared send
        lock, so a stalled sibling topic pump can never keep the socket
        registered or its admission slot alive.
        """
        pump_tasks: list[asyncio.Task[Any]] = []
        async with self._lock:
            for topic in list(self._subs):
                connections = self._subs[topic]
                sub = connections.pop(ws, None)
                if sub is None:
                    continue
                if not connections:
                    self._subs.pop(topic, None)
                    if topic.startswith("game:"):
                        self._seq.pop(topic, None)
                if sub.task is not None:
                    pump_tasks.append(sub.task)
        await _cancel_and_await_tasks(
            pump_tasks, timeout=OVERFLOW_CLOSE_TIMEOUT_SECONDS
        )

    async def reserve_seq(self, topic: str) -> int:
        """Allocate the next per-topic sequence number.

        Subscribe-time snapshots share the feed's counter so a client replaying
        its last seen seq sees one monotonic stream per topic.
        """
        async with self._lock:
            seq = self._seq.get(topic, 0) + 1
            self._seq[topic] = seq
            return seq

    def subscriber_count(self, topic: str) -> int:
        """Live connections on ``topic``. Event-loop-thread use only."""
        return len(self._subs.get(topic, ()))

    def _enqueue(self, sub: _Subscriber, message: dict[str, Any], topic: str) -> None:
        """Non-blocking put; overflow drops the slow consumer, never the frame's
        delivery to everyone else."""
        if sub.dropped:
            return
        try:
            sub.queue.put_nowait(message)
        except asyncio.QueueFull:
            sub.dropped = True
            log.warning(
                "hub: %s subscriber fell >%d frames behind; dropping it",
                topic, SUBSCRIBER_QUEUE_LIMIT,
            )
            task = sub.task
            # Cancel the pump first (below) and close AFTER the drop: the
            # endpoint's `receive_json` loop only finishes when the transport
            # closes, so without an explicit close a dropped consumer would
            # remain connected and permanently deaf (the client reconnects on
            # `onclose` only). 1013 = "Try Again Later": an unambiguous signal
            # to reconnect and resubscribe. Close even if the pump was already
            # cancelled; `wait_for` + `except Exception` keep a wedged
            # transport from leaking this task.
            async def _drop() -> None:
                # Remove ALL topics for the dropped socket (not just the
                # overflowing one): sibling pumps must not stay registered or
                # keep holding the shared send lock after the drop.
                await self.unsubscribe_all(sub.ws)
                log.warning(
                    "hub: closing dropped %s transport with code %d",
                    topic, OVERFLOW_CLOSE_CODE,
                )
                try:
                    await asyncio.wait_for(
                        _close_socket_direct(sub.ws, OVERFLOW_CLOSE_CODE),
                        timeout=OVERFLOW_CLOSE_TIMEOUT_SECONDS,
                    )
                except Exception:
                    log.warning(
                        "hub: close of dropped %s transport failed or timed out (code %d); forcing transport close",
                        topic, OVERFLOW_CLOSE_CODE, exc_info=True,
                    )
                    with suppress(Exception):
                        await _force_close_transport(sub.ws, OVERFLOW_CLOSE_CODE)

            if task is not None:
                task.cancel()
            drop_task = asyncio.create_task(_drop(), name=f"hub-drop-{topic}")
            self._drop_tasks.add(drop_task)
            drop_task.add_done_callback(self._drop_tasks.discard)

    async def send(self, topic: str, mtype: str, payload: dict[str, Any]) -> None:
        started = time.perf_counter()
        # Sequence allocation and enqueue are one critical section. Releasing
        # the lock between them let two concurrent senders deliver seq N+1
        # before seq N; per-subscriber order must match the topic sequence.
        async with self._lock:
            subscribers = list(self._subs.get(topic, {}).values())
            if subscribers or not topic.startswith("game:"):
                # Long-lived feeds allocate even while idle (tested stream
                # semantics); per-game topics with no subscribers skip the
                # allocation so abandoned-game broadcasts cannot grow _seq.
                seq = self._seq.get(topic, 0) + 1
                self._seq[topic] = seq
            if subscribers:
                message = {
                    "seq": seq,
                    "topic": topic,
                    "type": mtype,
                    "payload": payload,
                    "ts": _now(),
                }
                for sub in subscribers:
                    self._enqueue(sub, message, topic)
        if not subscribers:
            return
        # Every fan-out is a yield point: a caller emitting many sends in one
        # loop turn (the tail task flushing a large journal delta) must give
        # the pumps slices between frames, or even healthy queues overflow.
        await asyncio.sleep(0)
        elapsed = time.perf_counter() - started
        if elapsed >= SLOW_SEND_WARN_SECONDS:
            log.warning("hub: fan-out to %d %s subscriber(s) took %.1fs", len(subscribers), topic, elapsed)
        elif log.isEnabledFor(logging.DEBUG):
            log.debug("hub: fan-out %s seq=%d to %d subscriber(s) in %.2fms", topic, seq, len(subscribers), elapsed * 1000.0)

    async def send_to(self, ws: WebSocket, topic: str, mtype: str, payload: dict[str, Any]) -> None:
        """Targeted delivery (backlog/snapshot frames) through the same
        per-subscriber queue, preserving that connection's frame order.

        Sequence allocation and enqueue share the hub lock with :meth:`send`,
        so a targeted frame cannot be overtaken by a concurrent live frame.
        """
        async with self._lock:
            sub = self._subs.get(topic, {}).get(ws)
            if sub is None:
                return
            seq = self._seq.get(topic, 0) + 1
            self._seq[topic] = seq
            self._enqueue(
                sub,
                {"seq": seq, "topic": topic, "type": mtype, "payload": payload, "ts": _now()},
                topic,
            )

    async def revoke_topic(self, topic: str, *, code: int = 1008) -> int:
        """Disconnect every subscriber of a topic (token rotation)."""
        async with self._lock:
            connections = self._subs.pop(topic, {})
            if topic.startswith("game:"):
                self._seq.pop(topic, None)
        if not connections:
            return 0
        pumps = [
            (sub.task, ws)
            for ws, sub in connections.items()
            if sub.task is not None
        ]
        wedged = await _cancel_and_await_tasks(
            [task for task, _ in pumps], timeout=OVERFLOW_CLOSE_TIMEOUT_SECONDS
        )
        wedged_set = set(wedged)

        async def _close_one(sock: WebSocket) -> None:
            try:
                await asyncio.wait_for(
                    _ws_close(sock, code), timeout=OVERFLOW_CLOSE_TIMEOUT_SECONDS
                )
            except Exception:
                log.warning("hub: revoke close failed for %s", topic, exc_info=True)
                with suppress(Exception):
                    await _force_close_transport(sock, code)

        closers: list[Awaitable[None]] = []
        for ws, sub in connections.items():
            if sub.task is not None and sub.task in wedged_set:
                log.warning(
                    "hub: revoke pump for %s did not stop after cancel; closing transport",
                    topic,
                )
                closers.append(_close_wedged_transport(ws, code))
            else:
                closers.append(_close_one(ws))
        if closers:
            await asyncio.gather(*closers)
        return len(connections)

    async def close(self) -> None:
        """Drop every subscriber and cancel its pump (app shutdown).

        The hub is process-global, so without this an app instance that ends
        with a live subscription leaks it into the next instance (tests, or an
        embedded server restart): telemetry would keep broadcasting to a dead
        socket and idle checks would never see zero subscribers. Connection
        admission counters are reset for the same reason.
        """
        global _connections_total
        async with self._lock:
            subscribers = [
                sub for connections in self._subs.values() for sub in connections.values()
            ]
            self._subs.clear()
            drop_tasks = list(self._drop_tasks)
            for topic in [name for name in self._seq if name.startswith("game:")]:
                self._seq.pop(topic, None)
        tasks: list[asyncio.Task[Any]] = [
            sub.task for sub in subscribers if sub.task is not None
        ]
        tasks.extend(drop_tasks)
        await _cancel_and_await_tasks(tasks, timeout=OVERFLOW_CLOSE_TIMEOUT_SECONDS)
        self._drop_tasks.clear()
        with _conn_lock:
            _connections_total = 0
            _connections_by_ip.clear()


hub = Hub()


async def _send_bounded_json(ws: WebSocket, payload: dict[str, Any]) -> None:
    """Send one control frame with a timeout; timeout means disconnect."""
    try:
        await asyncio.wait_for(
            _ws_send_json(ws, payload),
            timeout=OVERFLOW_CLOSE_TIMEOUT_SECONDS,
        )
    except TimeoutError:
        # A stalled send lock/transport must not raise out of the endpoint as
        # an ASGI traceback; treat the client as disconnected and let the
        # endpoint's cleanup/finally release its admission slot.
        log.debug("ws: control send timed out; treating client as disconnected", exc_info=True)
        raise WebSocketDisconnect(1008) from None


async def _reject(ws: WebSocket, message: str, *, topic: str = "") -> None:
    await _send_bounded_json(
        ws,
        {
            "seq": 0,
            "topic": topic,
            "type": "error",
            "payload": {"message": message},
            "ts": _now(),
        },
    )


async def _subscribe_train(ws: WebSocket) -> None:
    """Atomically flush the tail, snapshot backlog, and register a subscriber.

    The shared journal cursor is advanced under ``train_feed_lock()``; the tail
    loop takes the same lock. Pending events are delivered to already-connected
    clients first, then the new client receives metrics + aggregate backlog.
    No per-subscribe ``seek_to_now`` (which used to skip lines for existing
    subscribers) and no window in which live frames can slip between the
    backlog snapshot and registration.
    """
    # File scans stay off the event loop on the train-feed's dedicated
    # executor (single-flight cached snapshot). This snapshot may be a little
    # older than the registration instant; that is fine for telemetry, and it
    # must not delay the atomic journal handoff below.
    # Local import: telemetry imports this module's hub, so a top-level import
    # would be circular.
    from .telemetry import flush_journal, load_journal_backlog, load_metrics_snapshot

    snapshot = await load_metrics_snapshot()
    async with train_feed_lock():
        await flush_journal()
        cutoff = journal.cursor()
        backlog = await load_journal_backlog(cutoff)
        await hub.subscribe_snapshot("train", ws, "metrics", snapshot)
        for payload in backlog:
            # Additive marker: these are replayed backlog lines, not the live
            # tail — the client can render them as history.
            await hub.send_to(ws, "train", "log", {**payload, "replayed": True})


@router.websocket("/ws")
async def websocket_endpoint(ws: WebSocket) -> None:
    """Subscribe protocol: {"seq": n, "type": "subscribe", "topic": "lobby"|"train"|"game:{id}"}.

    Subscribe-time snapshots (state/metrics/lobby) are sent immediately, then
    the hub feeds live events. The train topic additionally receives a metrics
    push every 10s from :mod:`server.telemetry` while subscribed, plus the
    FS-6 journal: an aggregate-log backlog (last ≤50 lines; ``live``/
    ``game_end`` lines excluded) at subscribe — each log payload carries the
    additive ``replayed: true`` marker — then tail-pushed ``live``/
    ``game_end``/``log`` frames every 2s (schemas in ``server.telemetry``'s
    docstring; live frames are never replayed pre-subscribe). Heartbeats are
    protocol-level pings (uvicorn default 20s interval).
    """
    if not _origin_allowed(ws):
        await ws.close(code=1008)
        return
    ip = _admit_connection(ws)
    if ip is None:
        await ws.close(code=1013)
        return
    joined: set[str] = set()
    window_started = time.monotonic()
    window_frames = 0
    try:
        await ws.accept()
        while True:
            now = time.monotonic()
            if now - window_started >= config.WS_INBOUND_WINDOW_SECONDS:
                window_started = now
                window_frames = 0
            window_frames += 1
            if window_frames > config.WS_MAX_INBOUND_FRAMES:
                async def _rate_limit_close() -> None:
                    await _reject(ws, "rate limit exceeded")
                    await _ws_close(ws, 1008)

                try:
                    # Bound BOTH the error frame and close behind the shared
                    # send lock; a stalled consumer must not pin this endpoint.
                    await asyncio.wait_for(
                        _rate_limit_close(), timeout=OVERFLOW_CLOSE_TIMEOUT_SECONDS
                    )
                except Exception:
                    log.debug("ws: rate-limit reject/close failed", exc_info=True)
                return
            try:
                raw = await _receive_json(ws)
            except _FrameTooLarge:
                await _reject(ws, "frame too large")
                continue
            except (ValueError, RecursionError, UnicodeDecodeError):
                # Reject malformed input without a traceback and keep the
                # socket usable. json.loads can raise RecursionError on deep
                # nesting and plain ValueError for huge integer literals, not
                # only JSONDecodeError.
                await _reject(ws, "malformed JSON")
                continue
            if not isinstance(raw, dict):
                # A JSON list/number/string used to raise AttributeError on
                # raw.get and kill the socket with a traceback.
                await _reject(ws, "message must be a JSON object")
                continue
            if raw.get("type") == "unsubscribe":
                topic = str(raw.get("topic", ""))
                if not _TOPIC.match(topic):
                    await _reject(ws, f"invalid topic {topic!r}")
                    continue
                if topic in joined:
                    await hub.unsubscribe(topic, ws)
                    joined.discard(topic)
                await _send_bounded_json(
                    ws,
                    {
                        "seq": 0,
                        "topic": topic,
                        "type": "unsubscribed",
                        "payload": {},
                        "ts": _now(),
                    },
                )
                continue
            if raw.get("type") != "subscribe":
                await _reject(ws, "unsupported message type")
                continue
            topic = str(raw.get("topic", ""))
            if not _TOPIC.match(topic):
                await _reject(ws, f"invalid topic {topic!r}")
                continue
            if topic in joined:
                # Re-mounting views may resend subscribe on an existing socket.
                # The live subscription (and its snapshot) is already active;
                # rebuilding snapshots/backlog per duplicate would be expensive
                # and would duplicate backlog frames.
                continue
            if len(joined) >= config.WS_MAX_TOPICS_PER_SOCKET:
                await _reject(ws, "too many subscriptions", topic=topic)
                continue
            if topic.startswith("game:"):
                gid = topic.split(":", 1)[1]
                raw_token = raw.get("token")
                token = (
                    raw_token
                    if isinstance(raw_token, str) and raw_token
                    else ws.cookies.get(f"fsg_play_{gid}")
                )
                try:
                    await asyncio.to_thread(engine.authorize_play_game_sync, gid, token)
                    session = await engine.aget_session(gid)
                except engine.NotFound:
                    await _reject(ws, f"unknown game {topic}", topic=topic)
                    continue
                except engine.Forbidden:
                    await _reject(ws, "invalid play token", topic=topic)
                    continue
            try:
                if topic.startswith("game:"):
                    # Serialize with the mutation/persist/broadcast critical
                    # section: the snapshot cannot be older than a live frame the
                    # client is about to receive, and a session evicted by a failed
                    # write is never subscribed in its detached state. Re-check
                    # the capability under the lock so a rotation racing this
                    # subscribe cannot authorize an old token after revocation.
                    async with session.mutation_lock:
                        if not engine.is_current_session(session):
                            await _reject(ws, "game state changed; retry", topic=topic)
                            continue
                        if not engine.verify_play_token(session, token):
                            await _reject(ws, "invalid play token", topic=topic)
                            continue
                        await hub.subscribe_snapshot(topic, ws, "state", session.snapshot())
                elif topic == "train":
                    await _subscribe_train(ws)
                else:  # lobby
                    await hub.subscribe_snapshot(
                        topic, ws, "lobby", {"active_games": lobby_state()}
                    )
            except BaseException:
                # A cancelled/failed subscribe (e.g. during train backlog send)
                # must not leave an orphaned hub subscriber/pump behind.
                await hub.unsubscribe(topic, ws)
                raise
            joined.add(topic)
    except WebSocketDisconnect:
        pass
    finally:
        async def _cleanup() -> None:
            for topic in list(joined):
                try:
                    await hub.unsubscribe(topic, ws)
                except Exception:
                    log.warning("ws cleanup: unsubscribe %s failed", topic, exc_info=True)

        cleanup_task = asyncio.create_task(_cleanup())
        pending_cancel: asyncio.CancelledError | None = None
        try:
            # Keep a strong reference and await cleanup even if this endpoint
            # task is cancelled; only then release the admission counters.
            while not cleanup_task.done():
                try:
                    await asyncio.shield(cleanup_task)
                except asyncio.CancelledError as exc:
                    if cleanup_task.done():
                        break
                    pending_cancel = exc
            if cleanup_task.done():
                with suppress(BaseException):
                    cleanup_task.result()
        finally:
            if not cleanup_task.done():
                with suppress(BaseException):
                    await cleanup_task
            _release_connection(ip)
        if pending_cancel is not None:
            raise pending_cancel
