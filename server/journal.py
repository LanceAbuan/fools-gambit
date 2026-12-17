"""Training journal reader (FS-6/FS-6b): parsing + tailing ``data/train_log.jsonl``.

The training pipeline appends structured events, one JSON object per line.
This module is pure file logic — no hub, no event loop — so the WS subscribe
path (:mod:`server.ws`) and the tail task (:mod:`server.telemetry`) share it
without import cycles.

Two event kinds route onto dedicated WS frames (wire schemas documented in
:mod:`server.telemetry`); everything else flows as a plain ``log`` frame:

    {"kind": "live", "game": 3, "ply": 17, "move": "e2e4",
     "fen": "rnbq... w KQkq - 3", "run_id": "2026...", "source": "trainer",
     "ts": 1795245000.0}

    {"kind": "game_end", "game": 3, "result": "1-0", "plies": 84,
     "run_id": "2026...", "source": "trainer", "ts": 1795245010.0}

Parsing is defensive against writer-side drift: ``kind`` matches
case-insensitively, common field-name aliases are accepted (``game_id`` for
``game``, ``uci``/``move_uci`` for ``move``, ``position``/``board`` for
``fen``, ``timestamp`` for ``ts``, ...), numerics arrive coerced, and a
``live``/``game_end`` line without a routable ``game`` degrades to a log
frame rather than being dropped. Unknown kinds render as log frames — never
dropped, never fatal.

The tail cursor (byte offset of the next unread line) lives here so both the
loop and the subscribe path can advance it; :func:`seek_to_now` is the
FS-6b stale-replay guard (a fresh subscriber never receives pre-subscribe
position frames).

Two scale/ops guarantees (audit F-3):

- Subscribe-time :func:`backlog` costs O(the last lines' byte span), never
  O(file): the window start is located by walking backward in ``TAIL_CHUNK``
  blocks counting newlines (:func:`_tail_start`), so a 100k+-line journal
  costs the same as a fresh one on every train-topic subscribe.
- The tail is rotation-tolerant: a journal truncated in place (size shrink)
  or replaced under the cursor (changed ``st_dev``/``st_ino`` identity)
  restarts at the new file's top. The training side owns any rotator and its
  size threshold; this reader only guarantees it never crashes, never slices
  garbage from a replacement's middle, and never replays pre-subscribe lines
  across a rotation. Filesystems that report no file index (FAT, some
  network mounts) degrade to size-shrink detection alone.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
from pathlib import Path
from typing import Any

from . import config

log = logging.getLogger(__name__)

BACKLOG_LINES = 50  # sent on train-topic subscribe
TAIL_CHUNK = 64 * 1024  # bytes per backward step when locating the backlog window
# Per-tick bound for live tail reads: a rotated/restarted 64 MB journal is
# consumed in bounded chunks instead of one unbounded synchronous read/parse.
DELTA_MAX_BYTES = 1024 * 1024
DELTA_MAX_LINES = 4096
# Bound how far one tick scans past an overlong unterminated line before
# advancing with a placeholder (keeps the cursor moving, never stalls).
MAX_OVERSIZED_LINE_BYTES = 8 * 1024 * 1024
# Backlog reads obey the same bounded-cardinality policy as read_delta: the
# backward newline scan and the read span are capped, and individual lines
# over the delta chunk budget are skipped.
BACKLOG_MAX_BYTES = MAX_OVERSIZED_LINE_BYTES
MAX_BACKLOG_LINE_BYTES = DELTA_MAX_BYTES

LIVE_FRAME = "live"
GAME_END_FRAME = "game_end"
STREAM_KINDS = frozenset({LIVE_FRAME, GAME_END_FRAME})

# Field-name aliases tolerated on journal lines (the writer's exact names may shift).
_GAME_KEYS: tuple[str, ...] = ("game", "game_id", "game_index")
_PLY_KEYS: tuple[str, ...] = ("ply", "move_number", "move_no")
_MOVE_KEYS: tuple[str, ...] = ("move", "uci", "move_uci")
_FEN_KEYS: tuple[str, ...] = ("fen", "position", "board")
_RESULT_KEYS: tuple[str, ...] = ("result", "outcome")
_PLIES_KEYS: tuple[str, ...] = ("plies", "ply_count", "num_plies", "moves")
_RUN_KEYS: tuple[str, ...] = ("run_id", "run")
_SOURCE_KEYS: tuple[str, ...] = ("source",)
_TS_KEYS: tuple[str, ...] = ("ts", "timestamp", "time")

# Shared tail state (event-loop use only). ``_cursor`` is the byte offset of
# the next unread journal line; ``_identity`` is the (st_dev, st_ino, head
# bytes) of the file that cursor points into, so a rotated/replaced file is
# detected even when its size already exceeds the stale offset.
_cursor = 0
_identity: tuple[int, int, bytes] | None = None


def _decode(raw: str | bytes) -> str:
    return raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else raw


def _first(data: dict[str, Any], keys: tuple[str, ...], default: Any = None) -> Any:
    """First non-None value among alias ``keys`` (writer-shape tolerance)."""
    for key in keys:
        if data.get(key) is not None:
            return data[key]
    return default


def _as_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return default


def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    if not math.isfinite(result):
        return default
    return result


def _as_str(value: Any, default: str = "") -> str:
    return default if value is None else str(value)


def _first_line_prefix(path: Path) -> bytes:
    """First complete line (bounded) for stable line ids as a short file grows."""
    try:
        with path.open("rb") as handle:
            return handle.readline(4096)
    except OSError:
        return b""


def _file_key(path: Path, st: os.stat_result | None = None) -> str:
    """Stable-enough file namespace for journal line ids (rotation changes it).

    Uses the first complete line rather than a fixed head slice: hashing fewer
    than 64 bytes made every line_id change while a new journal was still
    shorter than the head window.
    """
    try:
        if st is None:
            st = path.stat()
    except OSError:
        return "0:0"
    prefix = hashlib.sha256(_first_line_prefix(path)).hexdigest()[:12]
    return f"{st.st_dev}:{st.st_ino}:{prefix}"


def _log_line_id(file_key: str, offset: int) -> str:
    return f"{file_key}:{offset}"


def parse_event(raw: str | bytes) -> dict[str, Any] | None:
    """The line's raw JSON object; None when blank, unparseable, or not an object."""
    text = _decode(raw).strip()
    if not text:
        return None
    try:
        data = json.loads(text)
    except (ValueError, RecursionError):
        return None
    return data if isinstance(data, dict) else None


def parse_line(raw: str | bytes) -> dict[str, str] | None:
    """Map one journal line onto the pinned ``{level, message}`` log payload.

    Blank lines yield None; unparseable lines pass through verbatim at info.
    """
    text = _decode(raw).strip()
    if not text:
        return None
    data = parse_event(text)
    if data is None:
        return {"level": "info", "message": text}
    message = data.get("message")
    if message is None:
        message = json.dumps(data, sort_keys=True)
    return {"level": str(data.get("level", "info")), "message": str(message)}


def classify_line(raw: str | bytes) -> tuple[str, dict[str, Any]] | None:
    """Route one journal line: ``("live"|"game_end", payload)`` or ``("log", payload)``.

    None only for blank lines. See the module docstring for the tolerance
    rules; a live/game_end line lacking a routable ``game`` falls back to a
    log frame so nothing is silently lost.
    """
    text = _decode(raw).strip()
    if not text:
        return None
    data = parse_event(text)
    if data is None:
        return ("log", {"level": "info", "message": text})
    kind = str(data.get("kind", "")).strip().lower()
    game = _first(data, _GAME_KEYS)
    if kind in STREAM_KINDS and game is not None:
        ts = _as_float(_first(data, _TS_KEYS, 0.0))
        source = _as_str(_first(data, _SOURCE_KEYS, "trainer"), "trainer") or "trainer"
        if kind == LIVE_FRAME:
            return (
                LIVE_FRAME,
                {
                    "game": _as_int(game),
                    "ply": _as_int(_first(data, _PLY_KEYS, 0)),
                    "move": _as_str(_first(data, _MOVE_KEYS, "")),
                    "fen": _as_str(_first(data, _FEN_KEYS, "")),
                    "run_id": _as_str(_first(data, _RUN_KEYS, "")),
                    "source": source,
                    "ts": ts,
                },
            )
        return (
            GAME_END_FRAME,
            {
                "game": _as_int(game),
                "result": _as_str(_first(data, _RESULT_KEYS, "")),
                "plies": _as_int(_first(data, _PLIES_KEYS, 0)),
                "run_id": _as_str(_first(data, _RUN_KEYS, "")),
                "source": source,
                "ts": ts,
            },
        )
    payload = parse_line(text)
    return ("log", payload) if payload is not None else None


def _tail_start(
    path: Path, limit: int, size: int, *, max_scan: int | None = BACKLOG_MAX_BYTES
) -> int:
    """Byte offset just after the ``limit``-th newline counting from EOF.

    That offset starts a tail window holding the last ``limit`` lines when the
    file does not end with a newline, and the last ``limit - 1`` lines when it
    does (the trailing newline consumes one count). :func:`backlog` therefore
    requests ``limit + 1`` and trims with ``splitlines()[-limit:]`` — exact in
    both cases. Returns 0 when the file has fewer than ``limit`` newlines
    within the scan budget. The scan walks backward in ``TAIL_CHUNK`` blocks,
    bounded by ``max_scan`` bytes, so a single huge/huge-unterminated line can
    never force an unbounded read.
    """
    remaining = limit
    pos = size
    scanned = 0
    with path.open("rb") as handle:
        while pos > 0 and remaining > 0:
            if max_scan is not None and scanned >= max_scan:
                return pos
            step = min(TAIL_CHUNK, pos)
            if max_scan is not None:
                step = min(step, max_scan - scanned)
            if step <= 0:
                return pos
            pos -= step
            scanned += step
            handle.seek(pos)
            block = handle.read(step)
            found = block.count(b"\n")
            if found >= remaining:
                index = block.rfind(b"\n")
                for _ in range(remaining - 1):
                    index = block.rfind(b"\n", 0, index)
                return pos + index + 1
            remaining -= found
    return 0


def backlog(
    limit: int = BACKLOG_LINES,
    path: Path | None = None,
    *,
    end_offset: int | None = None,
) -> list[dict[str, str]]:
    """Last ``limit`` journal lines as LOG payloads, oldest first.

    FS-6b: ``live``/``game_end`` lines are EXCLUDED — old positions are noise;
    a client joining mid-stream gets live frames from subscription time
    onward. The window is the last ``limit`` lines, minus position frames, so
    a dense live stream can legitimately produce an empty backlog (the
    metrics snapshot + live tail cover the client).

    Audit F-3: the read is O(the window's byte span), never O(file) — the
    window start is located by :func:`_tail_start`'s backward newline scan,
    so a 100k+-line journal costs the same as a fresh one on every subscribe.
    """
    target = path or config.TRAIN_LOG_PATH
    try:
        st = target.stat()
        size = st.st_size
        current = size if end_offset is None else min(size, max(0, int(end_offset)))
        if current <= 0:
            return []
        start = _tail_start(target, limit + 1, current)
        adjusted = False
        with target.open("rb") as handle:
            if start > 0:
                handle.seek(start - 1)
                if handle.read(1) != b"\n":
                    adjusted = True
            handle.seek(start)
            read_end = min(current, start + BACKLOG_MAX_BYTES) if adjusted else current
            chunk = handle.read(read_end - start)
        base_offset = start
        if adjusted:
            idx = chunk.find(b"\n")
            if idx < 0:
                return []
            chunk = chunk[idx + 1 :]
            base_offset = start + idx + 1
        # Ignore a trailing partial line (writer mid-write; no newline yet).
        cut = chunk.rfind(b"\n")
        if cut < 0:
            return []
        chunk = chunk[: cut + 1]
    except (OSError, ValueError, OverflowError):
        return []
    file_key = _file_key(target, st)
    offset = base_offset
    raw_lines: list[tuple[int, bytes]] = []
    for raw in chunk.splitlines(keepends=True):
        raw_lines.append((offset, raw))
        offset += len(raw)
    frames: list[dict[str, str]] = []
    for line_offset, raw in raw_lines[-limit:]:
        if len(raw) > MAX_BACKLOG_LINE_BYTES:
            log.debug("backlog: skipping oversized journal line (%d bytes)", len(raw))
            continue
        classified = classify_line(raw)
        if classified is not None and classified[0] == "log":
            payload = dict(classified[1])
            payload["line_id"] = _log_line_id(file_key, line_offset)
            frames.append(payload)
    return frames


def delta(path: Path, offset: int) -> tuple[int, list[tuple[str, dict[str, Any]]]]:
    """Classified complete lines appended since ``offset``: ``(new_offset, events)``.

    A trailing partial line (writer mid-write) is left for the next call; a
    truncated/rotated file restarts the tail from the top. (Replacement of a
    same-or-larger-sized file is reconciled via file identity in
    :func:`delta_from_cursor`.)
    """
    try:
        current = path.stat().st_size
    except OSError:
        return offset, []
    if current < offset:
        offset = 0  # truncated or rotated: re-read from the top
    if current == offset:
        return offset, []
    try:
        with path.open("rb") as handle:
            handle.seek(offset)
            chunk = handle.read()
    except OSError:
        log.exception("journal read failed at offset %d", offset)
        return offset, []
    cut = chunk.rfind(b"\n")
    if cut < 0:
        return offset, []  # no complete line yet
    file_key = _file_key(path)
    events: list[tuple[str, dict[str, Any]]] = []
    line_offset = offset
    for raw in chunk[:cut].splitlines(keepends=True):
        classified = classify_line(raw)
        if classified is not None:
            kind, payload = classified
            if kind == "log":
                payload = {**payload, "line_id": _log_line_id(file_key, line_offset)}
            events.append((kind, payload))
        line_offset += len(raw)
    return offset + cut + 1, events


def read_delta(
    path: Path,
    offset: int,
    identity: tuple[int, int, bytes] | None = None,
    *,
    max_bytes: int | None = None,
    max_lines: int | None = None,
) -> tuple[int, list[tuple[str, dict[str, Any]]], tuple[int, int, bytes] | None]:
    """Pure-file, bounded tail delta (safe to run in a worker thread).

    Returns ``(new_offset, events, new_identity)``. Rotation reconciliation
    uses the same (stat + head-prefix) identity rules as ``_reconciled_cursor``;
    cursor ownership stays with the caller/event loop.
    """
    byte_limit = DELTA_MAX_BYTES if max_bytes is None else max(1, int(max_bytes))
    line_limit = DELTA_MAX_LINES if max_lines is None else max(1, int(max_lines))
    try:
        st = path.stat()
    except OSError:
        return offset, [], identity
    current_size = st.st_size
    reconciled = 0 if current_size < offset else offset
    current_identity = _file_identity(path, st)
    if identity is not None and current_identity is not None:
        same_index = current_identity[:2] == identity[:2]
        if not same_index and current_identity[1]:
            reconciled = 0
        previous_head = identity[2]
        if previous_head and not current_identity[2].startswith(previous_head):
            reconciled = 0
    next_identity = current_identity or identity
    if current_size == reconciled:
        return reconciled, [], next_identity
    end = min(current_size, reconciled + byte_limit)
    try:
        with path.open("rb") as handle:
            handle.seek(reconciled)
            chunk = handle.read(end - reconciled)
    except OSError:
        log.exception("journal read failed at offset %d", reconciled)
        return reconciled, [], next_identity
    cut = chunk.rfind(b"\n")
    if cut < 0:
        if end >= current_size:
            return reconciled, [], next_identity  # incomplete trailing line at EOF
        # The byte cap split an overlong line and more data follows: skip
        # through the next newline in bounded chunks (bounded scan cap), then
        # emit one placeholder log frame so the cursor always advances.
        consumed = len(chunk)
        found_newline = False
        try:
            with path.open("rb") as handle:
                handle.seek(end)
                remaining = MAX_OVERSIZED_LINE_BYTES
                while remaining > 0:
                    more = handle.read(min(TAIL_CHUNK, remaining))
                    if not more:
                        break
                    idx = more.find(b"\n")
                    if idx >= 0:
                        consumed += idx + 1
                        found_newline = True
                        break
                    consumed += len(more)
                    remaining -= len(more)
        except OSError:
            log.exception("journal oversized-line scan failed at offset %d", end)
            return reconciled, [], next_identity
        stop = min(current_size, reconciled + consumed)
        if not found_newline and stop >= current_size:
            return reconciled, [], next_identity
        file_key = _file_key(path, st)
        payload: dict[str, Any] = {
            "level": "warn",
            "message": f"omitted oversized journal line ({consumed} bytes)",
        }
        payload["line_id"] = _log_line_id(file_key, reconciled)
        return stop, [("log", payload)], next_identity
    raw_lines = chunk[: cut + 1].splitlines(keepends=True)
    if len(raw_lines) > line_limit:
        raw_lines = raw_lines[:line_limit]
    file_key = _file_key(path, st)
    events: list[tuple[str, dict[str, Any]]] = []
    line_offset = reconciled
    for raw in raw_lines:
        classified = classify_line(raw)
        if classified is not None:
            kind, payload = classified
            if kind == "log":
                payload = {**payload, "line_id": _log_line_id(file_key, line_offset)}
            events.append((kind, payload))
        line_offset += len(raw)
    return line_offset, events, next_identity


def size(path: Path | None = None) -> int:
    """Current journal size in bytes (0 when absent)."""
    target = path or config.TRAIN_LOG_PATH
    try:
        return target.stat().st_size
    except OSError:
        return 0


def _tail_lines(target: Path) -> list[bytes]:
    """The journal tail window's lines (last ``TAIL_CHUNK`` bytes), or [] when absent."""
    try:
        current = target.stat().st_size
        if current == 0:
            return []
        start = max(0, current - TAIL_CHUNK)
        with target.open("rb") as handle:
            handle.seek(start)
            chunk = handle.read(current - start)
    except OSError:
        return []
    return chunk.splitlines()


def latest_event(path: Path | None = None) -> dict[str, Any] | None:
    """Newest event object carrying a positive ``ts`` in the journal tail, or None.

    O(TAIL_CHUNK): reads only the last 64KB (hundreds of lines — the live
    stream alone guarantees the newest line sits there whenever the trainer
    is writing), and walks backward over unparseable/ts-less lines.
    """
    target = path or config.TRAIN_LOG_PATH
    for raw in reversed(_tail_lines(target)):
        data = parse_event(raw)
        if data is None:
            continue
        value = _first(data, _TS_KEYS)
        if value is None:
            continue
        if _as_float(value, 0.0) > 0.0:
            return data
    return None


def latest_event_ts(path: Path | None = None) -> float | None:
    """Newest event ``ts`` in the journal's tail window, or None.

    Feeds the metrics feed's ``last_journal_ts`` / ``gate_in_progress`` hint;
    a vanished file is None, never an error.
    """
    data = latest_event(path)
    if data is None:
        return None
    return _as_float(_first(data, _TS_KEYS), 0.0)


def latest_run_id(path: Path | None = None) -> str | None:
    """Newest journal event's run id (the run actually writing), or None.

    ``live``/``iteration`` lines carry ``run_id``; lines without one are
    skipped by walking further back. Used by the metrics feed to scope the
    trainer-process match (see :func:`server.trainer.trainer_alive`).
    """
    target = path or config.TRAIN_LOG_PATH
    for raw in reversed(_tail_lines(target)):
        data = parse_event(raw)
        if data is None:
            continue
        value = _first(data, _RUN_KEYS)
        if value is None or str(value) == "":
            continue
        return str(value)
    return None


_HEAD_BYTES = 64


def _head_prefix(path: Path) -> bytes:
    """First bytes of the journal: the rotation discriminator that survives inode reuse."""
    try:
        with path.open("rb") as handle:
            return handle.read(_HEAD_BYTES)
    except OSError:
        return b""


def _file_identity(path: Path, st: os.stat_result | None = None) -> tuple[int, int, bytes] | None:
    """Identity of the file being tailed: (volume, index, head bytes).

    ``(st_dev, st_ino)`` alone is not enough: several filesystems hand a
    just-freed index straight back after an unlink (NTFS routinely, ext4/tmpfs
    as well), so a delete-and-recreate rotation looked like an ordinary append
    to a size-only check and the tail streamed a garbage slice from the middle
    of the replacement. Comparing the file's first bytes detects the
    replacement even when the index is reused or the OS reports none.
    """
    if st is None:
        try:
            st = path.stat()
        except OSError:
            return None
    try:
        with path.open("rb") as handle:
            head = handle.read(_HEAD_BYTES)
    except OSError:
        return None
    return (st.st_dev, st.st_ino, head)


def _reconciled_cursor(
    path: Path, cursor: int, identity: tuple[int, int, bytes] | None
) -> int:
    """``cursor`` after rotation reconciliation: 0 when the file was truncated
    in place (size shrink) or replaced under it (identity change), else unchanged.

    Replacement detection is (st_dev, st_ino, head prefix), which covers
    delete-and-recreate rotation even when the replacement already outgrew the
    old cursor and the filesystem reused the freed inode — the case a size-only
    tail answers with a garbage mid-file slice. The head comparison is a
    prefix test, so a journal that merely grew from shorter than ``_HEAD_BYTES``
    is not mistaken for a rotation.
    """
    try:
        st = path.stat()
    except OSError:
        return cursor  # vanished mid-tick: the next tick reconciles its successor
    if st.st_size < cursor:
        return 0
    current = _file_identity(path, st)
    if identity is not None and current is not None:
        same_index = current[:2] == identity[:2]
        if not same_index and current[1]:
            return 0
        previous_head = identity[2]
        if previous_head and not current[2].startswith(previous_head):
            return 0
    return cursor


def cursor() -> int:
    """Current tail byte offset (next unread line)."""
    return _cursor


def _refresh_identity(path: Path) -> None:
    """Remember the current file identity; keep the last one when absent mid-tick.

    A transient OSError (rotator between unlink and recreate, Windows sharing
    hiccup) must not erase the identity the cursor was reconciled against; the
    next tick needs it to detect a larger replacement at the old offset.
    """
    global _identity
    identity = _file_identity(path)
    if identity is not None:
        _identity = identity


def reset_cursor() -> None:
    """Re-anchor the tail cursor to EOF (tail-loop start), refreshing file identity."""
    global _cursor, _identity
    target = config.TRAIN_LOG_PATH
    _cursor = size(target)
    _identity = _file_identity(target)


def seek_to_now() -> None:
    """Advance the cursor to EOF — the FS-6b stale-replay guard.

    Called on train-topic subscribe (before the subscriber is registered):
    lines appended while nobody watched are never replayed as live frames.
    Recent aggregate history still arrives via :func:`backlog`. Rotation-aware:
    a truncated/replaced journal re-anchors at the NEW file's EOF, never at a
    stale offset into its middle.
    """
    global _cursor
    target = config.TRAIN_LOG_PATH
    _cursor = max(_reconciled_cursor(target, _cursor, _identity), size(target))
    _refresh_identity(target)


def snapshot_cursor() -> tuple[int, tuple[int, int, bytes] | None]:
    """Snapshot the shared tail cursor + file identity (event-loop ownership)."""
    return _cursor, _identity


def advance_cursor(
    cursor: int, identity: tuple[int, int, bytes] | None = None
) -> None:
    """Commit a ``read_delta`` result back to the shared tail state."""
    global _cursor, _identity
    _cursor = cursor
    if identity is not None:
        _identity = identity


def delta_from_cursor(
    path: Path | None = None,
    *,
    max_bytes: int | None = None,
    max_lines: int | None = None,
) -> list[tuple[str, dict[str, Any]]]:
    """Classified events since the shared cursor; advances it in bounded chunks.

    Rotation-aware (:func:`read_delta`): a journal truncated or replaced under
    the cursor restarts the tail from the top, so the new file's lines flow as
    fresh events (in chunks across ticks when large) and a stale offset can
    never slice garbage from a replacement's middle.
    """
    target = path or config.TRAIN_LOG_PATH
    current, identity = snapshot_cursor()
    cursor, events, next_identity = read_delta(
        target,
        current,
        identity,
        max_bytes=max_bytes,
        max_lines=max_lines,
    )
    advance_cursor(cursor, next_identity)
    return events
