"""Training journal (FS-6): structured events on ``data/train_log.jsonl``.

One JSON object per line, appended at every training iteration and every
arena gate; the backend tails this file on ``train``-topic WS subscribes
(FS-6's backend half reads the same contract). Events are append-only and
self-describing — every line carries ``kind`` and ``ts`` so the tailer can
route without knowing the writer.

Line contracts (superset of the FS-6 required keys — iteration, loss,
policy_loss, value_loss, elo, arena_result, ts):

    {"kind": "iteration", "iteration": int, "loss": float|null,
     "policy_loss": float|null, "value_loss": float|null, "elo": float|null,
     "arena_result": null, "games": int, "buffer_size": int,
     "games_per_hour": float|null, "regime": str, "run_id": str, "ts": float}

    {"kind": "arena", "iteration": int, "checkpoint": str, "opponent": str,
     "games": int, "wins": int, "draws": int, "losses": int,
     "gate_index": int, "openings": [str],
     "confirmation": {"games": int, "wins": int, "draws": int, "losses": int,
                      "win_rate": float, "openings": [str]}|null,
     "arena_result": {"win_rate": float, "promoted": bool},
     "elo": float|null, "regime": str, "run_id": str, "ts": float}
"""
from __future__ import annotations

import json
import logging
import os
import threading
import time
from collections.abc import Mapping
from pathlib import Path
from typing import IO, Any

log = logging.getLogger(__name__)

JOURNAL_FILENAME = "train_log.jsonl"


class TrainingJournal:
    """Append-only JSONL event log with one object per line.

    Thread-safe: a lock serializes appends so concurrent game threads (FS-6b
    streams one event per ply) produce whole, non-interleaved lines. The file
    handle is opened once and kept for the journal's life — per-event reopen
    proved measurable on Windows (hundreds of opens per collection) — and
    every line is flushed on append so tailing readers see it immediately.
    """

    def __init__(
        self,
        path: Path | str = Path("data") / JOURNAL_FILENAME,
        *,
        max_bytes: int = 64 * 1024 * 1024,
        backup_count: int = 3,
    ) -> None:
        self.path = Path(path)
        self.max_bytes = max(0, int(max_bytes))
        self.backup_count = max(0, int(backup_count))
        self._lock = threading.Lock()
        self._handle: IO[str] | None = None

    def _open_locked(self) -> IO[str]:
        if self._handle is None or self._handle.closed:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._handle = self.path.open("a", encoding="utf-8")
        return self._handle

    def _rotated(self, index: int) -> Path:
        return self.path.with_name(f"{self.path.name}.{index}")

    def _rotate_locked(self) -> None:
        """Close the active file and shift ``.1`` ... ``.N`` backups.

        The server tail reader already follows rotation/truncation, so the
        writer can bound disk usage without changing the wire contract.
        """
        if self._handle is not None and not self._handle.closed:
            self._handle.close()
        self._handle = None
        if self.backup_count == 0:
            self.path.unlink(missing_ok=True)
            return
        for index in range(self.backup_count - 1, 0, -1):
            src = self._rotated(index)
            if src.exists():
                src.replace(self._rotated(index + 1))
        if self.path.exists():
            self.path.replace(self._rotated(1))

    def append(self, event: Mapping[str, Any], *, durable: bool = False) -> None:
        """Append one event line; `ts` is stamped here when absent.

        ``durable=True`` fsyncs the line before returning. Live move frames stay
        flush-only (per-ply fsync would dominate game throughput); gate events
        that back a committed transaction use durable appends.
        """
        record = dict(event)
        record.setdefault("ts", time.time())
        line = json.dumps(record, sort_keys=True, default=str)
        with self._lock:
            handle = self._open_locked()
            if (
                self.max_bytes > 0
                and handle.tell() > 0
                and handle.tell() + len(line) + 1 > self.max_bytes
            ):
                self._rotate_locked()
                handle = self._open_locked()
            handle.write(line + "\n")
            handle.flush()
            if durable:
                os.fsync(handle.fileno())
        log.debug("[JOURNAL] %s: %s", self.path, record.get("kind"))

    def close(self) -> None:
        """Release the file handle (idempotent; appends after this reopen)."""
        with self._lock:
            if self._handle is not None and not self._handle.closed:
                self._handle.close()

    def read(self, limit: int | None = None) -> list[dict[str, Any]]:
        """Parse the journal; corrupt lines are skipped (reader-side helper)."""
        if not self.path.exists():
            return []
        events: list[dict[str, Any]] = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
            except ValueError:
                log.warning("[JOURNAL] skipping corrupt line in %s", self.path)
                continue
            if isinstance(data, dict):
                events.append(data)
        return events[-limit:] if limit is not None else events
