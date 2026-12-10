"""Small, stdlib-only, append-only JSONL event contracts for training runs."""

from __future__ import annotations

import json
import logging
import math
import os
import time
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self

EVENT_SCHEMA_VERSION = "1"
log = logging.getLogger(__name__)
_FIELD_NAMES = ("schema_version", "run_id", "seq", "kind", "ts", "payload")
_FIELDS = frozenset(_FIELD_NAMES)


class EventValidationError(ValueError):
    """Raised when an event violates the persisted contract."""


class EventLogError(ValueError):
    """A malformed JSONL record, annotated with its 1-based line number."""

    def __init__(self, path: str | os.PathLike[str], line_number: int, detail: str):
        self.path = os.fspath(path)
        self.line_number = line_number
        self.lineno = line_number
        self.detail = detail
        super().__init__(f"{self.path}: line {line_number}: {detail}")


def _require_text(name: str, value: object) -> None:
    if not isinstance(value, str) or not value.strip():
        raise EventValidationError(f"{name} must be a non-empty string")


@dataclass(frozen=True, slots=True)
class EventRecord:
    """Validated event envelope persisted as one JSON object per line."""

    schema_version: str
    run_id: str
    seq: int
    kind: str
    ts: int | float
    payload: Any

    def __post_init__(self) -> None:
        _require_text("schema_version", self.schema_version)
        _require_text("run_id", self.run_id)
        _require_text("kind", self.kind)
        if isinstance(self.seq, bool) or not isinstance(self.seq, int) or self.seq <= 0:
            raise EventValidationError("seq must be a positive integer")
        if isinstance(self.ts, bool) or not isinstance(self.ts, (int, float)):
            raise EventValidationError("ts must be a finite number")
        try:
            valid_ts = math.isfinite(self.ts)
        except (OverflowError, TypeError):
            valid_ts = False
        if not valid_ts:
            raise EventValidationError("ts must be a finite number")
        try:
            serialized = json.dumps(
                self.payload, allow_nan=False, separators=(",", ":")
            )
        except (TypeError, ValueError, OverflowError, RecursionError) as exc:
            raise EventValidationError(f"payload is not JSON-serializable: {exc}") from exc
        # Store the JSON-normalized payload: the in-memory record must equal
        # what a reader gets back (tuples become lists, int keys become
        # strings), and it must be detached from caller mutation so replay
        # cannot diverge from crash recovery.
        object.__setattr__(self, "payload", json.loads(serialized))

    def to_dict(self) -> dict[str, Any]:
        """Return the JSON-object representation of this record."""

        return {name: getattr(self, name) for name in _FIELD_NAMES}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Self:
        """Build a record from a mapping, rejecting unknown or missing fields."""

        if not isinstance(data, Mapping):
            raise EventValidationError("event must be a JSON object")
        keys = set(data)
        unknown = keys - _FIELDS
        if unknown:
            names = ", ".join(sorted(repr(key) for key in unknown))
            raise EventValidationError(f"unknown field(s): {names}")
        missing = _FIELDS - keys
        if missing:
            raise EventValidationError(f"missing field(s): {', '.join(sorted(missing))}")
        return cls(**{name: data[name] for name in _FIELD_NAMES})


def read_events(path: str | os.PathLike[str]) -> Iterator[EventRecord]:
    """Yield validated records, raising EventLogError with line numbers."""

    path = Path(path)
    if not path.exists():
        return
    with path.open("rb") as handle:
        for line_number, raw in enumerate(handle, start=1):
            try:
                data = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
                raise EventLogError(path, line_number, f"malformed JSON: {exc}") from exc
            if not isinstance(data, dict):
                raise EventLogError(path, line_number, "schema error: event must be a JSON object")
            try:
                yield EventRecord.from_dict(data)
            except EventValidationError as exc:
                raise EventLogError(path, line_number, f"schema error: {exc}") from exc


class EventLog:
    """Append-only JSONL log that assigns 1-based sequence numbers."""

    def __init__(
        self,
        path: str | os.PathLike[str],
        run_id: str,
        clock: Callable[[], int | float] | None = None,
        *,
        schema_version: str = EVENT_SCHEMA_VERSION,
    ) -> None:
        _require_text("run_id", run_id)
        _require_text("schema_version", schema_version)
        if clock is not None and not callable(clock):
            raise TypeError("clock must be callable")
        self.path = Path(path)
        self.run_id = run_id
        self.schema_version = schema_version
        self._clock = clock if clock is not None else time.time
        self._next_seq = 1
        self._needs_newline = False

        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists() and self.path.stat().st_size:
            self._recover_partial_tail()
            existing = list(read_events(self.path))
            foreign = next(
                (event for event in existing if event.run_id != self.run_id), None
            )
            if foreign is not None:
                raise EventValidationError(
                    f"event log {self.path} belongs to run {foreign.run_id!r}, "
                    f"not {self.run_id!r}"
                )
            self._next_seq = max((event.seq for event in existing), default=0) + 1
            with self.path.open("rb") as handle:
                handle.seek(-1, os.SEEK_END)
                self._needs_newline = handle.read(1) != b"\n"
        self._file = self.path.open("ab", buffering=0)

    def _recover_partial_tail(self) -> None:
        """Truncate a torn final record left by a crash mid-append.

        Complete records always end with a newline, so a non-newline tail
        is an incomplete write. Truncating to the last newline restores a
        readable log; a malformed line that *does* end with a newline is
        real corruption and is left for ``read_events`` to reject.
        """

        with self.path.open("rb") as handle:
            data = handle.read()
        if data.endswith(b"\n"):
            return
        keep = data.rfind(b"\n") + 1
        log.warning(
            "truncating torn event tail in %s (%d bytes)",
            self.path,
            len(data) - keep,
        )
        with self.path.open("r+b") as handle:
            handle.truncate(keep)
            handle.flush()
            os.fsync(handle.fileno())

    def _write_durable(self, data: bytes) -> None:
        self._file.seek(0, os.SEEK_END)
        original_size = self._file.tell()
        try:
            remaining = memoryview(data)
            while remaining:
                written = self._file.write(remaining)
                if written is None or written <= 0:
                    raise OSError("short write while appending event")
                remaining = remaining[written:]
            self._file.flush()
            os.fsync(self._file.fileno())
        except BaseException:
            try:
                self._file.truncate(original_size)
                self._file.flush()
                os.fsync(self._file.fileno())
            except OSError:
                pass
            raise

    def append(self, kind: str, payload: Any) -> EventRecord:
        """Validate and durably append one event, returning its record."""

        if self._file.closed:
            raise ValueError("event log is closed")
        record = EventRecord(
            schema_version=self.schema_version,
            run_id=self.run_id,
            seq=self._next_seq,
            kind=kind,
            ts=self._clock(),
            payload=payload,
        )
        data = (json.dumps(record.to_dict(), allow_nan=False, separators=(",", ":")) + "\n").encode()
        self._write_durable(b"\n" + data if self._needs_newline else data)
        self._next_seq += 1
        self._needs_newline = False
        return record

    def close(self) -> None:
        """Close the underlying file; repeated calls are harmless."""

        self._file.close()

    def __enter__(self) -> Self:
        if self._file.closed:
            raise ValueError("event log is closed")
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        self.close()
