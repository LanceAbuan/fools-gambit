"""CPU-only tests for the append-only training event contract."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

_MODULE_PATH = Path(__file__).resolve().parents[1] / "training" / "engine" / "events.py"
_SPEC = importlib.util.spec_from_file_location("_engine_events_contract", _MODULE_PATH)
assert _SPEC is not None and _SPEC.loader is not None
events = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = events
_SPEC.loader.exec_module(events)

EventLog = events.EventLog
EventLogError = events.EventLogError
EventRecord = events.EventRecord
EventValidationError = events.EventValidationError
read_events = events.read_events


def make_record(**overrides):
    values = {
        "schema_version": events.EVENT_SCHEMA_VERSION,
        "run_id": "run-test",
        "seq": 1,
        "kind": "test",
        "ts": 123.5,
        "payload": {"ok": True},
    }
    values.update(overrides)
    return EventRecord(**values)


def test_append_read_round_trip(tmp_path):
    path = tmp_path / "events.jsonl"
    with EventLog(path, "run-1", clock=lambda: 12.5) as log:
        first = log.append("started", {"message": "hello", "attempt": 1})
        second = log.append("move", {"uci": "e2e4"})

    assert first.seq == 1
    assert second.seq == 2
    assert first.ts == second.ts == 12.5
    assert list(read_events(path)) == [first, second]

    lines = path.read_text(encoding="utf-8").splitlines()
    assert [json.loads(line) for line in lines] == [first.to_dict(), second.to_dict()]


def test_seq_is_monotonic_across_reopen(tmp_path):
    path = tmp_path / "events.jsonl"
    with EventLog(path, "run-1") as log:
        first = log.append("one", {})
        second = log.append("two", {})

    with EventLog(path, "run-1") as log:
        third = log.append("three", {})

    assert [first.seq, second.seq, third.seq] == [1, 2, 3]
    assert [event.seq for event in read_events(path)] == [1, 2, 3]


def test_injected_clock_supplies_each_timestamp(tmp_path):
    ticks = iter([100.0, 100.25, 101.5])
    with EventLog(tmp_path / "events.jsonl", "run-clock", clock=lambda: next(ticks)) as log:
        records = [log.append("tick", {"n": n}) for n in range(3)]

    assert [record.ts for record in records] == [100.0, 100.25, 101.5]


def test_reopen_appends_without_replacing_existing_events(tmp_path):
    path = tmp_path / "events.jsonl"
    with EventLog(path, "run-1", clock=lambda: 1.0) as log:
        first = log.append("first", {"value": 1})
    with EventLog(path, "run-1", clock=lambda: 2.0) as log:
        second = log.append("second", {"value": 2})

    records = list(read_events(path))
    assert records == [first, second]
    assert [record.kind for record in records] == ["first", "second"]
    assert path.read_text(encoding="utf-8").count("\n") == 2


def test_malformed_json_error_reports_line_number(tmp_path):
    path = tmp_path / "events.jsonl"
    good = json.dumps(make_record().to_dict())
    path.write_text(f"{good}\n{{not valid json}}\n", encoding="utf-8")

    with pytest.raises(EventLogError) as caught:
        list(read_events(path))

    assert caught.value.line_number == 2
    assert "line 2" in str(caught.value)


def test_schema_error_reports_line_number(tmp_path):
    path = tmp_path / "events.jsonl"
    good = json.dumps(make_record().to_dict())
    unknown = json.dumps(make_record().to_dict() | {"extra": True})
    path.write_text(f"{good}\n{unknown}\n", encoding="utf-8")

    with pytest.raises(EventLogError) as caught:
        list(read_events(path))

    assert caught.value.line_number == 2
    assert "unknown field" in str(caught.value)


def test_from_dict_rejects_unknown_fields():
    data = make_record().to_dict()
    data["unexpected"] = "value"

    with pytest.raises(EventValidationError, match="unknown field"):
        EventRecord.from_dict(data)


def test_non_serializable_payload_is_rejected_without_a_partial_write(tmp_path):
    path = tmp_path / "events.jsonl"
    with EventLog(path, "run-1") as log:
        with pytest.raises(EventValidationError, match="JSON-serializable"):
            log.append("bad", {"value": object()})
        record = log.append("good", {"value": 1})

    assert record.seq == 1
    assert path.read_text(encoding="utf-8").count("\n") == 1
    assert list(read_events(path)) == [record]


def test_event_record_rejects_non_finite_timestamp():
    with pytest.raises(EventValidationError, match="finite"):
        make_record(ts=float("nan")
)

def test_payload_is_json_normalized_on_append(tmp_path):
    path = tmp_path / "events.jsonl"
    payload = {"tuple": (1, 2), 3: "int-key", "items": [1]}
    with EventLog(path, "run-1") as log:
        record = log.append("x", payload)

    # In-memory record equals the persisted representation and is detached
    # from caller mutation.
    assert record.payload == {"tuple": [1, 2], "3": "int-key", "items": [1]}
    assert list(read_events(path)) == [record]
    payload["items"].append(2)
    assert record.payload["items"] == [1]


def test_reopen_rejects_foreign_run_id(tmp_path):
    path = tmp_path / "events.jsonl"
    with EventLog(path, "run-A") as log:
        log.append("x", {})

    with pytest.raises(EventValidationError, match="run-A"):
        EventLog(path, "run-B")


def test_reopen_truncates_torn_tail(tmp_path):
    path = tmp_path / "events.jsonl"
    with EventLog(path, "run-1") as log:
        log.append("one", {"a": 1})
    with path.open("ab") as handle:
        handle.write(b'{"schema_version": "1", "run_id": "run-1", "seq": 2')

    with EventLog(path, "run-1") as log:
        record = log.append("two", {})

    assert record.seq == 2
    assert [event.kind for event in read_events(path)] == ["one", "two"]


def test_reopen_keeps_malformed_complete_line_for_read_events_to_reject(tmp_path):
    path = tmp_path / "events.jsonl"
    good = json.dumps(make_record().to_dict())
    path.write_text(f"{good}\n{{not valid json}}\n", encoding="utf-8")

    # The bad line ends with a newline, so it is real corruption, not a
    # torn tail: EventLog must not silently drop it.
    with pytest.raises(EventLogError):
        EventLog(path, "run-test")
