"""Validate FS-6b live-stream events in a train_log.jsonl journal.

Diagnostic CLI (prints, like bench_train.py): parses every line, checks the
``live``/``game_end`` key contracts, replays each streamed game move-by-move
from its recorded opening FEN (startpos when absent; feeder slots without an
opening FEN are verified by FEN chaining instead of false-failing against
startpos), asserts per-run/per-source game-slot uniqueness, and reports the
observed live-event rate.

Usage:
    python scripts/verify_journal_stream.py [path/to/train_log.jsonl]

Defaults to ``data/train_log.jsonl``. Exit code 1 on any contract violation.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import chess

LIVE_KEYS = {"kind", "run_id", "regime", "game", "ply", "move", "fen", "ts"}
END_KEYS = {"kind", "run_id", "regime", "game", "result", "plies", "ts"}
VALID_RESULTS = {"1-0", "0-1", "1/2-1/2"}


def _is_int(value: object) -> bool:
    """True for JSON integers; rejects bool (a subclass of int)."""
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: object) -> bool:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError, OverflowError):
        return False


def _live_contract_errors(event: dict) -> list[str]:
    errors: list[str] = []
    if not isinstance(event.get("run_id"), str):
        errors.append("run_id must be a string")
    if not isinstance(event.get("regime"), str):
        errors.append("regime must be a string")
    if not _is_int(event.get("game")):
        errors.append("game must be an int (not bool)")
    ply = event.get("ply")
    if not _is_int(ply) or ply < 1:
        errors.append("ply must be a positive int (not bool)")
    move = event.get("move")
    if not isinstance(move, str) or not move:
        errors.append("move must be a non-empty string")
    fen = event.get("fen")
    if not isinstance(fen, str) or not fen:
        errors.append("fen must be a non-empty string")
    if not _is_number(event.get("ts")):
        errors.append("ts must be a finite number")
    return errors


def _end_contract_errors(event: dict) -> list[str]:
    errors: list[str] = []
    if not isinstance(event.get("run_id"), str):
        errors.append("run_id must be a string")
    if not isinstance(event.get("regime"), str):
        errors.append("regime must be a string")
    if not _is_int(event.get("game")):
        errors.append("game must be an int (not bool)")
    if not isinstance(event.get("result"), str):
        errors.append("result must be a string")
    plies = event.get("plies")
    if not _is_int(plies) or plies < 0:
        errors.append("plies must be a non-negative int (not bool)")
    if not _is_number(event.get("ts")):
        errors.append("ts must be a finite number")
    return errors


def _ply_sort_key(event: dict) -> tuple:
    ply = event.get("ply")
    if isinstance(ply, int) and not isinstance(ply, bool):
        return (0, ply)
    return (1, str(ply))


def verify(path: Path) -> int:
    """Print a contract report for `path`; return a process exit code."""
    lines = path.read_text(encoding="utf-8").splitlines()
    failures: list[str] = []
    events: list[dict] = []
    for line_no, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError as exc:
            failures.append(f"line {line_no}: invalid JSON ({exc})")
            continue
        if not isinstance(event, dict):
            failures.append(
                f"line {line_no}: event must be a JSON object, got {type(event).__name__}"
            )
            continue
        if not isinstance(event.get("kind"), str) or not event["kind"]:
            failures.append(f"line {line_no}: event missing string kind")
            continue
        events.append(event)

    kinds: dict[str, int] = {}
    for event in events:
        kinds[event["kind"]] = kinds.get(event["kind"], 0) + 1
    print(f"{path}: {len(events)} events, kinds={kinds}")

    raw_live = [e for e in events if e["kind"] == "live"]
    raw_ends = [e for e in events if e["kind"] == "game_end"]
    live: list[dict] = []
    for event in raw_live:
        missing = LIVE_KEYS - set(event)
        if missing:
            failures.append(f"live event missing keys {sorted(missing)}")
            continue
        problems = _live_contract_errors(event)
        if problems:
            failures.extend(f"live event invalid field: {problem}" for problem in problems)
            continue
        live.append(event)
    ends: list[dict] = []
    for event in raw_ends:
        missing = END_KEYS - set(event)
        if missing:
            failures.append(f"game_end event missing keys {sorted(missing)}")
            continue
        problems = _end_contract_errors(event)
        if problems:
            failures.extend(
                f"game_end event invalid field: {problem}" for problem in problems
            )
            continue
        result = event["result"]
        plies = event["plies"]
        if result == "*":
            # Failed games close their UI slot with GameStream.end("*", 0).
            # Accept that sentinel only when it really is an aborted slot.
            if plies != 0:
                failures.append(
                    f"game_end aborted result '*' requires plies==0, got {plies!r}"
                )
        elif result not in VALID_RESULTS:
            failures.append(f"game_end bad result {result!r}")
        ends.append(event)

    def slot_key(event: dict) -> tuple[str, str, object]:
        game = event.get("game")
        if isinstance(game, (dict, list)):
            game = repr(game)
        return (
            str(event.get("run_id", "")),
            str(event.get("source") or "trainer"),
            game,
        )

    end_slots = [slot_key(e) for e in ends]
    if len(end_slots) != len(set(end_slots)):
        failures.append(f"duplicate game_end slots: {sorted(end_slots, key=str)}")

    for run_id, source, slot in sorted(
        {slot_key(e) for e in live + ends}, key=lambda k: (k[0], k[1], str(k[2]))
    ):
        label = f"run {run_id or '?'} source {source} slot {slot}"
        game_events = sorted(
            (e for e in live if slot_key(e) == (run_id, source, slot)),
            key=_ply_sort_key,
        )
        end = next((e for e in ends if slot_key(e) == (run_id, source, slot)), None)
        if (
            end is not None
            and end.get("result") == "*"
            and end.get("plies") == 0
        ):
            # Aborted/failed slot: no replayable game, skip count/replay checks.
            continue
        opening_fen = next(
            (e["opening_fen"] for e in game_events if isinstance(e.get("opening_fen"), str) and e["opening_fen"]),
            None,
        )
        if opening_fen is None and end is not None and isinstance(end.get("opening_fen"), str):
            opening_fen = end["opening_fen"] or None

        board: chess.Board | None
        chain_from_fen = opening_fen is None and source == "feeder"
        if chain_from_fen:
            # Feeder games may start from sampled openings and older feeder
            # frames omitted opening_fen; verify move/FEN continuity from the
            # previously recorded position instead of assuming startpos.
            board = None
        else:
            try:
                board = chess.Board(opening_fen) if opening_fen else chess.Board()
            except (ValueError, TypeError, KeyError, AssertionError):
                failures.append(f"{label}: invalid opening_fen {opening_fen!r}")
                continue

        try:
            for expected_ply, event in enumerate(game_events, start=1):
                if event.get("ply") != expected_ply:
                    failures.append(f"{label}: ply {event.get('ply')} out of sequence")
                    break
                if chain_from_fen:
                    try:
                        event_board = chess.Board(event.get("fen"))
                    except (ValueError, TypeError, KeyError, AssertionError):
                        failures.append(f"{label} ply {event.get('ply')}: invalid FEN")
                        break
                    if board is None:
                        board = event_board
                    else:
                        try:
                            board.push_uci(event.get("move"))
                        except (ValueError, TypeError, KeyError, AssertionError):
                            failures.append(
                                f"{label} ply {event.get('ply')}: illegal uci {event.get('move')!r}"
                            )
                            break
                        if board.fen() != event.get("fen"):
                            failures.append(f"{label} ply {event.get('ply')}: FEN mismatch")
                            break
                else:
                    assert board is not None
                    try:
                        board.push_uci(event.get("move"))
                    except (ValueError, TypeError, KeyError, AssertionError):
                        failures.append(
                            f"{label} ply {event.get('ply')}: illegal uci {event.get('move')!r}"
                        )
                        break
                    if board.fen() != event.get("fen"):
                        failures.append(f"{label} ply {event.get('ply')}: FEN mismatch")
                        break
            else:
                if end is not None and len(game_events) != end.get("plies"):
                    failures.append(
                        f"{label}: {len(game_events)} live events != plies {end.get('plies')}"
                    )
        except (KeyError, TypeError, ValueError, AssertionError) as exc:
            failures.append(f"{label}: malformed field ({exc})")

    numeric_ts = [
        e["ts"]
        for e in live
        if isinstance(e.get("ts"), (int, float)) and not isinstance(e.get("ts"), bool)
    ]
    span = max(numeric_ts, default=0.0) - min(numeric_ts, default=0.0)
    rate = len(live) / span if span > 0 else 0.0
    print(
        f"live={len(live)} game_end={len(ends)} | "
        f"rate {rate:.1f} live events/sec over a {span:.2f}s collection window"
    )

    if failures:
        for failure in failures[:20]:
            print(f"FAIL: {failure}")
        return 1
    print("OK: every streamed game replays exactly; contracts hold")
    return 0


def main() -> None:
    journal_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/train_log.jsonl")
    if not journal_path.exists():
        print(f"journal not found: {journal_path}")
        raise SystemExit(2)
    raise SystemExit(verify(journal_path))


if __name__ == "__main__":
    main()
