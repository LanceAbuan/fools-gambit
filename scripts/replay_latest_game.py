"""Live-board feeder for the Rust self-play path (WP-H flip companion).

Rust workers publish FINISHED games only, so the /watch page's per-move
journal stream goes quiet on the rust_workers backend. This script replays
the newest finished spool game onto the journal (data/train_log.jsonl,
kind="live") at a human pace, then follows new games as they land - so the
Watch page always shows a real, per-move self-play game.

Record shape mirrors the trainer's own live stream exactly:
  {"fen": <position AFTER the move>, "game": N, "kind": "live",
   "move": <uci>, "ply": i+1, "regime": ..., "run_id": ..., "ts": now}
plus source="feeder" so the trainer's journal slot-cursor scan can ignore
feeder-only slots, opening_fen (the spool game's starting position) so the
journal verifier can replay non-startpos openings, and one kind="game_end"
frame per game. A feeder_heartbeat sidecar beside the journal is refreshed
every poll/ply so the watchdog can distinguish an idle feeder from a hung one.

Usage:
  .venv/Scripts/python.exe scripts/replay_latest_game.py \
      --processed runs/scratch/night-v2-2026-12-09d/spool/inbox/processed \
      --journal data/train_log.jsonl --run-id night-v2-2026-12-09d --pacing 2
  --once  replay the newest finished game once and exit (smoke test)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

FEEDER_SOURCE = "feeder"
# Feeder events carry source="feeder" and consumers key slot identity by
# (run_id, source, game), so this range never collides with trainer slots
# even after the trainer's own game counter passes 1000.
GAME_SLOT_BASE = 1000
VALID_RESULTS = {"1-0", "0-1", "1/2-1/2"}
CURSOR_SUFFIX = ".feeder_cursor.json"
HEARTBEAT_SUFFIX = ".feeder_heartbeat.json"


def list_games(processed: Path) -> list[Path]:
    """Finished spool games, oldest-first; concurrent prune-safe."""
    entries: list[tuple[float, str, Path]] = []
    for path in processed.glob("*.jsonl"):
        try:
            mtime = path.stat().st_mtime
        except OSError:
            continue  # pruned/renamed between glob and stat
        entries.append((mtime, path.name, path))
    entries.sort(key=lambda item: (item[0], item[1]))
    return [path for _mtime, _name, path in entries]


def cursor_path_for(journal: Path) -> Path:
    return journal.with_name(journal.name + CURSOR_SUFFIX)


def heartbeat_path_for(journal: Path) -> Path:
    return journal.with_name(journal.name + HEARTBEAT_SUFFIX)


def write_heartbeat(
    path: Path,
    run_id: str,
    state: str,
    game_no: int | None = None,
    ply: int | None = None,
) -> None:
    """Atomically refresh the feeder liveness sidecar (best-effort)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    payload = {
        "run_id": run_id,
        "pid": os.getpid(),
        "state": state,
        "game": game_no,
        "ply": ply,
        "updated_at": time.time(),
    }
    try:
        with open(tmp, "w", encoding="utf-8") as handle:
            handle.write(json.dumps(payload))
            handle.flush()
        os.replace(tmp, path)
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass


def load_next_game(cursor_path: Path) -> int:
    """Next feeder slot from the persisted cursor (never reset to 1000)."""
    try:
        data = json.loads(cursor_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return GAME_SLOT_BASE
    if not isinstance(data, dict):
        return GAME_SLOT_BASE
    next_game = data.get("next_game")
    if (
        isinstance(next_game, int)
        and not isinstance(next_game, bool)
        and next_game >= GAME_SLOT_BASE
    ):
        return next_game
    return GAME_SLOT_BASE


def save_next_game(cursor_path: Path, run_id: str, next_game: int) -> None:
    cursor_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cursor_path.with_name(f"{cursor_path.name}.{os.getpid()}.tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as handle:
            json.dump(
                {
                    "run_id": run_id,
                    "next_game": int(next_game),
                    "updated_at": time.time(),
                },
                handle,
            )
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, cursor_path)
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass


def append_event(journal: Path, event: dict) -> None:
    """Append one whole journal line, closing the handle immediately.

    Holding the journal open across `--pacing` sleeps blocks the trainer's
    journal rotation on Windows; each event is flushed and closed on its own.
    """
    line = json.dumps(event) + "\n"
    with open(journal, "a", encoding="utf-8") as out:
        out.write(line)
        out.flush()


def run_uses_python_backend(run_json: Path) -> bool:
    """True unless run metadata explicitly selects the rust_workers backend."""
    if not run_json.is_file():
        return True
    try:
        data = json.loads(run_json.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return True  # unreadable metadata is fail-closed for manual launches
    if not isinstance(data, dict):
        return True
    profile = data.get("effective_profile")
    if not isinstance(profile, dict):
        return True
    return str(profile.get("selfplay_backend") or "") != "rust_workers"


def replay(path: Path, journal: Path, run_id: str, pacing: float, game_no: int) -> int:
    try:
        with open(path, encoding="utf-8") as fh:
            rec = json.loads(fh.readline())
        if not isinstance(rec, dict):
            raise ValueError(  # noqa: TRY004 - handled by the replay error path
                f"record must be a JSON object, got {type(rec).__name__}"
            )
        fens = rec.get("fens")
        ucis = rec.get("ucis")
        if (
            not isinstance(fens, list)
            or not isinstance(ucis, list)
            or not fens
            or len(fens) != len(ucis)
            or not all(isinstance(fen, str) and fen for fen in fens)
            or not all(isinstance(uci, str) and uci for uci in ucis)
        ):
            raise ValueError("bad fens/ucis")
    except (OSError, ValueError, TypeError) as exc:
        print(f"[replay] skip {path.name}: {exc}", flush=True)
        return game_no

    result = str(rec.get("result") or "1/2-1/2")
    if result not in VALID_RESULTS:
        result = "1/2-1/2"
    opening_fen = rec.get("opening_fen")
    if not isinstance(opening_fen, str) or not opening_fen:
        opening_fen = None

    print(
        f"[replay] game {game_no}: {path.name} - {len(fens)} plies, "
        f"result {rec.get('result')} ({rec.get('termination')}), "
        f"weights v{rec.get('weight_version')}",
        flush=True,
    )
    # Reserve the slot before emitting any live frame so a feeder restart
    # cannot reuse it; a crash mid-game leaves a gap instead of duplicates.
    save_next_game(cursor_path_for(journal), run_id, game_no + 1)
    heartbeat = heartbeat_path_for(journal)
    for i, (fen, uci) in enumerate(zip(fens, ucis)):
        append_event(
            journal,
            {
                "fen": fen,
                "game": game_no,
                "kind": "live",
                "move": uci,
                "opening_fen": opening_fen,
                "ply": i + 1,
                "regime": "scratch",
                "run_id": run_id,
                "source": FEEDER_SOURCE,
                "ts": time.time(),
            },
        )
        write_heartbeat(heartbeat, run_id, "replaying", game_no, i + 1)
        if pacing > 0:
            time.sleep(pacing)
    append_event(
        journal,
        {
            "kind": "game_end",
            "opening_fen": opening_fen,
            "run_id": run_id,
            "regime": "scratch",
            "game": game_no,
            "result": result,
            "plies": len(fens),
            "source": FEEDER_SOURCE,
            "ts": time.time(),
        },
    )
    write_heartbeat(heartbeat, run_id, "game_end", game_no, len(fens))
    return game_no + 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Replay newest rust self-play game onto the journal")
    parser.add_argument("--processed", default="runs/scratch/night-v2-2026-12-09d/spool/inbox/processed")
    parser.add_argument("--journal", default="data/train_log.jsonl")
    parser.add_argument("--run-id", default="night-v2-2026-12-09d")
    parser.add_argument("--pacing", type=float, default=2.0, help="seconds per ply")
    parser.add_argument("--poll", type=float, default=5.0, help="seconds between spool checks")
    parser.add_argument("--once", action="store_true", help="replay newest finished game once, then exit")
    args = parser.parse_args()

    processed = Path(args.processed)
    journal = Path(args.journal)
    run_json = processed.resolve().parent.parent.parent / "run.json"
    if run_uses_python_backend(run_json):
        print(
            f"{run_json} does not select the rust_workers backend "
            "(missing/mismatched effective_profile.selfplay_backend); "
            "the Rust feeder is not used",
            file=sys.stderr,
        )
        return 1
    if not processed.is_dir():
        print(f"[replay] processed dir missing: {processed}", file=sys.stderr)
        return 1

    seen: set[str] = set()
    game_no = load_next_game(cursor_path_for(journal))
    replayed_any = False
    heartbeat = heartbeat_path_for(journal)
    # Startup: skip the backlog, start from the newest finished game.
    backlog = list_games(processed)
    if backlog:
        seen.update(g.name for g in backlog[:-1])
    while True:
        write_heartbeat(heartbeat, args.run_id, "polling", game_no)
        games = list_games(processed)
        fresh = [g for g in games if g.name not in seen]
        if fresh:
            for game in fresh:
                seen.add(game.name)
                previous_game_no = game_no
                game_no = replay(game, journal, args.run_id, args.pacing, game_no)
                if game_no != previous_game_no:
                    replayed_any = True
                    if args.once:
                        return 0
            if args.once and not replayed_any:
                print("[replay] no replayable finished games in the spool yet", file=sys.stderr)
                return 1
        elif args.once and not replayed_any:
            print("[replay] no finished games in the spool yet", file=sys.stderr)
            return 1
        time.sleep(args.poll)


if __name__ == "__main__":
    raise SystemExit(main())
