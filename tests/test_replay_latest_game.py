"""Tests for the rust-selfplay live-board feeder (scripts/replay_latest_game.py)."""
from __future__ import annotations

import importlib.util
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "replay_latest_game.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("replay_latest_game_under_test", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_game(path: pathlib.Path, *, result: str = "1-0", plies: int = 2) -> None:
    record = {
        "fens": [f"fen-{i}" for i in range(plies)],
        "ucis": [f"move-{i}" for i in range(plies)],
        "result": result,
        "termination": "game-over",
        "weight_version": 4,
    }
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")


def test_replay_emits_live_and_game_end_with_persistent_cursor(tmp_path):
    module = _load_module()
    processed = tmp_path / "processed"
    processed.mkdir()
    game = processed / "game-w0-4-abc.jsonl"
    _write_game(game, plies=2)
    journal = tmp_path / "train_log.jsonl"
    cursor = module.cursor_path_for(journal)
    assert module.load_next_game(cursor) == 1000

    next_no = module.replay(game, journal, "run-x", 0.0, module.load_next_game(cursor))
    assert next_no == 1001
    assert module.load_next_game(cursor) == 1001

    events = [json.loads(line) for line in journal.read_text(encoding="utf-8").splitlines()]
    assert [event["kind"] for event in events] == ["live", "live", "game_end"]
    assert {event["game"] for event in events} == {1000}
    assert {event["source"] for event in events} == {"feeder"}
    end = events[-1]
    assert end["result"] == "1-0"
    assert end["plies"] == 2
    assert end["run_id"] == "run-x"

    # A restarted feeder resumes from the cursor instead of resetting to 1000.
    assert module.replay(game, journal, "run-x", 0.0, next_no) == 1002
    events = [json.loads(line) for line in journal.read_text(encoding="utf-8").splitlines()]
    assert {event["game"] for event in events} == {1000, 1001}


def test_replay_closes_journal_between_lines_so_rotation_succeeds(tmp_path, monkeypatch):
    module = _load_module()
    processed = tmp_path / "processed"
    processed.mkdir()
    game = processed / "game-w0-4-abc.jsonl"
    _write_game(game, plies=2)
    journal = tmp_path / "train_log.jsonl"
    rotated = tmp_path / "rotated.jsonl"
    sleeps: list[float] = []
    rotated_once = False

    def fake_sleep(seconds: float) -> None:
        nonlocal rotated_once
        sleeps.append(seconds)
        if not rotated_once and journal.exists():
            journal.replace(rotated)
            rotated_once = True

    monkeypatch.setattr(module.time, "sleep", fake_sleep)
    assert module.replay(game, journal, "run-x", 1.0, 1000) == 1001
    assert len(sleeps) == 2
    old_events = [
        json.loads(line) for line in rotated.read_text(encoding="utf-8").splitlines()
    ]
    new_events = [
        json.loads(line) for line in journal.read_text(encoding="utf-8").splitlines()
    ]
    assert [event["kind"] for event in old_events] == ["live"]
    assert [event["ply"] for event in old_events] == [1]
    assert [event["kind"] for event in new_events] == ["live", "game_end"]
    assert {event["game"] for event in old_events + new_events} == {1000}


def test_list_games_skips_file_pruned_between_glob_and_stat(tmp_path, monkeypatch):
    module = _load_module()
    processed = tmp_path / "processed"
    processed.mkdir()
    (processed / "good.jsonl").write_text("{}\n", encoding="utf-8")
    (processed / "bad.jsonl").write_text("{}\n", encoding="utf-8")
    real_stat = pathlib.Path.stat

    def flaky_stat(self, *args, **kwargs):
        if self.name == "bad.jsonl":
            raise FileNotFoundError(str(self))
        return real_stat(self, *args, **kwargs)

    monkeypatch.setattr(pathlib.Path, "stat", flaky_stat)
    assert [path.name for path in module.list_games(processed)] == ["good.jsonl"]


def test_cursor_corrupt_falls_back_to_base(tmp_path):
    module = _load_module()
    cursor = tmp_path / "cursor.json"
    cursor.write_text("not-json", encoding="utf-8")
    assert module.load_next_game(cursor) == 1000


def test_replay_skips_non_object_and_non_string_payloads(tmp_path):
    module = _load_module()
    processed = tmp_path / "processed"
    processed.mkdir()
    payloads = [
        "[]\n",
        "42\n",
        '"word"\n',
        json.dumps({"fens": "not-a-list", "ucis": ["e2e4"]}) + "\n",
        json.dumps({"fens": [1], "ucis": [2]}) + "\n",
        json.dumps({"fens": ["x"], "ucis": ["e2e4", "e7e5"]}) + "\n",
        json.dumps({"fens": ["x", ""], "ucis": ["e2e4", "e7e5"]}) + "\n",
    ]
    for index, payload in enumerate(payloads):
        game = processed / f"game-bad-{index}.jsonl"
        game.write_text(payload, encoding="utf-8")
        journal = tmp_path / f"journal-{index}.jsonl"
        cursor = module.cursor_path_for(journal)
        assert module.replay(game, journal, "run-x", 0.0, 1000) == 1000
        assert not journal.exists()
        assert module.load_next_game(cursor) == 1000


def test_once_returns_nonzero_when_only_newest_game_is_malformed(tmp_path, monkeypatch):
    module = _load_module()
    run_root = tmp_path / "runs" / "scratch" / "run-x"
    processed = run_root / "spool" / "inbox" / "processed"
    processed.mkdir(parents=True)
    (run_root / "run.json").write_text(
        json.dumps({"effective_profile": {"selfplay_backend": "rust_workers"}}),
        encoding="utf-8",
    )
    (processed / "game-w0-1-bad.jsonl").write_text("[]\n", encoding="utf-8")
    journal = tmp_path / "train_log.jsonl"
    monkeypatch.setattr(
        module.sys,
        "argv",
        [
            "replay_latest_game.py",
            "--processed",
            str(processed),
            "--journal",
            str(journal),
            "--run-id",
            "run-x",
            "--pacing",
            "0",
            "--poll",
            "0",
            "--once",
        ],
    )
    assert module.main() == 1
    assert not journal.exists()
