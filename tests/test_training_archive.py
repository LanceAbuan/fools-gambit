"""Public training-game archive: write, replay API, and privacy boundary."""
from __future__ import annotations

import sqlite3
from types import SimpleNamespace

from fastapi.testclient import TestClient

from server import config, db, engine
from server.main import create_app
from server.persistence import DEFAULT_INITIAL_FEN
from training.archive import archive_game, build_archive_pgn, replay_moves
from training.ladder import MatchGameRecord
from training.model import ModelConfig
from training.pipeline import TrainingProfile, _archive_gate_game, _archive_selfplay_games


def test_replay_moves_and_pgn_round_trip() -> None:
    sans = ["f3", "e5", "g4", "Qh4#"]
    rows, final = replay_moves(sans)
    assert [row[0] for row in rows] == sans
    assert rows[-1][1] == "d8h4"
    assert final.is_checkmate()

    pgn = build_archive_pgn(
        sans,
        result="0-1",
        white="candidate",
        black="champion",
        event="test",
    )
    assert '[Result "0-1"]' in pgn
    assert "Qh4#" in pgn


def test_archive_game_writes_public_replay(tmp_path, monkeypatch) -> None:
    db_path = tmp_path / "archive.db"
    monkeypatch.setattr(config, "DB_PATH", db_path)
    db.reset_for_tests()

    archive_game(
        db_path=db_path,
        game_id="champion-test-1",
        kind="champion",
        sans=["f3", "e5", "g4", "Qh4#"],
        result="0-1",
        termination="game-over",
        white="candidate",
        black="champion",
        opponent="champion",
        strength="champion-gate",
        model_id="candidate",
        event="test gate",
    )

    replay = db.public_game_replay("champion-test-1")
    assert replay is not None
    assert replay["kind"] == "champion"
    assert replay["result"] == "0-1"
    assert replay["initial_fen"] == DEFAULT_INITIAL_FEN
    assert [move["san"] for move in replay["moves"]] == ["f3", "e5", "g4", "Qh4#"]
    assert replay["moves"][-1]["uci"] == "d8h4"


def test_replay_api_is_public_for_training_but_not_play(tmp_path, monkeypatch) -> None:
    db_path = tmp_path / "archive-api.db"
    monkeypatch.setattr(config, "DB_PATH", db_path)
    db.reset_for_tests()
    engine.reset_for_tests()

    archive_game(
        db_path=db_path,
        game_id="champion-api-1",
        kind="champion",
        sans=["e4", "e5"],
        result="1/2-1/2",
        termination="max-plies",
        white="candidate",
        black="champion",
        opponent="champion",
        strength="champion-gate",
        model_id="candidate",
        event="test gate",
    )
    archive_game(
        db_path=db_path,
        game_id="private-play-1",
        kind="play",
        sans=["e4"],
        result="*",
        termination="active",
        white="human",
        black="fool",
        opponent="fool",
        strength="curious",
        model_id=None,
        event="private",
    )

    with TestClient(create_app()) as client:
        rows = client.get("/api/games", params={"kind": "champion"}).json()["games"]
        assert [row["game_id"] for row in rows] == ["champion-api-1"]

        replay = client.get("/api/games/champion-api-1/replay")
        assert replay.status_code == 200
        assert replay.json()["moves"][0]["san"] == "e4"

        assert client.get("/api/games/private-play-1/replay").status_code == 404
        assert client.get("/api/games/missing/replay").status_code == 404


def test_archive_write_upgrades_legacy_games_table(tmp_path) -> None:
    db_path = tmp_path / "legacy.db"
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(
            "CREATE TABLE games ("
            " id TEXT PRIMARY KEY, kind TEXT NOT NULL,"
            " created_at TEXT NOT NULL, updated_at TEXT NOT NULL,"
            " orientation TEXT NOT NULL, opponent TEXT NOT NULL DEFAULT 'fool',"
            " strength TEXT NOT NULL DEFAULT 'curious', status TEXT NOT NULL,"
            " winner TEXT, reason TEXT, pgn TEXT, play_token_hash TEXT, model_id TEXT)"
        )
        conn.commit()
    finally:
        conn.close()

    archive_game(
        db_path=db_path,
        game_id="legacy-1",
        kind="selfplay",
        sans=["e4"],
        result="1/2-1/2",
        termination="max-plies",
        white="a",
        black="b",
        opponent="self",
        strength="self-play",
        model_id="run-a",
        event="legacy",
    )

    conn = sqlite3.connect(db_path)
    try:
        columns = {row[1] for row in conn.execute("PRAGMA table_info(games)")}
        assert "initial_fen" in columns
        row = conn.execute(
            "SELECT initial_fen FROM games WHERE id = 'legacy-1'"
        ).fetchone()
        assert row is not None and row[0] == DEFAULT_INITIAL_FEN
    finally:
        conn.close()


def test_training_archive_policy_and_gate_records(tmp_path) -> None:
    profile = TrainingProfile(
        name="archive-test",
        model=ModelConfig(),
        archive_games=True,
        archive_decisive_only=True,
    )
    games = [
        SimpleNamespace(result="1-0", moves=["f3", "e5", "g4", "Qh4#"], ply_count=4),
        SimpleNamespace(result="1/2-1/2", moves=["e4", "e5"], ply_count=2),
    ]
    _archive_selfplay_games(
        profile,
        data_dir=tmp_path,
        run_id="run-a",
        games=games,
        game_offset=10,
    )
    _archive_gate_game(
        profile,
        data_dir=tmp_path,
        run_id="run-a",
        iteration=3,
        record=MatchGameRecord(
            result="0-1",
            candidate_color="black",
            termination="game-over",
            sans=("f3", "e5", "g4", "Qh4#"),
            opening_fen=None,
            game_index=2,
        ),
        candidate_tag="cand",
        champion_tag="champ",
    )

    conn = sqlite3.connect(tmp_path / "gambit.db")
    try:
        rows = conn.execute(
            "SELECT id, kind, opponent, model_id FROM games ORDER BY id"
        ).fetchall()
    finally:
        conn.close()
    assert [row[1] for row in rows] == ["champion", "selfplay"]
    assert rows[0][2:] == ("champ", "cand")
    assert rows[1][0] == "run-a-selfplay-11"


def test_selfplay_archive_preserves_opening_fen_and_termination(tmp_path) -> None:
    # Sampled-opening game starting from a non-standard FEN.
    opening = "7k/5K2/8/8/8/8/8/6R1 b - - 0 1"
    profile = TrainingProfile(
        name="archive-opening",
        model=ModelConfig(),
        archive_games=True,
        archive_decisive_only=False,
    )
    game = SimpleNamespace(
        result="1-0",
        moves=["Kh7"],
        ply_count=1,
        opening_fen=opening,
        termination="game-over",
    )
    _archive_selfplay_games(
        profile,
        data_dir=tmp_path,
        run_id="run-open",
        games=[game],
        game_offset=0,
    )
    conn = sqlite3.connect(tmp_path / "gambit.db")
    try:
        initial, reason, ply_count = conn.execute(
            "SELECT initial_fen, reason, (SELECT COUNT(*) FROM moves WHERE game_id = games.id)"
            " FROM games WHERE id = 'run-open-selfplay-1'"
        ).fetchone()
    finally:
        conn.close()
    assert initial == opening
    assert reason == "game-over"
    assert ply_count == 1