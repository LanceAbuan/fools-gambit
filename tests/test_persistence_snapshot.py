"""SRV-004: lock-consistent, incremental persistence snapshots.

Covers the immutable snapshot contract, append/truncate-only move writes,
header upsert without row replacement, stale-writer rejection, and restart
rehydration after the new write path.
"""
from __future__ import annotations

import sqlite3
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
from typing import Any

import chess
import pytest
from fastapi.testclient import TestClient

from server import config, db, engine, reaper
from server.main import create_app


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "persist.db")
    monkeypatch.setattr(config, "ARENA_LEDGER_PATH", tmp_path / "no-arena.jsonl")
    monkeypatch.setattr(reaper, "SCAN_INTERVAL_SECONDS", 0.05)
    db.reset_for_tests()
    engine.reset_for_tests()
    with TestClient(create_app()) as c:
        yield c


def _new_game(client: TestClient, **overrides: Any) -> str:
    body = {"color": "white", "opponent": "fool"}
    body.update(overrides)
    r = client.post("/api/play/new", json=body)
    assert r.status_code == 200
    return str(r.json()["game_id"])


def _move_rows(gid: str) -> list[tuple[int, str, str, str]]:
    conn = sqlite3.connect(config.DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        return [
            (int(row["ply"]), str(row["san"]), str(row["uci"]), str(row["fen_after"]))
            for row in conn.execute(
                "SELECT ply, san, uci, fen_after FROM moves WHERE game_id = ? ORDER BY ply",
                (gid,),
            )
        ]
    finally:
        conn.close()


def _rowid(gid: str) -> int:
    conn = sqlite3.connect(config.DB_PATH)
    try:
        row = conn.execute("SELECT rowid FROM games WHERE id = ?", (gid,)).fetchone()
        assert row is not None
        return int(row[0])
    finally:
        conn.close()


def test_persistence_snapshot_is_frozen_and_matches_session() -> None:
    engine.reset_for_tests()
    session = engine.create_game("white", "fool")

    empty = session.persistence_snapshot()
    assert empty.game_id == session.id
    assert empty.version == 1
    assert empty.moves == ()
    assert empty.pgn is None  # active games carry no result PGN
    assert empty.state() == session.snapshot()
    with pytest.raises(FrozenInstanceError):
        empty.status = "finished"  # type: ignore[misc]

    engine._push(session, chess.Move.from_uci("e2e4"))
    snap = session.persistence_snapshot()
    assert snap.version == 2
    assert snap.sans == ("e4",)
    assert snap.ucis == ("e2e4",)
    assert snap.moves == (("e4", "e2e4", session.board.fen()),)
    assert snap.state() == session.snapshot()
    # The earlier snapshot is immutable and did not observe the later move.
    assert empty.moves == ()
    assert empty.version == 1


def test_move_appends_rows_and_upserts_header_in_place(client: TestClient) -> None:
    gid = _new_game(client)
    other = _new_game(client)
    rowid_before = _rowid(gid)
    assert _rowid(other) != rowid_before

    trace: list[str] = []
    conn = db.connect()
    conn.set_trace_callback(trace.append)
    try:
        r = client.post(f"/api/play/{gid}/move", json={"from": "e2", "to": "e4"})
    finally:
        conn.set_trace_callback(None)
    assert r.status_code == 200
    assert len(r.json()["moves"]) == 2  # human + Fool reply

    move_writes = [
        sql for sql in trace if sql.startswith(("INSERT INTO moves", "DELETE FROM moves", "UPDATE moves"))
    ]
    assert len([sql for sql in move_writes if sql.startswith("INSERT INTO moves")]) == 2
    assert not [sql for sql in move_writes if sql.startswith("DELETE")], move_writes
    assert not [sql for sql in move_writes if sql.startswith("UPDATE")], move_writes

    # Upsert updated the header in place: no delete+reinsert rowid churn.
    assert _rowid(gid) == rowid_before
    rows = _move_rows(gid)
    assert [row[2] for row in rows] == engine.get_session(gid).ucis
    assert db.persisted_version(gid) >= 2


def test_undo_truncates_only_removed_plies(client: TestClient) -> None:
    gid = _new_game(client)
    assert client.post(f"/api/play/{gid}/move", json={"from": "e2", "to": "e4"}).status_code == 200
    assert len(_move_rows(gid)) == 2

    trace: list[str] = []
    conn = db.connect()
    conn.set_trace_callback(trace.append)
    try:
        r = client.post(f"/api/play/{gid}/undo")
    finally:
        conn.set_trace_callback(None)
    assert r.status_code == 200
    assert r.json()["moves"] == []

    deletes = [sql for sql in trace if sql.startswith("DELETE FROM moves")]
    assert deletes, "undo must delete the removed plies"
    assert all("ply >=" in sql for sql in deletes), deletes
    assert not [sql for sql in trace if sql.startswith("INSERT INTO moves")]
    assert _move_rows(gid) == []

    # A new line after the truncation appends normally.
    assert client.post(f"/api/play/{gid}/move", json={"from": "d2", "to": "d4"}).status_code == 200
    assert [row[2] for row in _move_rows(gid)] == engine.get_session(gid).ucis


def test_persisted_version_survives_memory_cache_eviction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "evict-version.db")
    db.reset_for_tests()
    engine.reset_for_tests()
    session = engine.create_game("white", "fool")
    first = session.persistence_snapshot()
    assert db.persist_session(first) is True
    engine._push(session, chess.Move.from_uci("e2e4"))
    second = session.persistence_snapshot()
    assert db.persist_session(second) is True

    # Evict the in-memory version cache (LRU cap / restart). The DB row remains
    # authoritative: stale writers lose and rehydration continues the sequence.
    db._persist_versions.clear()
    assert db.persisted_version(session.id) == second.version
    assert db.persist_session(first) is False
    source = db.restore_one(session.id)
    assert source is not None
    row, ucis = source
    restored = engine._session_from_row(row, ucis)
    assert restored is not None
    assert restored.persist_version == second.version
    assert restored.persistence_snapshot().version == second.version + 1


def test_stale_snapshot_is_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "stale.db")
    db.reset_for_tests()
    engine.reset_for_tests()
    session = engine.create_game("white", "fool")

    first = session.persistence_snapshot()
    assert db.persist_session(first) is True
    engine._push(session, chess.Move.from_uci("e2e4"))
    second = session.persistence_snapshot()
    assert db.persist_session(second) is True
    engine._push(session, chess.Move.from_uci("e7e5"))
    third = session.persistence_snapshot()
    assert db.persist_session(third) is True

    assert db.persist_session(second) is False  # older writer loses
    assert db.persisted_version(session.id) == third.version
    assert [row[2] for row in _move_rows(session.id)] == ["e2e4", "e7e5"]

    # The stale header did not overwrite the newer result state either.
    session.status = "finished"
    session.winner = "white"
    session.reason = "resign"
    finished = session.persistence_snapshot()
    assert db.persist_session(finished) is True
    assert db.persist_session(third) is False
    conn = sqlite3.connect(config.DB_PATH)
    try:
        row = conn.execute(
            "SELECT status, winner, reason FROM games WHERE id = ?", (session.id,)
        ).fetchone()
    finally:
        conn.close()
    assert tuple(row) == ("finished", "white", "resign")


def test_divergent_histories_rewrite_the_whole_suffix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A shared last overlapping row must not hide an earlier divergence."""
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "divergent.db")
    db.reset_for_tests()
    session = engine.Session(id="divergent", kind="play", orientation="white", opponent="fool")
    base = session.persistence_snapshot()
    a = ("a", "a1", "fa")
    b = ("b", "b1", "fb")
    c = ("c", "c1", "fc")
    x = ("x", "x1", "fx")
    y = ("y", "y1", "fy")

    assert db.persist_session(replace(base, moves=(a, b), version=2)) is True
    # Same final overlapping row as stored (b), different first row: the old
    # probe treated this as a pure append and kept `a` at ply 0.
    assert db.persist_session(replace(base, moves=(x, b, c), version=3)) is True
    assert [row[1:] for row in _move_rows(session.id)] == [x, b, c]

    # Truncation has the mirror-image hazard: a matching last incoming row must
    # not preserve an earlier divergent stored row.
    assert db.persist_session(replace(base, moves=(y, b), version=4)) is True
    assert [row[1:] for row in _move_rows(session.id)] == [y, b]


def test_rehydration_matches_memory_and_continues_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dbfile = tmp_path / "restart.db"
    monkeypatch.setattr(config, "DB_PATH", dbfile)
    monkeypatch.setattr(config, "ARENA_LEDGER_PATH", tmp_path / "no-arena.jsonl")
    monkeypatch.setattr(reaper, "SCAN_INTERVAL_SECONDS", 0.05)
    db.reset_for_tests()
    engine.reset_for_tests()

    with TestClient(create_app()) as first:
        created = first.post(
            "/api/play/new", json={"color": "white", "opponent": "fool"}
        ).json()
        gid = created["game_id"]
        token = created["play_token"]
        assert first.post(f"/api/play/{gid}/move", json={"from": "e2", "to": "e4"}).status_code == 200
        assert first.post(f"/api/play/{gid}/undo").status_code == 200
        assert first.post(f"/api/play/{gid}/move", json={"from": "d2", "to": "d4"}).status_code == 200
        before = first.get(f"/api/play/{gid}").json()
        version = db.persisted_version(gid)
        assert version >= 2

    # Full restart: drop the in-memory registry but keep the DB version map,
    # proving a lazily/boot-restored session continues the write sequence.
    # The browser's capability cookie survives the restart; the fresh
    # TestClient presents the same token explicitly.
    engine.reset_for_tests()
    auth = {"X-Play-Token": token}
    with TestClient(create_app()) as second:
        after = second.get(f"/api/play/{gid}", headers=auth).json()
        assert after == before
        # The Fool's reply is random; pick a legal continuation rather than
        # assuming the restored side is not in check.
        board = chess.Board(after["fen"])
        move = next(iter(board.legal_moves))
        assert second.post(
            f"/api/play/{gid}/move",
            json={
                "from": chess.square_name(move.from_square),
                "to": chess.square_name(move.to_square),
                "promotion": chess.piece_symbol(move.promotion) if move.promotion else None,
            },
            headers=auth,
        ).status_code == 200
        assert db.persisted_version(gid) > version
        conn = sqlite3.connect(dbfile)
        try:
            plies = conn.execute(
                "SELECT COUNT(*) FROM moves WHERE game_id = ?", (gid,)
            ).fetchone()[0]
        finally:
            conn.close()
        assert plies == len(second.get(f"/api/play/{gid}", headers=auth).json()["moves"])