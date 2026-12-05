from __future__ import annotations

import chess
import pytest
from fastapi.testclient import TestClient

from server import config, db, engine
from server.main import create_app


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "test.db")
    db.reset_for_tests()
    engine.reset_for_tests()
    with TestClient(create_app()) as c:
        yield c


def _new_game(client, **overrides):
    body = {"color": "white", "opponent": "fool"}
    body.update(overrides)
    return client.post("/api/play/new", json=body)


def test_health(client):
    body = client.get("/api/health").json()
    assert body["ok"] is True
    assert body["checks"]["db"] is True
    assert client.get("/api/health/live").json() == {"ok": True}
    ready = client.get("/api/health/ready").json()
    assert ready["ok"] is True
    assert "champion" in ready["checks"]


def test_new_game_shape(client):
    r = _new_game(client)
    assert r.status_code == 200
    body = r.json()
    assert body["orientation"] == "white"
    assert body["fen"].startswith("rnbqkbnr/pppppppp")


def test_failed_opening_reply_discards_session(client, monkeypatch):
    async def boom(_session):
        raise engine.EngineUnavailable("boom")

    monkeypatch.setattr(engine, "opening_reply_snapshot", boom)
    r = _new_game(client, color="black")
    assert r.status_code == 503
    assert engine.all_sessions() == []


def test_failed_initial_persist_discards_session(client, monkeypatch):
    def boom(_snapshot):
        raise RuntimeError("db down")

    monkeypatch.setattr(db, "persist_session", boom)
    with pytest.raises(RuntimeError, match="db down"):
        _new_game(client, color="black")
    assert engine.all_sessions() == []


def test_active_game_cap_rejects_new_sessions(client, monkeypatch):
    monkeypatch.setattr(engine, "MAX_ACTIVE_SESSIONS", 1)
    assert _new_game(client).status_code == 200
    r = _new_game(client)
    assert r.status_code == 503
    assert "capacity" in r.json()["detail"]


def test_move_then_fool_reply(client):
    gid = _new_game(client).json()["game_id"]
    r = client.post(f"/api/play/{gid}/move", json={"from": "e2", "to": "e4"})
    assert r.status_code == 200
    snap = r.json()
    assert snap["moves"][0] == "e4"
    assert len(snap["moves"]) == 2  # the Fool replied


def test_play_token_required_for_mutations(client):
    created = _new_game(client).json()
    gid = created["game_id"]
    token = created["play_token"]
    assert token

    # A different client has no cookie/header and cannot mutate the game.
    client.cookies.clear()
    r = client.post(f"/api/play/{gid}/move", json={"from": "e2", "to": "e4"})
    assert r.status_code == 403

    r = client.post(
        f"/api/play/{gid}/move",
        json={"from": "e2", "to": "e4"},
        headers={"X-Play-Token": token},
    )
    assert r.status_code == 200

    # The raw token is never stored; only its hash is.
    row = db.tx(
        lambda conn: conn.execute(
            "SELECT play_token_hash FROM games WHERE id = ?", (gid,)
        ).fetchone()
    )
    assert row["play_token_hash"] == engine.hash_play_token(token)
    assert token not in row["play_token_hash"]


def test_illegal_move_422(client):
    gid = _new_game(client).json()["game_id"]
    r = client.post(f"/api/play/{gid}/move", json={"from": "e2", "to": "e5"})
    assert r.status_code == 422


def test_undo_pops_both_plies(client):
    gid = _new_game(client).json()["game_id"]
    client.post(f"/api/play/{gid}/move", json={"from": "e2", "to": "e4"})
    r = client.post(f"/api/play/{gid}/undo")
    assert r.status_code == 200
    assert r.json()["moves"] == []


def test_resign_then_move_conflicts(client):
    gid = _new_game(client).json()["game_id"]
    r = client.post(f"/api/play/{gid}/resign")
    assert r.status_code == 200
    snap = r.json()
    assert snap["status"] == "finished"
    assert snap["winner"] == "black"
    # F-11 follow-up (additive): the reason rides every snapshot — response,
    # reload GET, and WS state frames all share Session.snapshot().
    assert snap["reason"] == "resign"
    assert client.get(f"/api/play/{gid}").json()["reason"] == "resign"
    r2 = client.post(f"/api/play/{gid}/move", json={"from": "e2", "to": "e4"})
    assert r2.status_code == 409


def test_active_game_snapshot_reason_is_null(client):
    """Honest null: an active game claims no reason yet (never coerced)."""
    gid = _new_game(client).json()["game_id"]
    snap = client.get(f"/api/play/{gid}").json()
    assert snap["status"] == "active"
    assert snap["reason"] is None


def test_claimable_threefold_finishes_without_assertion(client):
    """A claimable draw is terminal for the casual-game policy, not a 500."""
    gid = _new_game(client).json()["game_id"]
    session = engine.get_session(gid)
    # Two full knight-shuffle cycles: the start position has occurred three
    # times, so is_game_over(claim_draw=True) is true while outcome() without
    # the claim flag would be None.
    for uci in ("g1f3", "g8f6", "f3g1", "f6g8") * 2:
        session.board.push(chess.Move.from_uci(uci))
    assert session.board.is_game_over(claim_draw=True)
    engine._finish_if_over(session)
    assert session.status == "finished"
    assert session.winner == "draw"
    assert session.reason == "threefold_repetition"


def test_unknown_game_404(client):
    assert client.get("/api/play/nope").status_code == 404


def test_games_archive_and_pgn(client):
    gid = _new_game(client).json()["game_id"]
    client.post(f"/api/play/{gid}/move", json={"from": "e2", "to": "e4"})
    client.post(f"/api/play/{gid}/resign")
    games = client.get("/api/games", params={"kind": "play"}).json()["games"]
    assert len(games) == 1
    assert games[0]["id"] == gid
    pgn = client.get(f"/api/games/{gid}/pgn").text
    assert "1. e4" in pgn


def test_black_orientation_fool_opens(client):
    snap = _new_game(client, color="black").json()
    assert snap["orientation"] == "black"
    state = client.get(f"/api/play/{snap['game_id']}").json()
    assert len(state["moves"]) == 1  # the Fool opened as White


def test_metrics_shape(client):
    body = client.get("/api/metrics").json()
    assert set(body) >= {"elo", "loss", "win_rate", "games_played"}


def test_train_admin_gate(client, monkeypatch):
    monkeypatch.setattr(config, "ADMIN_TOKEN", "sekrit")
    assert client.post("/api/train/reset").status_code == 403
    r = client.post("/api/train/reset", headers={"X-Admin-Token": "sekrit"})
    assert r.status_code == 503  # training service attaches with WP-C


def test_black_undo_before_first_move_is_safe_noop(client):
    """Regression: Black undoing before any human move must keep the opener, not strand the game."""
    snap = _new_game(client, color="black").json()
    gid = snap["game_id"]
    r = client.post(f"/api/play/{gid}/undo")
    assert r.status_code == 200
    state = client.get(f"/api/play/{gid}").json()
    assert state["status"] == "active"
    assert len(state["moves"]) == 1  # the Fool's opener is preserved


def test_white_undo_with_no_moves_is_noop(client):
    gid = _new_game(client).json()["game_id"]
    r = client.post(f"/api/play/{gid}/undo")
    assert r.status_code == 200
    assert client.get(f"/api/play/{gid}").json()["moves"] == []
