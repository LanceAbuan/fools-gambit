from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from server import config, db, engine
from server.main import create_app


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "ws.db")
    db.reset_for_tests()
    engine.reset_for_tests()
    with TestClient(create_app()) as c:
        yield c


def test_subscribe_sends_state_then_position(client):
    created = client.post("/api/play/new", json={"color": "white"}).json()
    gid = created["game_id"]
    with client.websocket_connect("/ws") as ws:
        ws.send_json(
            {
                "seq": 1,
                "type": "subscribe",
                "topic": f"game:{gid}",
                "token": created["play_token"],
            }
        )
        state = ws.receive_json()
        assert state["type"] == "state"
        assert state["payload"]["game_id"] == gid

        client.post(f"/api/play/{gid}/move", json={"from": "e2", "to": "e4"})
        position = ws.receive_json()
        assert position["type"] == "position"
        # The Fool's reply is applied atomically with the player move, so the
        # broadcast reflects the final position of the turn: move 1 complete.
        assert position["payload"]["move_number"] == 1
        assert position["payload"]["last_move"] not in (None, "e2e4")
        assert position["seq"] >= 2


def test_invalid_topic_rejected(client):
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"seq": 1, "type": "subscribe", "topic": "game:drop;table"})
        msg = ws.receive_json()
        assert msg["type"] == "error"


def test_unsubscribe_is_supported(client):
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"seq": 1, "type": "subscribe", "topic": "lobby"})
        assert ws.receive_json()["type"] == "lobby"
        ws.send_json({"seq": 2, "type": "unsubscribe", "topic": "lobby"})
        msg = ws.receive_json()
        assert msg["type"] == "unsubscribed"
        assert msg["topic"] == "lobby"


def test_malformed_json_rejected_without_traceback(client):
    with client.websocket_connect("/ws") as ws:
        ws.send_text('{"seq": 1, "type": "subscribe"')
        msg = ws.receive_json()
        assert msg["type"] == "error"
        assert msg["payload"]["message"] == "malformed JSON"

        # The bad frame is rejected in place; the same socket remains usable.
        ws.send_json({"seq": 1, "type": "subscribe", "topic": "lobby"})
        assert ws.receive_json()["type"] == "lobby"


def test_train_topic_sends_metrics(client):
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"seq": 1, "type": "subscribe", "topic": "train"})
        msg = ws.receive_json()
        assert msg["type"] == "metrics"
        assert "games_played" in msg["payload"]


def test_train_metrics_unavailable_when_file_missing(client, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "METRICS_PATH", tmp_path / "missing-metrics.json")
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"seq": 1, "type": "subscribe", "topic": "train"})
        msg = ws.receive_json()
        assert msg["type"] == "metrics"
        assert msg["payload"]["available"] is False
        assert msg["payload"]["games_played"] is None


def test_lobby_topic_lists_active_games(client):
    client.post("/api/play/new", json={"color": "white"})
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"seq": 1, "type": "subscribe", "topic": "lobby"})
        msg = ws.receive_json()
        assert msg["type"] == "lobby"
        assert len(msg["payload"]["active_games"]) >= 1


def test_lobby_excludes_finished_games(client):
    """The lobby is the live-games feed: a resigned game leaves it immediately."""
    gid = client.post("/api/play/new", json={"color": "white"}).json()["game_id"]
    assert client.post(f"/api/play/{gid}/resign").status_code == 200
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"seq": 1, "type": "subscribe", "topic": "lobby"})
        msg = ws.receive_json()
    assert msg["type"] == "lobby"
    assert msg["payload"]["active_games"] == []