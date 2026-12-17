from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from server import config, db, engine
from server import ws as ws_mod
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


def test_game_topic_auth_error_names_topic(client):
    created = client.post("/api/play/new", json={"color": "white"}).json()
    topic = f"game:{created['game_id']}"
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"seq": 1, "type": "subscribe", "topic": topic, "token": "wrong"})
        msg = ws.receive_json()
        assert msg["type"] == "error"
        assert msg["topic"] == topic
        assert msg["payload"]["message"] == "invalid play token"


def test_null_token_falls_back_to_play_cookie(client):
    created = client.post("/api/play/new", json={"color": "white"}).json()
    gid = created["game_id"]
    client.cookies.set(f"fsg_play_{gid}", created["play_token"])
    with client.websocket_connect("/ws") as ws:
        ws.send_json(
            {"seq": 1, "type": "subscribe", "topic": f"game:{gid}", "token": None}
        )
        state = ws.receive_json()
        assert state["type"] == "state"
        assert state["payload"]["game_id"] == gid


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


def test_recursion_error_from_json_parser_is_rejected_without_traceback(
    client, monkeypatch
):
    real_loads = ws_mod.json.loads

    def flaky_loads(text, *args, **kwargs):
        if text == "trigger-recursion":
            raise RecursionError("maximum recursion depth exceeded while decoding")
        return real_loads(text, *args, **kwargs)

    monkeypatch.setattr(ws_mod.json, "loads", flaky_loads)
    with client.websocket_connect("/ws") as ws:
        ws.send_text("trigger-recursion")
        msg = ws.receive_json()
        assert msg["type"] == "error"
        assert msg["payload"]["message"] == "malformed JSON"
        ws.send_json({"seq": 1, "type": "subscribe", "topic": "lobby"})
        assert ws.receive_json()["type"] == "lobby"


def test_deeply_nested_and_huge_int_json_rejected_without_traceback(client):
    with client.websocket_connect("/ws") as ws:
        for payload in ("[" * 5000 + "]" * 5000, "9" * 5000):
            ws.send_text(payload)
            msg = ws.receive_json()
            assert msg["type"] == "error"
            assert msg["payload"]["message"] in (
                "malformed JSON",
                "message must be a JSON object",
            )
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


def test_oversized_frame_rejected_and_socket_survives(client, monkeypatch):
    monkeypatch.setattr(config, "WS_MAX_FRAME_BYTES", 64)
    with client.websocket_connect("/ws") as ws:
        ws.send_text('{"seq":1,"type":"subscribe","topic":"lobby","pad":"' + "x" * 100 + '"}')
        msg = ws.receive_json()
        assert msg["type"] == "error"
        assert "too large" in msg["payload"]["message"]
        # The oversized frame is consumed; the same socket remains usable.
        ws.send_json({"seq": 1, "type": "subscribe", "topic": "lobby"})
        assert ws.receive_json()["type"] == "lobby"


def test_topic_cap_frees_slot_on_unsubscribe(client, monkeypatch):
    monkeypatch.setattr(config, "WS_MAX_TOPICS_PER_SOCKET", 1)
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"seq": 1, "type": "subscribe", "topic": "lobby"})
        assert ws.receive_json()["type"] == "lobby"
        ws.send_json({"seq": 2, "type": "subscribe", "topic": "train"})
        msg = ws.receive_json()
        assert msg["type"] == "error"
        assert "too many" in msg["payload"]["message"]
        ws.send_json({"seq": 3, "type": "unsubscribe", "topic": "lobby"})
        assert ws.receive_json()["type"] == "unsubscribed"
        ws.send_json({"seq": 4, "type": "subscribe", "topic": "train"})
        assert ws.receive_json()["type"] == "metrics"


def test_duplicate_subscribe_is_a_noop(client):
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"seq": 1, "type": "subscribe", "topic": "lobby"})
        assert ws.receive_json()["type"] == "lobby"
        # A remounting view re-sends subscribe; it must not flush another
        # snapshot/backlog. The next frame is the response to the bad message.
        ws.send_json({"seq": 2, "type": "subscribe", "topic": "lobby"})
        ws.send_json({"seq": 3, "type": "bogus"})
        msg = ws.receive_json()
        assert msg["type"] == "error"
        assert "unsupported" in msg["payload"]["message"]


def test_inbound_frame_rate_limit_closes_spamming_socket(client, monkeypatch):
    monkeypatch.setattr(config, "WS_MAX_INBOUND_FRAMES", 2)
    monkeypatch.setattr(config, "WS_INBOUND_WINDOW_SECONDS", 60.0)
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"seq": 1, "type": "subscribe", "topic": "lobby"})
        assert ws.receive_json()["type"] == "lobby"
        ws.send_json({"seq": 2, "type": "unsubscribe", "topic": "lobby"})
        assert ws.receive_json()["type"] == "unsubscribed"
        ws.send_json({"seq": 3, "type": "subscribe", "topic": "lobby"})
        msg = ws.receive_json()
        assert msg["type"] == "error"
        assert "rate limit" in msg["payload"]["message"]


def test_origin_allowlist_and_same_origin(monkeypatch):
    class _FakeWS:
        def __init__(self, headers):
            self.headers = headers

    monkeypatch.setattr(config, "ALLOWED_ORIGINS", ["http://localhost:5173"])
    assert ws_mod._origin_allowed(_FakeWS({})) is True  # non-browser client
    assert ws_mod._origin_allowed(_FakeWS({"origin": "http://localhost:5173"})) is True
    assert ws_mod._origin_allowed(
        _FakeWS({"origin": "https://app.example", "host": "app.example"})
    ) is True
    assert ws_mod._origin_allowed(
        _FakeWS({"origin": "https://evil.example", "host": "app.example"})
    ) is False


def test_connection_admission_is_per_ip_and_released(monkeypatch):
    class _FakeWS:
        client = SimpleNamespace(host="203.0.113.99")

    monkeypatch.setattr(config, "WS_MAX_CONNECTIONS", 10_000)
    monkeypatch.setattr(config, "WS_MAX_CONNECTIONS_PER_IP", 1)
    monkeypatch.setattr(ws_mod, "_connections_total", 0)
    monkeypatch.setattr(ws_mod, "_connections_by_ip", {})
    first = ws_mod._admit_connection(_FakeWS())
    assert first == "203.0.113.99"
    assert ws_mod._admit_connection(_FakeWS()) is None
    ws_mod._release_connection(first)
    second = ws_mod._admit_connection(_FakeWS())
    assert second == "203.0.113.99"
    ws_mod._release_connection(second)