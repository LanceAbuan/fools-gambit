from __future__ import annotations

from server import config
from server.clientip import resolve_client_ip


def test_forwarded_headers_only_trusted_from_trusted_proxy(monkeypatch):
    monkeypatch.setattr(config, "TRUSTED_PROXIES", ["127.0.0.1", "::1"])
    headers = {"cf-connecting-ip": "203.0.113.5"}

    assert resolve_client_ip("127.0.0.1", headers) == "203.0.113.5"
    # A direct public peer cannot choose its own bucket via a forwarded header.
    assert resolve_client_ip("198.51.100.7", headers) == "198.51.100.7"
    assert resolve_client_ip(None, None) == "unknown"


def test_x_forwarded_for_walks_right_to_left_past_trusted_hops(monkeypatch):
    monkeypatch.setattr(config, "TRUSTED_PROXIES", ["127.0.0.1", "10.0.0.2"])
    headers = {"x-forwarded-for": "203.0.113.9, 198.51.100.4, 10.0.0.2"}
    # Rightmost untrusted address is the real client appended by the proxy.
    assert resolve_client_ip("127.0.0.1", headers) == "198.51.100.4"
    assert resolve_client_ip("127.0.0.1", {"x-forwarded-for": "not-an-ip"}) == "127.0.0.1"
