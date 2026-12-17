from __future__ import annotations

from starlette.datastructures import Headers

from server import config
from server.clientip import resolve_client_ip, resolve_scheme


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
    # host:port forms emitted by some proxies are parsed, not skipped.
    assert (
        resolve_client_ip(
            "127.0.0.1",
            {"x-forwarded-for": "spoof, 198.51.100.4:54321, 127.0.0.1"},
        )
        == "198.51.100.4"
    )
    assert (
        resolve_client_ip(
            "127.0.0.1",
            {"x-forwarded-for": "[2001:db8::5]:443, 127.0.0.1"},
        )
        == "2001:db8::5"
    )
    # Malformed hops fail closed to the peer, never to the leftmost spoof.
    assert (
        resolve_client_ip("127.0.0.1", {"x-forwarded-for": "spoof, garbage, 127.0.0.1"})
        == "127.0.0.1"
    )
    assert resolve_client_ip("127.0.0.1", {"x-forwarded-for": "not-an-ip"}) == "127.0.0.1"


def test_duplicate_forwarded_headers_fail_closed(monkeypatch):
    monkeypatch.setattr(config, "TRUSTED_PROXIES", ["127.0.0.1"])
    duplicate_xff = Headers(
        raw=[
            (b"x-forwarded-for", b"203.0.113.9"),
            (b"x-forwarded-for", b"127.0.0.1"),
        ]
    )
    assert resolve_client_ip("127.0.0.1", duplicate_xff) == "127.0.0.1"
    duplicate_cf = Headers(
        raw=[
            (b"cf-connecting-ip", b"203.0.113.5"),
            (b"cf-connecting-ip", b"203.0.113.6"),
        ]
    )
    assert resolve_client_ip("127.0.0.1", duplicate_cf) == "127.0.0.1"


def test_trusted_peer_without_forwarded_headers_uses_peer(monkeypatch):
    monkeypatch.setattr(config, "TRUSTED_PROXIES", ["127.0.0.1"])
    # ASGI Headers.getlist returns [] for absent headers.
    empty = Headers(raw=[(b"host", b"localhost")])
    assert resolve_client_ip("127.0.0.1", empty) == "127.0.0.1"
    assert resolve_scheme("127.0.0.1", empty) == "http"
    # A present-but-blank CF header fails closed instead of falling to XFF.
    blank_cf = Headers(
        raw=[
            (b"cf-connecting-ip", b""),
            (b"x-forwarded-for", b"203.0.113.9"),
        ]
    )
    assert resolve_client_ip("127.0.0.1", blank_cf) == "127.0.0.1"


def test_forwarded_proto_only_trusted_single_header(monkeypatch):
    monkeypatch.setattr(config, "TRUSTED_PROXIES", ["127.0.0.1"])
    assert resolve_scheme("127.0.0.1", {"x-forwarded-proto": "https"}) == "https"
    assert (
        resolve_scheme("127.0.0.1", {"x-forwarded-proto": "http, https"}) == "https"
    )
    assert resolve_scheme("127.0.0.1", {"x-forwarded-proto": "javascript"}) == "http"
    # Direct public clients cannot spoof the scheme.
    assert resolve_scheme("198.51.100.7", {"x-forwarded-proto": "https"}) == "http"
    duplicate = Headers(
        raw=[
            (b"x-forwarded-proto", b"https"),
            (b"x-forwarded-proto", b"http"),
        ]
    )
    assert resolve_scheme("127.0.0.1", duplicate) == "http"
