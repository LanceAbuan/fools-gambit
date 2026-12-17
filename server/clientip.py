"""Resolve the effective client IP behind a trusted local reverse proxy.

The public deployment is a local cloudflared tunnel, so every socket peer is
loopback unless the forwarded header is honored. Forwarded headers are only
trusted when the socket peer is in ``config.TRUSTED_PROXIES``: a direct public
client cannot spoof another visitor's rate-limit / admission bucket.

Precedence for trusted peers:
  1. ``CF-Connecting-IP`` (Cloudflare overwrites this header at the edge)
  2. rightmost non-trusted address in ``X-Forwarded-For``
  3. the socket peer
"""
from __future__ import annotations

from collections.abc import Mapping
from ipaddress import ip_address
from typing import Any

from . import config


def _normalize(value: object) -> str | None:
    if value is None:
        return None
    text = str(value).strip().strip('"')
    if not text:
        return None
    if text.startswith("["):
        end = text.find("]")
        if end < 0:
            return None
        host, rest = text[1:end], text[end + 1 :]
        if rest and not (rest.startswith(":") and rest[1:].isdigit()):
            return None
        text = host
    elif text.count(":") == 1:
        host, port = text.rsplit(":", 1)
        if port.isdigit():
            text = host
    try:
        return str(ip_address(text))
    except ValueError:
        return None


def _is_trusted(value: object) -> bool:
    normalized = _normalize(value)
    if normalized is None:
        return False
    return normalized in {_normalize(item) for item in config.TRUSTED_PROXIES}


def _header_values(headers: Mapping[str, Any], name: str) -> list[str] | None:
    """All values for one header, preserving duplicate header lines.

    ASGI headers expose duplicates via ``getlist``; a plain mapping fallback
    treats sequence values as duplicate lines for tests/adapters.
    """
    getlist = getattr(headers, "getlist", None)
    if callable(getlist):
        values = [str(value) for value in getlist(name)]
        # Starlette's Headers.getlist returns [] for an absent header; callers
        # treat None as absent and a present-but-blank header as fail-closed.
        return values or None
    matches: list[str] = []
    found = False
    for key, value in headers.items():
        if str(key).lower() != name:
            continue
        found = True
        if isinstance(value, (list, tuple)):
            matches.extend(str(item) for item in value)
        else:
            matches.append(str(value))
    return matches if found else None


def resolve_scheme(
    peer: str | None,
    headers: Mapping[str, Any] | None,
    default: str = "http",
) -> str:
    """Effective request scheme, honoring X-Forwarded-Proto only from trusted peers.

    The public deployment terminates TLS at cloudflared (a loopback proxy), so
    the app must see https there for Secure capability cookies while a direct
    public client cannot spoof the header to change cookie policy.
    """
    fallback = default if default in ("http", "https") else "http"
    if headers is None or not _is_trusted(peer):
        return fallback
    values = _header_values(headers, "x-forwarded-proto")
    if values is None or len(values) != 1:
        return fallback
    candidates = [part.strip().lower() for part in values[0].split(",") if part.strip()]
    if not candidates:
        return fallback
    proto = candidates[-1]
    return proto if proto in ("http", "https") else fallback


def resolve_client_ip(peer: str | None, headers: Mapping[str, Any] | None) -> str:
    """Return the canonical client IP for rate limits and admission."""
    peer_norm = _normalize(peer) or (str(peer) if peer else "unknown")
    if headers is None or not _is_trusted(peer):
        return peer_norm

    cf_values = _header_values(headers, "cf-connecting-ip")
    if cf_values is not None:
        # A trusted proxy overwrites CF-Connecting-IP as a single valid header
        # line. Duplicates, blank values, or malformed values indicate
        # ambiguity/smuggling and must fail closed rather than fall through to
        # a client-controlled X-Forwarded-For.
        if len(cf_values) != 1:
            return peer_norm
        cf_ip = _normalize(cf_values[0])
        if cf_ip is None:
            return peer_norm
        return cf_ip

    forwarded_values = _header_values(headers, "x-forwarded-for")
    if forwarded_values is not None:
        if len(forwarded_values) > 1:
            # Multiple header lines can hide a client-supplied first line from
            # ``headers.get()``; fail closed instead of trusting an ambiguous chain.
            return peer_norm
        forwarded = forwarded_values[0]
        if forwarded:
            candidates = [part.strip() for part in forwarded.split(",") if part.strip()]
            for raw in reversed(candidates):
                candidate = _normalize(raw)
                if candidate is None:
                    # Never skip a malformed right-side hop and fall back to a
                    # possibly attacker-controlled leftmost entry.
                    return peer_norm
                if not _is_trusted(candidate):
                    return candidate
            for raw in candidates:
                candidate = _normalize(raw)
                if candidate is not None:
                    return candidate
    return peer_norm
