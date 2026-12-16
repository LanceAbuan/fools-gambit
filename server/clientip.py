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
    text = str(value).strip()
    if not text:
        return None
    try:
        return str(ip_address(text))
    except ValueError:
        return None


def _is_trusted(value: object) -> bool:
    normalized = _normalize(value)
    if normalized is None:
        return False
    return normalized in {_normalize(item) for item in config.TRUSTED_PROXIES}


def resolve_client_ip(peer: str | None, headers: Mapping[str, Any] | None) -> str:
    """Return the canonical client IP for rate limits and admission."""
    peer_norm = _normalize(peer) or (str(peer) if peer else "unknown")
    if headers is None or not _is_trusted(peer):
        return peer_norm

    cf_ip = _normalize(headers.get("cf-connecting-ip"))
    if cf_ip is not None:
        return cf_ip

    forwarded = headers.get("x-forwarded-for")
    if forwarded:
        candidates = [part.strip() for part in str(forwarded).split(",") if part.strip()]
        for raw in reversed(candidates):
            candidate = _normalize(raw)
            if candidate is not None and not _is_trusted(candidate):
                return candidate
        for raw in candidates:
            candidate = _normalize(raw)
            if candidate is not None:
                return candidate
    return peer_norm
