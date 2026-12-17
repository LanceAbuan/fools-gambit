"""Light per-IP token-bucket rate limit on POST endpoints (FS-9).

Pure stdlib (no new deps): a Starlette-native ASGI middleware granting each
client IP a burst of ``RATE_LIMIT_CAPACITY`` tokens refilled at
``RATE_LIMIT_REFILL``/s. Non-POST requests (GET, WebSocket, lifespan) pass
through untouched; an empty bucket answers 429 with the standard
``{"detail": ...}`` error shape.

Bucket state lives on the event loop only (ASGI middleware is never invoked
concurrently for the same app within one process's loop), so plain dict
operations suffice. The map is hard-capped at ``_MAX_BUCKETS``: inserting a
new client beyond the cap evicts the least-recently-seen buckets (oldest
``last_refill``) until the cap holds again. Empty-bucket responses carry a
``Retry-After`` header with the seconds until the next token.
"""
from __future__ import annotations

import logging
import math
import time
from collections import OrderedDict

from starlette.datastructures import Headers
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from . import config
from .clientip import resolve_client_ip

log = logging.getLogger(__name__)

_MAX_BUCKETS = 10_000


class TokenBucketRateLimit:
    """ASGI middleware: token bucket per client IP over POST requests."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app
        self._buckets: OrderedDict[str, tuple[float, float]] = OrderedDict()

    def _take(self, ip: str) -> bool:
        """Consume one token for ``ip``; False when the bucket is empty."""
        if not isinstance(self._buckets, OrderedDict):
            self._buckets = OrderedDict(self._buckets)
        now = time.monotonic()
        capacity = float(max(1, config.RATE_LIMIT_CAPACITY))
        rate = max(0.001, config.RATE_LIMIT_REFILL)
        tokens, last = self._buckets.get(ip, (capacity, now))
        tokens = min(capacity, tokens + (now - last) * rate)
        allowed = tokens >= 1.0
        self._buckets[ip] = (tokens - 1.0 if allowed else tokens, now)
        self._buckets.move_to_end(ip)
        if len(self._buckets) > _MAX_BUCKETS:
            self._shed()
        return allowed

    def _shed(self) -> None:
        """Evict least-recently-seen buckets until the hard cap holds."""
        excess = len(self._buckets) - _MAX_BUCKETS
        if excess <= 0:
            return
        evicted = 0
        while len(self._buckets) > _MAX_BUCKETS:
            self._buckets.popitem(last=False)
            evicted += 1
        log.debug("rate-limit buckets evicted: %d oldest entries dropped", evicted)

    def _retry_after(self, ip: str) -> int:
        """Whole seconds until ``ip`` can afford one token (Retry-After)."""
        tokens, _ = self._buckets.get(ip, (0.0, 0.0))
        rate = max(0.001, config.RATE_LIMIT_REFILL)
        missing = max(0.0, 1.0 - tokens)
        return max(1, math.ceil(missing / rate))

    @staticmethod
    def _is_limited(scope: Scope) -> bool:
        if scope["type"] != "http":
            return False
        method = scope.get("method")
        if method == "POST":
            return True
        if method not in ("GET", "HEAD"):
            return False
        path = str(scope.get("path", ""))
        # Expensive unauthenticated read endpoints (file/ledger/SQLite work);
        # /api/health and static assets stay unmetered for monitors/UI loads.
        return (
            path in ("/api/metrics", "/api/checkpoints", "/api/games")
            or path.startswith("/api/games/")
        )

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if not self._is_limited(scope):
            await self.app(scope, receive, send)
            return
        client = scope.get("client")
        peer = client[0] if client else None
        ip = resolve_client_ip(peer, Headers(scope=scope))
        if not self._take(ip):
            log.warning("rate limit hit for %s on %s", ip, scope.get("path", "?"))
            response = JSONResponse(
                {"detail": "rate limit exceeded"},
                status_code=429,
                headers={"Retry-After": str(self._retry_after(ip))},
            )
            await response(scope, receive, send)
            return
        await self.app(scope, receive, send)
