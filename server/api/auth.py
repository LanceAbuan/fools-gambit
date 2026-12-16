"""Authentication helpers for game capabilities and admin operations.

A game ID is public; the per-game play token is the capability that authorizes
private state, mutations, PGN export, and WebSocket subscription. Admin tokens
guard operational endpoints and recovery of legacy games whose original
capability was never issued.
"""
from __future__ import annotations

import secrets

from fastapi import Header, HTTPException, Request

from .. import config
from ..clientip import resolve_scheme
from ..engine import Session, verify_play_token


def play_token_from_request(session: Session, request: Request) -> str | None:
    """The caller's capability: explicit header first, then its HttpOnly cookie."""
    return request.headers.get("x-play-token") or request.cookies.get(
        f"fsg_play_{session.id}"
    )


def require_play_token(session: Session, request: Request) -> str:
    """Authorize private game access or raise 403."""
    token = play_token_from_request(session, request)
    if not verify_play_token(session, token):
        raise HTTPException(status_code=403, detail="invalid play token")
    return str(token)


def admin_token_valid(candidate: str | None) -> bool:
    """Constant-time admin check; an unconfigured admin surface is closed."""
    if not config.ADMIN_TOKEN or not candidate:
        return False
    # compare_digest on str raises TypeError for non-ASCII header values;
    # compare UTF-8 bytes so malformed tokens fail closed as 403.
    return secrets.compare_digest(
        candidate.encode("utf-8"), config.ADMIN_TOKEN.encode("utf-8")
    )


def require_admin(x_admin_token: str = Header(default="")) -> None:
    """FastAPI dependency for operational/admin endpoints."""
    if not config.ADMIN_TOKEN:
        raise HTTPException(status_code=503, detail="admin token not configured")
    if not admin_token_valid(x_admin_token):
        raise HTTPException(status_code=403, detail="invalid admin token")


def require_rotation_auth(
    session: Session, request: Request, x_admin_token: str | None
) -> None:
    """Allow the current capability holder or an admin to rotate a token.

    Legacy rows have no usable capability, so admin authentication is their
    recovery path.
    """
    if verify_play_token(session, play_token_from_request(session, request)):
        return
    if admin_token_valid(x_admin_token):
        return
    raise HTTPException(status_code=403, detail="invalid play or admin token")


def cookie_secure(request: Request) -> bool:
    """Secure-cookie policy: explicit env override, else follow request scheme."""
    setting = config.COOKIE_SECURE
    if setting == "always":
        return True
    if setting == "never":
        return False
    client = getattr(request, "client", None)
    peer = getattr(client, "host", None) if client is not None else None
    scheme = resolve_scheme(
        peer,
        getattr(request, "headers", None),
        default=request.url.scheme,
    )
    return scheme == "https"