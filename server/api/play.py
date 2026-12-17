"""Play API: create games, move, undo, resign — §14.0 pinned contract."""
from __future__ import annotations

import asyncio
import logging
from typing import Literal

from fastapi import APIRouter, Header, HTTPException, Request, Response
from pydantic import BaseModel, ConfigDict, Field

from .. import db, engine
from ..clientip import resolve_client_ip
from ..engine import Session
from ..ws import hub, lobby_state
from .auth import (
    admin_token_valid,
    cookie_secure,
    require_play_token,
    require_rotation_auth,
)

router = APIRouter()
log = logging.getLogger(__name__)

Strength = Literal["wandering", "curious", "enlightened"]


class NewGameIn(BaseModel):
    color: Literal["white", "black", "random"] = "white"
    opponent: Literal["fool", "stockfish", "nn"] = "fool"
    strength: Strength = "curious"


class MoveIn(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    from_sq: str = Field(alias="from", pattern=r"^[a-h][1-8]$")
    to_sq: str = Field(alias="to", pattern=r"^[a-h][1-8]$")
    promotion: Literal["q", "r", "b", "n"] | None = None


class PersistenceWriteError(RuntimeError):
    """The DB did not accept a mutation's snapshot."""


async def _load(gid: str) -> Session:
    try:
        return await engine.aget_session(gid)
    except engine.NotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from None


def _request_token(gid: str, request: Request) -> str | None:
    return request.headers.get("x-play-token") or request.cookies.get(
        f"fsg_play_{gid}"
    )


async def _load_authorized(gid: str, request: Request) -> Session:
    token = _request_token(gid, request)
    try:
        await asyncio.to_thread(engine.authorize_play_game_sync, gid, token)
    except engine.NotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from None
    except engine.Forbidden as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from None
    session = await _load(gid)
    require_play_token(session, request)
    return session


def _ensure_current(session: Session) -> None:
    """Reject a waiter that held a session evicted by a failed write."""
    if not engine.is_current_session(session):
        raise HTTPException(status_code=409, detail="game state changed; retry")


def _require_token(session: Session, request: Request) -> None:
    """Backward-compatible alias for the shared capability check."""
    require_play_token(session, request)


async def _persist(snapshot: engine.PersistenceSnapshot) -> None:
    applied = await asyncio.to_thread(db.persist_session, snapshot)
    if not applied:
        # The in-memory session is now ahead of (or divergent from) SQLite.
        # Never acknowledge or broadcast a snapshot the DB rejected.
        raise PersistenceWriteError(f"stale persistence snapshot for {snapshot.game_id}")


async def _persist_or_discard(
    session: Session, snapshot: engine.PersistenceSnapshot
) -> None:
    """Persist a mutation or evict the now-untrustworthy in-memory session.

    A subsequent request rehydrates the last committed state from SQLite, so
    a failed write cannot leave memory ahead of the durable game.
    """
    try:
        await _persist(snapshot)
    except BaseException:
        await engine.discard_session(session)
        raise


def _set_play_cookie(response: Response, session: Session, request: Request) -> None:
    if not session.play_token:
        return
    response.set_cookie(
        key=f"fsg_play_{session.id}",
        value=session.play_token,
        httponly=True,
        samesite="lax",
        secure=cookie_secure(request),
        max_age=7 * 24 * 3600,
        path="/",
    )


@router.post("/play/new")
async def new_game(body: NewGameIn, response: Response, request: Request) -> dict:
    session: Session | None = None
    client_ip = resolve_client_ip(
        request.client.host if request.client else None, request.headers
    )
    try:
        # Resolve model/binary/client-secret files off the event loop; the
        # prepared session is not live until register_game below.
        prepared = await asyncio.to_thread(
            engine.prepare_game,
            body.color,
            body.opponent,
            body.strength,
            client_ip=client_ip,
        )
        session = engine.register_game(prepared, client_ip=client_ip)
        # The session is not exposed until the opening reply and first durable
        # write both succeed; hold mutation_lock for the same ordering as every
        # later mutation.
        async with session.mutation_lock:
            persisted = await engine.opening_reply_snapshot(session)
            await _persist(persisted)
            snap = persisted.state()
            await hub.send(f"game:{session.id}", "state", snap)
            await hub.send("lobby", "lobby", {"active_games": lobby_state()})
    except engine.GameError as exc:
        if session is not None:
            await engine.discard_session(session)
        raise HTTPException(status_code=exc.status, detail=str(exc)) from None
    except BaseException:
        if session is not None:
            await engine.discard_session(session)
        raise
    _set_play_cookie(response, session, request)
    return {
        "game_id": session.id,
        "fen": snap["fen"],
        "orientation": session.orientation,
        "play_token": session.play_token,
    }


@router.get("/play/{gid}")
async def game_state(gid: str, request: Request) -> dict:
    """Private game state: the capability cookie/header is required."""
    session = await _load_authorized(gid, request)
    require_play_token(session, request)
    async with session.mutation_lock:
        _ensure_current(session)
        require_play_token(session, request)
        return session.snapshot()


@router.post("/play/{gid}/token/rotate")
async def rotate_token(
    gid: str,
    request: Request,
    response: Response,
    x_admin_token: str = Header(default=""),
) -> dict:
    """Rotate a game's capability (owner or admin-authenticated recovery).

    Legacy games have no owner credential, so the admin path is their recovery
    route. The raw token is returned once and only its hash is persisted.
    """
    if admin_token_valid(x_admin_token):
        session = await _load(gid)
    else:
        session = await _load_authorized(gid, request)
    require_rotation_auth(session, request, x_admin_token)
    async with session.mutation_lock:
        _ensure_current(session)
        # Re-check under the mutation lock so an in-flight rotate cannot race
        # another rotate with the old token.
        require_rotation_auth(session, request, x_admin_token)
        async with session.lock:
            token = engine.new_play_token()
            session.play_token = token
            session.play_token_hash = engine.hash_play_token(token)
            persisted = session.persistence_snapshot()
        await _persist_or_discard(session, persisted)
        _set_play_cookie(response, session, request)
    # Existing WS subscriptions authenticated with the old capability must
    # not keep receiving private state. Revocation tears down transports with
    # bounded cancellation, so it runs outside the session mutation lock.
    await hub.revoke_topic(f"game:{gid}")
    return {"game_id": session.id, "play_token": token}


@router.post("/play/{gid}/move")
async def move(gid: str, body: MoveIn, request: Request) -> dict:
    session = await _load_authorized(gid, request)
    require_play_token(session, request)
    async with session.mutation_lock:
        _ensure_current(session)
        require_play_token(session, request)
        try:
            persisted = await engine.player_move_snapshot(
                session, body.from_sq, body.to_sq, body.promotion
            )
        except engine.GameError as exc:
            raise HTTPException(status_code=exc.status, detail=str(exc)) from None
        except BaseException:
            await engine.discard_session(session)
            raise
        await _persist_or_discard(session, persisted)
        snap = persisted.state()
        await hub.send(
            f"game:{gid}",
            "position",
            {
                "fen": snap["fen"],
                "last_move": snap["last_move"],
                "move_number": (len(snap["moves"]) + 1) // 2,
            },
        )
        if persisted.status == "finished":
            await hub.send(f"game:{gid}", "state", snap)
            await hub.send("lobby", "lobby", {"active_games": lobby_state()})
        return snap


@router.post("/play/{gid}/undo")
async def undo(gid: str, request: Request) -> dict:
    session = await _load_authorized(gid, request)
    require_play_token(session, request)
    async with session.mutation_lock:
        _ensure_current(session)
        require_play_token(session, request)
        was_finished = session.status != "active"  # take-back resumes it -> lobby changes
        try:
            persisted = await engine.undo_snapshot(session)
        except engine.GameError as exc:
            raise HTTPException(status_code=exc.status, detail=str(exc)) from None
        except BaseException:
            await engine.discard_session(session)
            raise
        await _persist_or_discard(session, persisted)  # cleared result must be durable
        snap = persisted.state()
        await hub.send(f"game:{gid}", "state", snap)
        if was_finished and persisted.status == "active":
            await hub.send("lobby", "lobby", {"active_games": lobby_state()})
        return snap


@router.post("/play/{gid}/resign")
async def resign(gid: str, request: Request) -> dict:
    session = await _load_authorized(gid, request)
    require_play_token(session, request)
    async with session.mutation_lock:
        _ensure_current(session)
        require_play_token(session, request)
        try:
            persisted = await engine.resign_snapshot(session)
        except engine.GameError as exc:
            raise HTTPException(status_code=exc.status, detail=str(exc)) from None
        except BaseException:
            await engine.discard_session(session)
            raise
        await _persist_or_discard(session, persisted)
        snap = persisted.state()
        await hub.send(f"game:{gid}", "state", snap)
        await hub.send("lobby", "lobby", {"active_games": lobby_state()})
        return snap
