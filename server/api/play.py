"""Play API: create games, move, undo, resign — §14.0 pinned contract."""
from __future__ import annotations

import asyncio
from typing import Literal

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, ConfigDict, Field

from .. import db, engine
from ..engine import Session
from ..ws import hub, lobby_state

router = APIRouter()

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


def _load(gid: str) -> Session:
    try:
        return engine.get_session(gid)
    except engine.NotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from None


def _require_token(session: Session, request: Request) -> None:
    """Authorize a mutation with the game's capability token.

    Accepts the X-Play-Token header or the HttpOnly cookie set at creation.
    Legacy rows with no stored hash remain mutable (logged by the caller).
    """
    token = request.headers.get("x-play-token") or request.cookies.get(
        f"fsg_play_{session.id}"
    )
    if not engine.verify_play_token(session, token):
        raise HTTPException(status_code=403, detail="invalid play token")
    if session.play_token_hash is None:
        # Legacy row: no capability was ever issued. Keep old games playable,
        # but make the exposure visible in logs.
        import logging

        logging.getLogger(__name__).warning(
            "legacy game %s mutated without a capability token", session.id
        )


async def _persist(snapshot: engine.PersistenceSnapshot) -> None:
    await asyncio.to_thread(db.persist_session, snapshot)


@router.post("/play/new")
async def new_game(body: NewGameIn, response: Response) -> dict:
    session: Session | None = None
    try:
        session = engine.create_game(body.color, body.opponent, body.strength)
        persisted = await engine.opening_reply_snapshot(session)
        await _persist(persisted)
    except engine.GameError as exc:
        if session is not None:
            await engine.discard_session(session)
        raise HTTPException(status_code=exc.status, detail=str(exc)) from None
    except Exception:
        if session is not None:
            await engine.discard_session(session)
        raise
    snap = persisted.state()
    await hub.send(f"game:{session.id}", "state", snap)
    await hub.send("lobby", "lobby", {"active_games": lobby_state()})
    if session.play_token:
        response.set_cookie(
            key=f"fsg_play_{session.id}",
            value=session.play_token,
            httponly=True,
            samesite="lax",
            secure=False,
            max_age=7 * 24 * 3600,
        )
    return {
        "game_id": session.id,
        "fen": snap["fen"],
        "orientation": session.orientation,
        "play_token": session.play_token,
    }


@router.get("/play/{gid}")
async def game_state(gid: str) -> dict:
    return _load(gid).snapshot()


@router.post("/play/{gid}/move")
async def move(gid: str, body: MoveIn, request: Request) -> dict:
    session = _load(gid)
    _require_token(session, request)
    try:
        persisted = await engine.player_move_snapshot(
            session, body.from_sq, body.to_sq, body.promotion
        )
    except engine.GameError as exc:
        raise HTTPException(status_code=exc.status, detail=str(exc)) from None
    await _persist(persisted)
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
    return snap


@router.post("/play/{gid}/undo")
async def undo(gid: str, request: Request) -> dict:
    session = _load(gid)
    _require_token(session, request)
    was_finished = session.status != "active"  # take-back resumes it -> lobby changes
    try:
        persisted = await engine.undo_snapshot(session)
    except engine.GameError as exc:
        raise HTTPException(status_code=exc.status, detail=str(exc)) from None
    await _persist(persisted)  # the cleared result state is what rehydrate trusts
    snap = persisted.state()
    await hub.send(f"game:{gid}", "state", snap)
    if was_finished and persisted.status == "active":
        await hub.send("lobby", "lobby", {"active_games": lobby_state()})
    return snap


@router.post("/play/{gid}/resign")
async def resign(gid: str, request: Request) -> dict:
    session = _load(gid)
    _require_token(session, request)
    try:
        persisted = await engine.resign_snapshot(session)
    except engine.GameError as exc:
        raise HTTPException(status_code=exc.status, detail=str(exc)) from None
    await _persist(persisted)
    snap = persisted.state()
    await hub.send(f"game:{gid}", "state", snap)
    await hub.send("lobby", "lobby", {"active_games": lobby_state()})
    return snap
