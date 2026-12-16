"""Games archive: listing + PGN export — §14.0 pinned contract."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import PlainTextResponse

from .. import db, engine
from .auth import require_play_token

router = APIRouter()


@router.get("/games")
def list_games(kind: str | None = None, limit: int = 50) -> dict:
    capped = max(1, min(limit, 200))
    if kind == "arena":
        # FS-2: arena ledger rows live in their own table (different shape than play games).
        return {"games": db.list_arena_games(capped)}
    return {"games": db.list_games(kind, capped)}


@router.get("/games/{gid}/replay")
def game_replay(gid: str) -> dict:
    """Public read-only replay for training/self-play/champion games.

    Player games remain capability-protected and are not exposed here.
    """
    replay = db.public_game_replay(gid)
    if replay is None:
        raise HTTPException(status_code=404, detail=f"game {gid} not found")
    return replay


@router.get("/games/{gid}/pgn")
async def game_pgn(gid: str, request: Request) -> PlainTextResponse:
    """Private PGN export: the game capability is required.

    The archive listing is intentionally public metadata; the full game record
    is not. Unknown/corrupt games 404 rather than exposing a replay without an
    authenticated session.
    """
    try:
        session = await engine.aget_session(gid)
    except engine.NotFound:
        raise HTTPException(status_code=404, detail=f"game {gid} not found") from None
    require_play_token(session, request)
    async with session.mutation_lock:
        require_play_token(session, request)
        pgn = session.pgn
    return PlainTextResponse(pgn, media_type="text/pgn")
