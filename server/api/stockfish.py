"""Stockfish-anchored Elo estimation API."""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter

from .. import stockfish_elo
from ..stockfish_elo import StockfishEloSnapshot

router = APIRouter()


@router.get("/stockfish/elo", response_model=StockfishEloSnapshot)
def stockfish_elo_snapshot() -> dict[str, Any]:
    """Return the current Stockfish-anchored Elo estimate snapshot."""
    return stockfish_elo.snapshot()