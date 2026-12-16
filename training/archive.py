"""Durable, public training-game archive.

The trainer writes selected self-play and champion-gate games into the same
SQLite archive the web app serves. Player games remain capability-protected;
these rows are intentionally public replay material.
"""
from __future__ import annotations

import re
import time
from pathlib import Path

import chess
import chess.pgn

from server.db import persist_snapshot_to
from server.persistence import DEFAULT_INITIAL_FEN, PersistenceSnapshot

_SAFE_ID = re.compile(r"[^A-Za-z0-9_.-]+")


def archive_game_id(*parts: object) -> str:
    """Stable, URL-safe id for one archived training game."""
    raw = "-".join(str(part) for part in parts if part is not None and str(part))
    return _SAFE_ID.sub("-", raw).strip("-")[:160]


def replay_moves(
    sans: list[str] | tuple[str, ...],
    initial_fen: str = DEFAULT_INITIAL_FEN,
) -> tuple[tuple[tuple[str, str, str], ...], chess.Board]:
    """Replay SAN moves into ``(san, uci, fen_after)`` rows."""
    board = chess.Board(initial_fen)
    rows: list[tuple[str, str, str]] = []
    for san in sans:
        move = board.parse_san(san)
        board.push(move)
        rows.append((san, move.uci(), board.fen()))
    return tuple(rows), board


def winner_from_result(result: str) -> str:
    if result == "1-0":
        return "white"
    if result == "0-1":
        return "black"
    return "draw"


def build_archive_pgn(
    sans: list[str] | tuple[str, ...],
    *,
    result: str,
    white: str,
    black: str,
    event: str,
    initial_fen: str = DEFAULT_INITIAL_FEN,
) -> str:
    """Render a self-contained PGN, including SetUp/FEN for opening games."""
    game = chess.pgn.Game()
    game.headers["Event"] = event
    game.headers["Site"] = "Fool's Gambit"
    game.headers["White"] = white
    game.headers["Black"] = black
    game.headers["Result"] = result
    if initial_fen != DEFAULT_INITIAL_FEN:
        game.headers["SetUp"] = "1"
        game.headers["FEN"] = initial_fen
    board = chess.Board(initial_fen)
    node = game
    for san in sans:
        move = board.parse_san(san)
        node = node.add_variation(move)
        board.push(move)
    return str(game.accept(chess.pgn.StringExporter(headers=True, variations=False, comments=False)))


def archive_game(
    *,
    db_path: str | Path,
    game_id: str,
    kind: str,
    sans: list[str] | tuple[str, ...],
    result: str,
    termination: str,
    white: str,
    black: str,
    opponent: str,
    strength: str,
    model_id: str | None,
    event: str,
    initial_fen: str = DEFAULT_INITIAL_FEN,
    created_at: float | None = None,
) -> None:
    """Persist one public training game and its move rows."""
    rows, final_board = replay_moves(sans, initial_fen)
    now = time.time() if created_at is None else created_at
    pgn = build_archive_pgn(
        sans,
        result=result,
        white=white,
        black=black,
        event=event,
        initial_fen=initial_fen,
    )
    snapshot = PersistenceSnapshot(
        game_id=game_id,
        kind=kind,
        orientation="white",
        opponent=opponent,
        strength=strength,
        status="finished",
        winner=winner_from_result(result),
        reason=termination,
        created_at=now,
        updated_at=now,
        fen=final_board.fen(),
        in_check=final_board.is_check(),
        last_move=rows[-1][1] if rows else None,
        sans=tuple(sans),
        ucis=tuple(row[1] for row in rows),
        fens=tuple(row[2] for row in rows),
        moves=rows,
        pgn=pgn,
        version=0,
        model_id=model_id,
        initial_fen=initial_fen,
    )
    persist_snapshot_to(db_path, snapshot)