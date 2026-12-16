"""Immutable persistence snapshot shared by the engine and DB layers.

The snapshot is captured under ``Session.lock`` (see
:meth:`server.engine.Session.persistence_snapshot`) so the game header, final
board metadata, PGN, and move rows all describe one instant. It contains no
references to mutable session state and is safe to hand to a worker thread.
"""
from __future__ import annotations

from dataclasses import dataclass

DEFAULT_INITIAL_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"


@dataclass(frozen=True, slots=True)
class PersistenceSnapshot:
    """Immutable, lock-captured image of a session's durable state.

    ``version`` increases once per capture; the DB layer uses it to reject a
    stale writer that lost a race with a newer snapshot.
    """

    game_id: str
    kind: str
    orientation: str
    opponent: str
    strength: str
    status: str
    winner: str | None
    reason: str | None
    created_at: float
    updated_at: float
    fen: str
    in_check: bool
    last_move: str | None
    sans: tuple[str, ...]
    ucis: tuple[str, ...]
    fens: tuple[str, ...]
    moves: tuple[tuple[str, str, str], ...]
    pgn: str | None
    version: int = 0
    play_token_hash: str | None = None
    model_id: str | None = None
    # One-way client bucket used to enforce per-IP active-game admission after
    # a restart; never a raw address.
    client_key: str | None = None
    # Opening position for training/replay rows. None means the standard
    # initial position; live play sessions leave it unset.
    initial_fen: str | None = None

    @property
    def id(self) -> str:
        """Alias matching the ``games.id`` column."""
        return self.game_id

    @property
    def persist_version(self) -> int:
        """Alias for callers that name the version after its purpose."""
        return self.version

    @property
    def move_rows(self) -> tuple[tuple[str, str, str], ...]:
        """(san, uci, fen_after) triples in ply order."""
        return self.moves

    def record(self) -> list[tuple[str, str, str]]:
        """The same (san, uci, fen_after) rows as ``Session.record()``."""
        return list(self.moves)

    def state(self) -> dict[str, object]:
        """The §14.0 public state payload for this exact snapshot."""
        return {
            "game_id": self.game_id,
            "fen": self.fen,
            "moves": list(self.sans),
            "status": self.status,
            "winner": self.winner,
            "reason": self.reason,
            "in_check": self.in_check,
            "last_move": self.last_move,
        }