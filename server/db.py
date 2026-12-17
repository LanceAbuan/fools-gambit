"""SQLite persistence (WAL mode, busy_timeout 5s, synchronous=NORMAL).

Games archive + full move history + arena ledger. Sync access guarded by a
lock; async endpoints call in via `asyncio.to_thread`.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import secrets
import sqlite3
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

from . import config
from .persistence import DEFAULT_INITIAL_FEN, PersistenceSnapshot


class _SnapshotSource(Protocol):
    """A live session that can produce its own persistence snapshot."""

    def persistence_snapshot(self) -> PersistenceSnapshot:
        ...


log = logging.getLogger(__name__)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS games (
  id TEXT PRIMARY KEY,
  kind TEXT NOT NULL,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL,
  persist_version INTEGER,
  orientation TEXT NOT NULL,
  opponent TEXT NOT NULL DEFAULT 'fool',
  strength TEXT NOT NULL DEFAULT 'curious',
  status TEXT NOT NULL,
  winner TEXT,
  reason TEXT,
  pgn TEXT,
  play_token_hash TEXT,
  model_id TEXT,
  client_key TEXT,
  initial_fen TEXT NOT NULL DEFAULT 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1'
);
CREATE TABLE IF NOT EXISTS moves (
  game_id TEXT NOT NULL REFERENCES games(id) ON DELETE CASCADE,
  ply INTEGER NOT NULL,
  san TEXT NOT NULL,
  uci TEXT NOT NULL,
  fen_after TEXT NOT NULL,
  PRIMARY KEY (game_id, ply)
);
CREATE TABLE IF NOT EXISTS arena_games (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  run_id TEXT NOT NULL DEFAULT '',
  regime TEXT NOT NULL DEFAULT '',
  ckpt TEXT NOT NULL,
  opponent TEXT NOT NULL DEFAULT '',
  games INTEGER NOT NULL DEFAULT 0,
  wins INTEGER NOT NULL DEFAULT 0,
  draws INTEGER NOT NULL DEFAULT 0,
  -- Nullable since the v3 migration (audit F-5): NULL = the trainer never
  -- claimed a rating for this row (non-promoted U9 candidate). The pre-U9
  -- schema coerced those to the 800.0 base, asserting unclaimed ratings.
  elo REAL,
  -- U9 additive fields: the candidate's own Glicko-2 record after the gate
  -- (NULL on pre-U9 rows, which carry no glicko keys at all).
  glicko_r REAL,
  glicko_rd REAL,
  ts REAL NOT NULL
);
-- FS-2 dedupe key: one ledger row per (checkpoint, ts), making backfill idempotent.
CREATE UNIQUE INDEX IF NOT EXISTS idx_arena_games_dedupe ON arena_games(ckpt, ts);
"""

_conn: sqlite3.Connection | None = None
_migrated = False
_lock = threading.Lock()
# Highest snapshot version written per game in this process. Guarded by
# ``_lock`` (the same lock as every tx) so a stale snapshot can never land
# after a newer one has committed.
_persist_versions: OrderedDict[str, int] = OrderedDict()
_MAX_PERSIST_VERSIONS = 4096


def _iso(ts: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ts))


def connect(path: Path | None = None) -> sqlite3.Connection:
    global _conn
    if _conn is not None:
        return _conn
    target = path or config.DB_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(target, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    # Set busy_timeout FIRST: a concurrent writer may hold the lock when the
    # journal_mode pragma runs, and the timeout applies to later pragmas too.
    conn.execute("PRAGMA busy_timeout=5000")
    conn.execute("PRAGMA journal_mode=WAL")
    # WAL's documented pairing: corruption-safe, and it drops the per-commit
    # fsync that would otherwise stall every writer queued behind the timeout.
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.executescript(_SCHEMA)
    conn.commit()
    _conn = conn
    return _conn


def tx(
    operation: Callable[[sqlite3.Connection], Any],
    *,
    on_commit: Callable[[Any], None] | None = None,
) -> Any:
    """Run operation(conn) under the lock; commit on success, rollback on error.

    ``on_commit`` runs after the commit while the lock is still held, so a
    caller can publish in-memory bookkeeping (e.g. a per-game version) in the
    same critical section as the durable write.
    """
    with _lock:
        conn = connect()
        try:
            result = operation(conn)
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        if on_commit is not None:
            on_commit(result)
        return result


def ping() -> bool:
    """Cheap DB readiness probe for health checks."""
    try:
        tx(lambda conn: conn.execute("SELECT 1").fetchone())
        return True
    except Exception:
        log.exception("database readiness probe failed")
        return False

def persisted_version(gid: str) -> int:
    """Highest committed snapshot version for ``gid`` (0 if none).

    The in-memory LRU is only a cache; the games row is the durable source of
    truth so eviction/restart cannot let a stale snapshot win.
    """
    with _lock:
        cached = _persist_versions.get(gid)
        if cached is not None:
            return cached
    try:
        row = tx(
            lambda conn: conn.execute(
                "SELECT persist_version FROM games WHERE id = ?", (gid,)
            ).fetchone()
        )
    except Exception:
        log.debug("persisted_version read failed for %s", gid, exc_info=True)
        return 0
    if row is None or row["persist_version"] is None:
        return 0
    return int(row["persist_version"])


def _upsert_game(conn: sqlite3.Connection, snap: PersistenceSnapshot) -> None:
    """Insert or update the games row in place (never delete+replace it).

    The conflict target is intentionally omitted: on the canonical schema the
    ``id`` primary key drives the update; on legacy tables without a unique
    ``id`` this degrades to the old insert behavior instead of raising a
    "does not match" error. Unlike ``INSERT OR REPLACE`` this does not delete
    the old row, so FK ``ON DELETE CASCADE`` cannot wipe move rows and the
    rowid stays stable.
    """
    conn.execute(
        "INSERT INTO games"
        " (id, kind, created_at, updated_at, persist_version, orientation,"
        " opponent, strength, status, winner, reason, pgn, play_token_hash,"
        " model_id, client_key, initial_fen)"
        " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)"
        " ON CONFLICT DO UPDATE SET"
        " kind = excluded.kind,"
        " created_at = excluded.created_at,"
        " updated_at = excluded.updated_at,"
        " persist_version = excluded.persist_version,"
        " orientation = excluded.orientation,"
        " opponent = excluded.opponent,"
        " strength = excluded.strength,"
        " status = excluded.status,"
        " winner = excluded.winner,"
        " reason = excluded.reason,"
        " pgn = excluded.pgn,"
        " play_token_hash = excluded.play_token_hash,"
        " model_id = excluded.model_id,"
        " client_key = excluded.client_key,"
        " initial_fen = excluded.initial_fen",
        (
            snap.game_id,
            snap.kind,
            _iso(snap.created_at),
            _iso(snap.updated_at),
            snap.version,
            snap.orientation,
            snap.opponent,
            snap.strength,
            snap.status,
            snap.winner,
            snap.reason,
            snap.pgn,
            snap.play_token_hash,
            snap.model_id,
            snap.client_key,
            snap.initial_fen or DEFAULT_INITIAL_FEN,
        ),
    )


def _sync_moves(
    conn: sqlite3.Connection, gid: str, moves: tuple[tuple[str, str, str], ...]
) -> None:
    """Reconcile stored rows with ``moves`` by their full common prefix.

    The previous fast path probed only the last overlapping row. A divergent
    history that happened to share that row (undo followed by a different
    line) was treated as an append/truncate, leaving an impossible move list
    in SQLite. The row count is tiny compared with the correctness cost, so
    compare the whole prefix and rewrite only the differing suffix.
    """
    stored = [
        (str(row["san"]), str(row["uci"]), str(row["fen_after"]))
        for row in conn.execute(
            "SELECT san, uci, fen_after FROM moves WHERE game_id = ? ORDER BY ply", (gid,)
        )
    ]
    prefix = 0
    for existing, incoming in zip(stored, moves):
        if existing != tuple(incoming):
            break
        prefix += 1
    if prefix < len(stored):
        conn.execute("DELETE FROM moves WHERE game_id = ? AND ply >= ?", (gid, prefix))
    if prefix < len(moves):
        conn.executemany(
            "INSERT INTO moves (game_id, ply, san, uci, fen_after) VALUES (?,?,?,?,?)",
            [(gid, ply, *moves[ply]) for ply in range(prefix, len(moves))],
        )


def persist_session(session: PersistenceSnapshot | _SnapshotSource) -> bool:
    """Write a snapshot and reject stale writers.

    Accepts the lock-captured :class:`PersistenceSnapshot` or, for backward
    compatibility with existing callers, a live ``Session`` (captured here).
    Returns True when the snapshot was applied. A snapshot whose version is
    not newer than the last one committed for the game is a stale racing
    writer (or an idempotent retry) and is skipped without touching SQLite.
    """
    if isinstance(session, PersistenceSnapshot):
        snapshot = session
    else:
        capture = getattr(session, "persistence_snapshot", None)
        if not callable(capture):
            raise TypeError("persist_session expects a PersistenceSnapshot or Session")
        snapshot = capture()

    def _op(conn: sqlite3.Connection) -> bool:
        current = _persist_versions.get(snapshot.game_id)
        # The first write for a game is always accepted (version 0 is a valid
        # caller-built snapshot); later writes must be strictly newer.
        if current is not None and snapshot.version <= current:
            log.info(
                "persist: stale snapshot for %s skipped (version %d <= %d)",
                snapshot.game_id,
                snapshot.version,
                current,
            )
            return False
        row = conn.execute(
            "SELECT persist_version FROM games WHERE id = ?", (snapshot.game_id,)
        ).fetchone()
        if row is not None and row["persist_version"] is not None:
            db_version = int(row["persist_version"])
            if snapshot.version <= db_version:
                log.info(
                    "persist: stale snapshot for %s skipped against DB "
                    "(version %d <= %d)",
                    snapshot.game_id,
                    snapshot.version,
                    db_version,
                )
                return False
        _upsert_game(conn, snapshot)
        _sync_moves(conn, snapshot.game_id, snapshot.moves)
        return True

    def _committed(applied: bool) -> None:
        if applied:
            _persist_versions[snapshot.game_id] = snapshot.version
            _persist_versions.move_to_end(snapshot.game_id)
            while len(_persist_versions) > _MAX_PERSIST_VERSIONS:
                _persist_versions.popitem(last=False)

    return bool(tx(_op, on_commit=_committed))


def persist_snapshot(snapshot: PersistenceSnapshot | _SnapshotSource) -> bool:
    """Alias for :func:`persist_session`."""
    return persist_session(snapshot)


def persist_snapshot_to(path: str | Path, snapshot: PersistenceSnapshot) -> None:
    """Write one immutable snapshot to an explicit DB path.

    Training uses this for archived self-play/champion games so the write
    lands beside the run's data even when the web process has already opened
    the default database. The write is idempotent (upsert + move-suffix
    reconciliation) and does not participate in the web process's in-memory
    stale-version map.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(target, check_same_thread=False)
    try:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout=5000")
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA foreign_keys=ON")
        conn.executescript(_SCHEMA)
        _ensure_game_columns(conn)
        _upsert_game(conn, snapshot)
        _sync_moves(conn, snapshot.game_id, snapshot.moves)
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def list_games(kind: str | None, limit: int) -> list[dict[str, Any]]:
    def _op(conn: sqlite3.Connection) -> list[dict[str, Any]]:
        # `game_id` is an additive alias of the pinned §14.0 `id` field so the
        # web client's GameArchiveEntry (which speaks `game_id`) can align.
        sql = (
            "SELECT g.id, g.id AS game_id, g.kind, g.created_at, g.updated_at,"
            " g.orientation, g.opponent, g.status, g.winner, g.reason,"
            " g.reason AS termination, g.model_id,"
            " CASE g.winner WHEN 'white' THEN '1-0' WHEN 'black' THEN '0-1'"
            " WHEN 'draw' THEN '1/2-1/2' ELSE NULL END AS result,"
            " (SELECT COUNT(*) FROM moves m WHERE m.game_id = g.id) AS plies"
            " FROM games g"
        )
        params: list[Any] = []
        if kind:
            sql += " WHERE g.kind = ?"
            params.append(kind)
        sql += " ORDER BY g.updated_at DESC LIMIT ?"
        params.append(limit)
        return [dict(row) for row in conn.execute(sql, params)]

    return tx(_op)


def moves_for(gid: str) -> tuple[list[str], str] | None:
    """Replay data for archived games: (sans, orientation) or None if unknown."""

    def _op(conn: sqlite3.Connection) -> tuple[list[str], str] | None:
        game = conn.execute("SELECT orientation FROM games WHERE id = ?", (gid,)).fetchone()
        if game is None:
            return None
        rows = conn.execute(
            "SELECT san FROM moves WHERE game_id = ? ORDER BY ply", (gid,)
        ).fetchall()
        return [row["san"] for row in rows], game["orientation"]

    return tx(_op)


def public_game_replay(gid: str) -> dict[str, Any] | None:
    """Public replay payload for training games, or None for private/unknown ids.

    Player games stay capability-protected; only curated public training kinds
    are exposed through this read-only archive path.
    """

    def _op(conn: sqlite3.Connection) -> dict[str, Any] | None:
        game = conn.execute(
            "SELECT id, kind, created_at, updated_at, orientation, opponent,"
            " status, winner, reason, pgn, model_id, initial_fen"
            " FROM games WHERE id = ?",
            (gid,),
        ).fetchone()
        if game is None or str(game["kind"]) not in ("selfplay", "champion"):
            return None
        moves = [
            {
                "ply": int(row["ply"]),
                "san": str(row["san"]),
                "uci": str(row["uci"]),
                "fen_after": str(row["fen_after"]),
            }
            for row in conn.execute(
                "SELECT ply, san, uci, fen_after FROM moves"
                " WHERE game_id = ? ORDER BY ply",
                (gid,),
            )
        ]
        winner = game["winner"]
        result = (
            "1-0" if winner == "white"
            else "0-1" if winner == "black"
            else "1/2-1/2" if winner == "draw"
            else None
        )
        return {
            "game_id": str(game["id"]),
            "kind": str(game["kind"]),
            "created_at": str(game["created_at"]),
            "updated_at": str(game["updated_at"]),
            "orientation": str(game["orientation"]),
            "opponent": str(game["opponent"]),
            "model_id": game["model_id"],
            "status": str(game["status"]),
            "winner": winner,
            "result": result,
            "termination": game["reason"],
            "initial_fen": str(game["initial_fen"] or DEFAULT_INITIAL_FEN),
            "pgn": game["pgn"],
            "moves": moves,
        }

    return tx(_op)


# ---------------------------------------------------------------------------
# Schema migration (run from the app lifespan — never from connect(), so
# merely importing this package, e.g. during test collection against the
# live DB, cannot mutate anything).
#
# v1 → v2 is a pure ADD COLUMN; v2 → v3 rebuilds ``arena_games`` in place.
# The rebuild is still startup-only, transactional (DDL rolls back with the
# tx), row- and id-preserving, and idempotent (the PRAGMA check makes a
# second run a no-op).
# ---------------------------------------------------------------------------

# v3 shape of arena_games (mirrors _SCHEMA; kept as a template so the rebuild
# and the fresh-database path cannot drift apart).
_ARENA_V3_DDL = """
CREATE TABLE {name} (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  run_id TEXT NOT NULL DEFAULT '',
  regime TEXT NOT NULL DEFAULT '',
  ckpt TEXT NOT NULL,
  opponent TEXT NOT NULL DEFAULT '',
  games INTEGER NOT NULL DEFAULT 0,
  wins INTEGER NOT NULL DEFAULT 0,
  draws INTEGER NOT NULL DEFAULT 0,
  elo REAL,
  glicko_r REAL,
  glicko_rd REAL,
  ts REAL NOT NULL
)
"""

_ARENA_RATING_COLUMNS = ("elo", "glicko_r", "glicko_rd")


def _add_game_column(conn: sqlite3.Connection, name: str, definition: str) -> None:
    """Add one games column, tolerating a concurrent migrator winning the race."""
    try:
        conn.execute(f"ALTER TABLE games ADD COLUMN {definition}")
    except sqlite3.OperationalError as exc:
        if "duplicate column name" not in str(exc).lower():
            raise
        return
    log.info("db migration: games.%s column added", name)


def _ensure_game_columns(conn: sqlite3.Connection) -> None:
    """Add columns introduced after the original games table (race-safe)."""
    columns = {str(row["name"]) for row in conn.execute("PRAGMA table_info(games)")}
    if "strength" not in columns:
        _add_game_column(conn, "strength", "strength TEXT NOT NULL DEFAULT 'curious'")
    if "play_token_hash" not in columns:
        _add_game_column(conn, "play_token_hash", "play_token_hash TEXT")
    if "model_id" not in columns:
        _add_game_column(conn, "model_id", "model_id TEXT")
    if "initial_fen" not in columns:
        _add_game_column(
            conn,
            "initial_fen",
            f"initial_fen TEXT NOT NULL DEFAULT '{DEFAULT_INITIAL_FEN}'",
        )
    if "client_key" not in columns:
        _add_game_column(conn, "client_key", "client_key TEXT")
    if "persist_version" not in columns:
        _add_game_column(conn, "persist_version", "persist_version INTEGER")


def migrate() -> None:
    """Apply schema migrations to a pre-existing database (idempotent).

    v1 → v2: ``games.strength`` records the opponent's skill preset so sessions
    rehydrate faithfully after a restart. Existing rows backfill with the
    default ``'curious'``; fresh databases already create the column.

    v2 → v3 (audit F-5 + U9): ``arena_games.elo`` becomes nullable — NULL
    means the trainer never claimed a rating for that row (non-promoted
    candidate) — and additive ``glicko_r``/``glicko_rd`` columns store the
    candidate's Glicko-2 record. SQLite cannot drop a NOT NULL constraint in
    place, so the table is rebuilt (copy with ids → drop → rename → reindex);
    values are preserved verbatim, including previously coerced 800.0s, which
    the next :func:`backfill_arena` reconcile re-stamps from the ledger file.
    """
    global _migrated
    if _migrated:
        return

    def _op(conn: sqlite3.Connection) -> None:
        _ensure_game_columns(conn)
        # SRV-001: legacy active games predate capability tokens. Give each a
        # random, unrecoverable hash so the old NULL-means-open bypass is
        # closed. The owner recovers access via the admin-authenticated
        # token-rotation endpoint; no raw token is written here.
        legacy_ids = [
            str(row["id"])
            for row in conn.execute(
                "SELECT id FROM games"
                " WHERE play_token_hash IS NULL AND status = 'active'"
            )
        ]
        for legacy_id in legacy_ids:
            conn.execute(
                "UPDATE games SET play_token_hash = ? WHERE id = ?",
                (
                    hashlib.sha256(secrets.token_bytes(32)).hexdigest(),
                    legacy_id,
                ),
            )
        if legacy_ids:
            log.info(
                "db migration: backfilled %d legacy active game token(s);"
                " admin token rotation is now required",
                len(legacy_ids),
            )
        _migrate_arena_nullability(conn)

    tx(_op)
    _migrated = True


def _migrate_arena_nullability(conn: sqlite3.Connection) -> None:
    """v2 → v3 rebuild of ``arena_games`` when its schema predates U9/F-5.

    No-op when the table already has the v3 shape (nullable ``elo`` + glicko
    columns), which covers fresh databases and every run after the first.
    """
    info = {str(row["name"]): row for row in conn.execute("PRAGMA table_info(arena_games)")}
    if not info:
        return  # no table (connect() always creates it first; defensive only)
    elo_nullable = "elo" in info and not info["elo"]["notnull"]
    has_glicko = "glicko_r" in info and "glicko_rd" in info
    if elo_nullable and has_glicko:
        return
    carried = "id, run_id, regime, ckpt, opponent, games, wins, draws, elo, ts"
    if has_glicko:  # legacy rebuild never hits this; keeps the copy total anyway
        carried = "id, run_id, regime, ckpt, opponent, games, wins, draws, elo, glicko_r, glicko_rd, ts"
    conn.execute("SAVEPOINT arena_nullability")
    try:
        conn.execute("DROP TABLE IF EXISTS arena_games_v3")
        conn.execute(_ARENA_V3_DDL.format(name="arena_games_v3"))
        conn.execute(f"INSERT INTO arena_games_v3 ({carried}) SELECT {carried} FROM arena_games")
        conn.execute("DROP TABLE arena_games")
        conn.execute("ALTER TABLE arena_games_v3 RENAME TO arena_games")
        # DROP TABLE took the old dedupe index with it; restore it under its
        # canonical name (connect()'s IF NOT EXISTS then stays a no-op).
        conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_arena_games_dedupe ON arena_games(ckpt, ts)")
        conn.execute("RELEASE arena_nullability")
    except Exception:
        conn.execute("ROLLBACK TO arena_nullability")
        conn.execute("RELEASE arena_nullability")
        raise
    log.info(
        "db migration: arena_games rebuilt with nullable elo + glicko_r/glicko_rd"
        " (%d row(s) preserved)", conn.execute("SELECT COUNT(*) FROM arena_games").fetchone()[0],
    )


def downgrade_arena() -> None:
    """Rollback path for the v2 → v3 arena migration (ops runbook / tests).

    Rebuilds the pre-U9 schema (``elo REAL NOT NULL DEFAULT 800.0``, no glicko
    columns), coercing NULL ratings back to the 800.0 base — the old, dishonest
    behavior this migration removed. Rows, ids and the dedupe index survive.
    """
    global _migrated
    old_ddl = (
        "CREATE TABLE {name} ("
        " id INTEGER PRIMARY KEY AUTOINCREMENT,"
        " run_id TEXT NOT NULL DEFAULT '',"
        " regime TEXT NOT NULL DEFAULT '',"
        " ckpt TEXT NOT NULL,"
        " opponent TEXT NOT NULL DEFAULT '',"
        " games INTEGER NOT NULL DEFAULT 0,"
        " wins INTEGER NOT NULL DEFAULT 0,"
        " draws INTEGER NOT NULL DEFAULT 0,"
        " elo REAL NOT NULL DEFAULT 800.0,"
        " ts REAL NOT NULL)"
    )

    def _op(conn: sqlite3.Connection) -> None:
        info = {str(row["name"]) for row in conn.execute("PRAGMA table_info(arena_games)")}
        if not info:
            return
        conn.execute("SAVEPOINT arena_downgrade")
        try:
            conn.execute("DROP TABLE IF EXISTS arena_games_v2down")
            conn.execute(old_ddl.format(name="arena_games_v2down"))
            conn.execute(
                "INSERT INTO arena_games_v2down (id, run_id, regime, ckpt, opponent,"
                " games, wins, draws, elo, ts)"
                " SELECT id, run_id, regime, ckpt, opponent, games, wins, draws,"
                " COALESCE(elo, 800.0), ts FROM arena_games"
            )
            conn.execute("DROP TABLE arena_games")
            conn.execute("ALTER TABLE arena_games_v2down RENAME TO arena_games")
            conn.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS idx_arena_games_dedupe ON arena_games(ckpt, ts)"
            )
            conn.execute("RELEASE arena_downgrade")
        except Exception:
            conn.execute("ROLLBACK TO arena_downgrade")
            conn.execute("RELEASE arena_downgrade")
            raise
        log.info("db downgrade: arena_games restored to NOT NULL elo (NULLs -> 800.0 base)")

    tx(_op)
    _migrated = False


# ---------------------------------------------------------------------------
# Session rehydration (restart resilience): raw restore sources for engine.py,
# which owns the chess-level replay/validation.
# ---------------------------------------------------------------------------

RestoreSource = tuple[dict[str, Any], list[str]]  # (games row, ordered UCIs)

_GAME_COLUMNS = (
    "id, kind, created_at, updated_at, persist_version, orientation, opponent, strength,"
    " status, winner, reason, play_token_hash, model_id, client_key"
)


def _restore_source(conn: sqlite3.Connection, row: sqlite3.Row) -> RestoreSource:
    """(games row dict, ordered UCIs) for a single game row."""
    ucis = [
        str(m["uci"])
        for m in conn.execute("SELECT uci FROM moves WHERE game_id = ? ORDER BY ply", (row["id"],))
    ]
    return dict(row), ucis


def restore_active() -> dict[str, RestoreSource]:
    """Rehydration sources for every still-``active`` game row, oldest first.

    Duplicate ``game_id`` rows (possible only in legacy tables created before
    the primary key existed) are deduplicated first-wins with a warning.
    Self-migrating so a restore never reads a schema it did not ensure.
    """
    migrate()

    def _op(conn: sqlite3.Connection) -> dict[str, RestoreSource]:
        out: dict[str, RestoreSource] = {}
        rows = conn.execute(
            f"SELECT {_GAME_COLUMNS} FROM games WHERE status = 'active' ORDER BY rowid"
        ).fetchall()
        for row in rows:
            gid = str(row["id"])
            if gid in out:
                log.warning("db restore: duplicate games row for %s; keeping the first", gid)
                continue
            out[gid] = _restore_source(conn, row)
        return out

    return tx(_op)


def restore_one(gid: str) -> RestoreSource | None:
    """Rehydration source for one game (any status), or None when unknown.

    Self-migrating (idempotent, one PRAGMA check) so a lazy rehydrate on a
    legacy database works even if the lifespan has not run in this process.
    """
    migrate()

    def _op(conn: sqlite3.Connection) -> RestoreSource | None:
        row = conn.execute(
            f"SELECT {_GAME_COLUMNS} FROM games WHERE id = ?", (gid,)
        ).fetchone()
        if row is None:
            return None
        return _restore_source(conn, row)

    return tx(_op)


def capability_for_game(gid: str) -> tuple[str, str | None] | None:
    """Lightweight (kind, play_token_hash) lookup for auth-before-rehydrate."""
    migrate()

    def _op(conn: sqlite3.Connection) -> tuple[str, str | None] | None:
        row = conn.execute(
            "SELECT kind, play_token_hash FROM games WHERE id = ?", (gid,)
        ).fetchone()
        if row is None:
            return None
        return str(row["kind"] or ""), row["play_token_hash"]

    return tx(_op)


def reset_for_tests() -> None:
    global _conn, _migrated
    with _lock:
        if _conn is not None:
            _conn.close()
            _conn = None
        _persist_versions.clear()
        _migrated = False


# ---------------------------------------------------------------------------
# Arena ledger (FS-2): SQLite mirror of data/arena.jsonl + per-regime Elo.
# ---------------------------------------------------------------------------

_SQLITE_INT_MIN = -(2**63)
_SQLITE_INT_MAX = 2**63 - 1


def _arena_int(value: Any, default: int = 0) -> int:
    """Coerce a ledger integer, rejecting values outside SQLite's 64-bit range."""
    if value is None or value == "":
        return default
    try:
        result = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("non-integer ledger field") from exc
    if result < _SQLITE_INT_MIN or result > _SQLITE_INT_MAX:
        raise ValueError("out-of-range ledger integer")
    return result


def _arena_float(value: Any, default: float | None) -> float | None:
    """Coerce a ledger float, rejecting overflow and non-finite values."""
    if value is None:
        return default
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("non-numeric ledger field") from exc
    if not math.isfinite(result):
        raise ValueError("non-finite ledger field")
    return result


def backfill_arena(path: Path | None = None) -> int:
    """Idempotent import of the training JSONL ledger into ``arena_games``.

    Safe to run at every startup AND on the periodic backfill tick while the
    server is up (the trainer appends ledger rows continuously; a
    startup-only import was the stale-leaderboard defect). Two halves:

    1. **Insert** every readable line with ``INSERT OR IGNORE`` against the
       UNIQUE ``(ckpt, ts)`` index — a natural row key, so re-running after a
       restart (double boot) or on the periodic tick inserts nothing twice.
    2. **Reconcile ratings**: the ledger file is the source of truth, so
       drifted rating fields (``elo``, ``glicko_r``, ``glicko_rd``) are
       re-stamped from the file. This repairs rows mirrored by the pre-U9
       importer, which coerced honest ``elo: null`` rows to the 800.0 base
       (audit F-5). All other columns are append-only provenance the trainer
       never rewrites and cannot drift. The null-safe ``IS NOT`` guard makes
       the update a no-op on already-honest rows.

    Row-shape tolerance (the live file mixes formats): pre-U9 rows (numeric
    ``elo``, no glicko keys — what the RUNNING trainer still writes), U9 rows
    (``elo: null`` for non-promoted candidates + additive ``glicko_r`` /
    ``glicko_rd``), corrupt/malformed lines (skipped, never fatal). Returns
    the number of rows actually added.
    """
    source = path or config.ARENA_LEDGER_PATH
    if not source.is_file():
        return 0
    try:
        ledger_text = source.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        log.warning("arena backfill: cannot read %s: %s", source, exc)
        return 0
    rows: list[tuple[str, str, str, str, int, int, int, float | None, float | None, float | None, float]] = []
    for line in ledger_text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            entry = json.loads(line)
        except ValueError:
            log.warning("arena backfill: skipping corrupt line in %s", source)
            continue
        if not isinstance(entry, dict) or "checkpoint" not in entry or "ts" not in entry:
            log.warning("arena backfill: skipping malformed entry in %s", source)
            continue
        try:
            # Honest parse (audit F-5): missing or null `elo` stays None — the
            # trainer claims no rating for non-promoted candidates. The old
            # `float(entry.get("elo", 800.0) or 800.0)` coerced both to base.
            rows.append(
                (
                    str(entry.get("run_id", "")),
                    str(entry.get("regime", "")),
                    str(entry.get("checkpoint", "")),
                    str(entry.get("opponent", "")),
                    _arena_int(entry.get("games", 0)),
                    _arena_int(entry.get("wins", 0)),
                    _arena_int(entry.get("draws", 0)),
                    _arena_float(entry.get("elo"), None),
                    _arena_float(entry.get("glicko_r"), None),
                    _arena_float(entry.get("glicko_rd"), None),
                    _arena_float(entry.get("ts", 0.0), 0.0) or 0.0,
                )
            )
        except (TypeError, ValueError, OverflowError):
            log.warning("arena backfill: skipping non-numeric field in %s", source)
            continue

    def _op(conn: sqlite3.Connection) -> int:
        # Per-row execution isolates a malformed/out-of-range row so one bad
        # ledger line can never abort the whole startup/periodic backfill.
        added = 0
        for row in rows:
            try:
                inserted = conn.execute(
                    "INSERT OR IGNORE INTO arena_games"
                    " (run_id, regime, ckpt, opponent, games, wins, draws, elo, glicko_r, glicko_rd, ts)"
                    " VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                    row,
                )
                added += max(inserted.rowcount, 0)
            except (sqlite3.Error, OverflowError, ValueError) as exc:
                log.warning("arena backfill: skipping unstoreable row in %s (%s)", source, exc)
        # Rating reconcile: re-stamp drifted rating fields from the file
        # (tuple indices: ckpt=2, elo=7, glicko_r=8, glicko_rd=9, ts=10).
        drifted = 0
        for row in rows:
            try:
                reconciled = conn.execute(
                    "UPDATE arena_games SET elo = ?, glicko_r = ?, glicko_rd = ?"
                    " WHERE ckpt = ? AND ts = ?"
                    " AND (elo IS NOT ? OR glicko_r IS NOT ? OR glicko_rd IS NOT ?)",
                    (row[7], row[8], row[9], row[2], row[10], row[7], row[8], row[9]),
                )
                drifted += max(reconciled.rowcount, 0)
            except (sqlite3.Error, OverflowError, ValueError) as exc:
                log.warning("arena backfill: skipping unverifiable row in %s (%s)", source, exc)
        if drifted:
            log.info("arena backfill: reconciled %d drifted rating row(s) from %s", drifted, source)
        return added

    added = tx(_op)
    if added:
        log.info("arena backfill: %d new row(s) from %s", added, source)
    return added


def list_arena_games(limit: int) -> list[dict[str, Any]]:
    """Arena ledger rows (newest first) served by ``GET /api/games?kind=arena``.

    ``elo`` is the trainer's own rating claim (None when it claimed none);
    ``glicko_r``/``glicko_rd`` are the U9 additive Glicko fields (None on
    pre-U9 rows).
    """
    rows: list[dict[str, Any]] = []

    def _op(conn: sqlite3.Connection) -> None:
        cursor = conn.execute(
            "SELECT run_id, regime, ckpt, opponent, games, wins, draws,"
            " (games - wins - draws) AS losses, elo,"
            " glicko_r, glicko_rd, ts,"
            " CASE WHEN elo IS NOT NULL THEN 1 ELSE 0 END AS promoted"
            " FROM arena_games ORDER BY ts DESC, id DESC LIMIT ?",
            (limit,),
        )
        for row in cursor:
            item = dict(row) | {"kind": "arena"}
            item["promoted"] = bool(item.get("promoted"))
            rows.append(item)

    tx(_op)
    return rows


def elo_by_regime() -> dict[str, dict[str, float | None]]:
    """Per-regime checkpoint rating map from the mirrored ledger rows.

    Latest recorded rating claim per checkpoint (rows replayed oldest →
    newest, last write wins). ``None`` = the trainer never claimed a rating
    for that checkpoint's latest row (U9 non-promoted candidate) — served
    as null, never coerced to base. Note: this is the *recorded-claims*
    view of the mirror; ``/api/metrics`` derives ``elo_by_regime`` from the
    ledger replay instead (see :mod:`server.arena` for that choice).
    """

    def _op(conn: sqlite3.Connection) -> dict[str, dict[str, float | None]]:
        out: dict[str, dict[str, float | None]] = {}
        for row in conn.execute(
            "SELECT regime, ckpt, elo, ts, id FROM arena_games ORDER BY ts, id"
        ):
            rating: float | None = None if row["elo"] is None else float(row["elo"])
            out.setdefault(row["regime"], {})[row["ckpt"]] = rating
        return out

    return tx(_op)
