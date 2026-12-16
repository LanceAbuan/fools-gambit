"""Arena ledger (JSONL) + metrics feed writer (plan §5.1 / §14.0 contract).

`data/arena.jsonl` — one line per arena match:
    {run_id, regime, checkpoint, opponent, games, wins, draws, elo, ...}

U9 additive fields `glicko_r` / `glicko_rd` carry the candidate's own
Glicko-2 record after the gate (every gated candidate now has a rating
record, promoted or not). The `elo` field keeps meaning exactly what it
meant before (the champion lineage's post-match Elo on a promoted row,
None otherwise); readers must tolerate rows from before U9 that carry no
glicko keys at all (`recompute_glickos` and the server backfill both do).

`data/metrics.json` — flat dict consumed by the backend's `GET /api/metrics`
(server/api/train.py merges it over {elo, loss, win_rate, games_played}).
The writer is read-modify-write with an atomic replace so a concurrent reader
never sees a torn file.

Per-checkpoint Elo is recomputed from the ledger itself (§5.1: "per-checkpoint
Elo computed from the ledger") with a symmetric K-factor update from the
per-game score residual (MEAS-002); U9 adds the same replay for Glicko-2
records (`recompute_glickos`),
which also applies the one-period RD decay to every lineage a row's rating
period leaves inactive.
"""
from __future__ import annotations

import json
import logging
import os
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .durability import fsync_directory
from .glicko import GlickoRating, rate_inactive, rate_player

log = logging.getLogger(__name__)

LEDGER_FILENAME = "arena.jsonl"
METRICS_FILENAME = "metrics.json"

# Process-wide per-file lock: separate ArenaLedger/MetricsWriter instances for
# the same path must serialize read-modify-write and dedupe checks too.
_FILE_LOCKS: dict[str, threading.Lock] = {}
_FILE_LOCKS_GUARD = threading.Lock()


def _file_lock(path: Path) -> threading.Lock:
    key = str(path.resolve())
    with _FILE_LOCKS_GUARD:
        lock = _FILE_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _FILE_LOCKS[key] = lock
        return lock


@dataclass(frozen=True)
class LedgerEntry:
    """One arena result line. Required keys per §5.1 + provenance extras.

    `kind` mirrors the SQLite `games.kind` column (§5.1): "arena" for a real
    candidate-vs-champion match, "baseline" for the first-checkpoint seed row
    (no games played). Slice 2's SQLite migration inserts these rows 1:1 with
    `kind='arena'`.
    """

    run_id: str
    regime: str
    checkpoint: str
    opponent: str
    games: int
    wins: int
    draws: int
    # None = no rating claim (audit F-5): a fresh checkpoint is an unrated
    # candidate until it promotes. The SQLite mirror (server/db.py) defaults
    # None to base because of its NOT NULL schema; the JSONL source of truth
    # carries no claim.
    elo: float | None
    # U9 additive fields: the candidate's own Glicko-2 record after the gate,
    # written for promoted AND held candidates alike (a held candidate now
    # has a rating record even though `elo` stays None). None on pre-U9 rows.
    glicko_r: float | None = None
    glicko_rd: float | None = None
    kind: str = "arena"
    losses: int = 0
    promoted: bool = False
    # WP6 additive fields: the confirmation stage's own W/D/L when it ran.
    # The main games/wins/draws/losses fields remain the screen match so
    # existing readers/rating replays are unchanged; these fields let a
    # promotion be replayed from the ledger with finalize_promotion().
    confirm_games: int = 0
    confirm_wins: int = 0
    confirm_draws: int = 0
    confirm_losses: int = 0
    # Durable gate provenance: the opening FENs actually played (screen and
    # confirmation) so replays do not depend on the rotating training journal.
    openings: list[str] = field(default_factory=list)
    confirm_openings: list[str] = field(default_factory=list)
    ts: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


class ArenaLedger:
    """Append-only JSONL arena ledger with a reader for Elo recomputation."""

    def __init__(self, path: Path | str = Path("data") / LEDGER_FILENAME) -> None:
        self.path = Path(path)

    def append(self, entry: LedgerEntry) -> None:
        """Append one match line unless an identical row is already present.

        A crash after the gate but before the resumable state save makes
        the run replay the same iteration. Without this guard the ledger
        gains a duplicate/conflicting row and Elo/Glicko recomputation
        double-counts the match.
        """
        self.path.parent.mkdir(parents=True, exist_ok=True)
        key = (
            entry.run_id,
            entry.checkpoint,
            entry.opponent,
            entry.games,
            entry.wins,
            entry.draws,
            entry.losses,
            entry.promoted,
            entry.confirm_games,
            entry.confirm_wins,
            entry.confirm_draws,
            entry.confirm_losses,
        )
        with _file_lock(self.path):
            for row in self.read():
                if (
                    row.get("run_id"),
                    row.get("checkpoint"),
                    row.get("opponent"),
                    row.get("games"),
                    row.get("wins"),
                    row.get("draws"),
                    row.get("losses"),
                    row.get("promoted"),
                    row.get("confirm_games", 0),
                    row.get("confirm_wins", 0),
                    row.get("confirm_draws", 0),
                    row.get("confirm_losses", 0),
                ) == key:
                    return
            line = json.dumps(entry.to_dict(), sort_keys=True)
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            fsync_directory(self.path.parent)
        elo_text = "none" if entry.elo is None else f"{entry.elo:.1f}"
        log.info("[LEDGER] %s: %s vs %s -> elo %s", self.path, entry.checkpoint, entry.opponent, elo_text)

    def read(self) -> list[dict[str, object]]:
        """All recorded entries in order; unreadable/corrupt lines are skipped."""
        if not self.path.exists():
            return []
        entries: list[dict[str, object]] = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
            except ValueError:
                log.warning("[LEDGER] skipping corrupt line in %s", self.path)
                continue
            if isinstance(data, dict):
                entries.append(data)
        return entries


def recompute_elos(
    entries: list[dict[str, object]],
    base_elo: float = 800.0,
    k_factor: float = 32.0,
) -> dict[str, float]:
    """Replay the ledger chronologically and return per-checkpoint Elo.

    A checkpoint's first appearance starts at `base_elo`; each match applies a
    symmetric K-factor update from the per-game score residual
    ``wins + 0.5*draws - games*expected`` (MEAS-002), so match size scales
    the update rather than only the recorded score rate.
    """
    elos: dict[str, float] = {}
    for entry in entries:
        candidate = str(entry.get("checkpoint", ""))
        opponent = str(entry.get("opponent", ""))
        games = int(entry.get("games", 0) or 0)
        if not candidate or games <= 0 or opponent in ("none", "") or candidate == opponent:
            # Baseline/self-play rows carry no head-to-head information; seed
            # the rating only (same tolerance as recompute_glickos).
            if candidate and candidate not in elos:
                elos[candidate] = base_elo
            continue
        wins = float(entry.get("wins", 0) or 0)
        draws = float(entry.get("draws", 0) or 0)
        score = wins + 0.5 * draws
        cand_elo = elos.get(candidate, base_elo)
        opp_elo = elos.get(opponent, base_elo)
        expected = 1.0 / (1.0 + 10.0 ** ((opp_elo - cand_elo) / 400.0))
        delta = k_factor * (score - games * expected)
        elos[candidate] = cand_elo + delta
        elos[opponent] = opp_elo - delta
    return elos


def recompute_glickos(
    entries: list[dict[str, object]],
    initial: GlickoRating | None = None,
) -> dict[str, GlickoRating]:
    """Replay the ledger chronologically into per-checkpoint Glicko records.

    Each arena row is one rating period: both parties update from the
    match's games against each other's pre-period rating, and every OTHER
    known lineage decays one period of inactivity (`rate_inactive`).
    Tolerance rules (the live ledger mixes formats):
      * pre-U9 rows carry no `kind` and no glicko keys — treated as arena
        rows when games > 0 and the opponent is real, exactly like
        `recompute_elos` treats them;
      * baseline rows (games == 0 or opponent "none"/"") only seed the
        checkpoint's record;
      * self-play rows (candidate == opponent, the pre-F-1 bug) carry no
        information — mirrored from `recompute_elos`' net-zero behavior,
        they only seed the record.
    """
    start = initial or GlickoRating()
    ratings: dict[str, GlickoRating] = {}

    def seed(tag: str) -> GlickoRating:
        return ratings.setdefault(tag, start)

    for entry in entries:
        candidate = str(entry.get("checkpoint", ""))
        opponent = str(entry.get("opponent", ""))
        games = int(entry.get("games", 0) or 0)
        if not candidate:
            continue
        if games <= 0 or opponent in ("none", "") or candidate == opponent:
            seed(candidate)
            continue
        wins = float(entry.get("wins", 0) or 0)
        draws = float(entry.get("draws", 0) or 0)
        losses = games - wins - draws
        cand_pre, opp_pre = seed(candidate), seed(opponent)
        candidate_scores = [1.0] * int(wins) + [0.5] * int(draws) + [0.0] * max(int(losses), 0)
        champion_scores = [1.0 - s for s in candidate_scores]
        ratings[candidate] = rate_player(cand_pre, [(opp_pre, s) for s in candidate_scores])
        ratings[opponent] = rate_player(opp_pre, [(cand_pre, s) for s in champion_scores])
        for tag, rating in ratings.items():
            if tag not in (candidate, opponent):
                ratings[tag] = rate_inactive(rating)
    return ratings


class MetricsWriter:
    """Read-modify-write the flat metrics dict the backend feeds on.

    Required keys per the pinned contract: `elo`, `loss`, `win_rate`,
    `games_played`. Extra keys (per-checkpoint Elo map, champion tag, regime)
    pass through untouched by the server merge.
    """

    def __init__(self, path: Path | str = Path("data") / METRICS_FILENAME) -> None:
        self.path = Path(path)

    def _read_existing(self) -> dict[str, object]:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def update(self, **metrics: object) -> dict[str, object]:
        """Merge `metrics` into the file atomically; returns the new content.

        Explicit ``None`` values are written as JSON null so a retraction
        (e.g. a metric that is no longer meaningful) cannot leave a stale
        number behind.
        """
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Unique temp sibling + per-file lock: concurrent writers must neither
        # truncate each other's temp file nor lose a read-modify-write update.
        tmp_path = self.path.with_name(
            f".{self.path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
        )
        with _file_lock(self.path):
            merged = self._read_existing()
            merged.update(metrics)
            merged["updated_at"] = time.time()
            try:
                with open(tmp_path, "w", encoding="utf-8") as handle:
                    handle.write(json.dumps(merged, indent=2))
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(tmp_path, self.path)
                fsync_directory(self.path.parent)
            finally:
                tmp_path.unlink(missing_ok=True)
        log.info("[METRICS] %s updated: elo=%s win_rate=%s games=%s",
                 self.path, merged.get("elo"), merged.get("win_rate"), merged.get("games_played"))
        return merged

    def read(self) -> dict[str, object]:
        return self._read_existing()
