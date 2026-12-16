"""Detached overnight launcher for the current night-v2 run.

Environment overrides:
  FSG_RUN_ID            run id (default: night-v2-2026-12-09d)
  FSG_SIMS              self-play MCTS simulations (default: 100)
  FSG_PARALLEL_GAMES    concurrent self-play games (default: 32)
  FSG_ARCHIVE_GAMES     1/0, public training-game archive (default: 1)
  FSG_ARCHIVE_DB        optional explicit archive DB path
"""
from __future__ import annotations

import logging
import os
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.pipeline import NIGHT_V2_PROFILE, run_training


def _int_env(name: str, default: int) -> int:
    raw = os.environ.get(name)
    return default if raw is None else int(raw)


def _bool_env(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in {"0", "false", "no", "off"}


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    run_id = os.environ.get("FSG_RUN_ID", "night-v2-2026-12-09d")
    archive_db = os.environ.get("FSG_ARCHIVE_DB")
    profile = replace(
        NIGHT_V2_PROFILE,
        selfplay_backend="python",
        sims=_int_env("FSG_SIMS", 100),
        parallel_games=_int_env("FSG_PARALLEL_GAMES", 32),
        archive_games=_bool_env("FSG_ARCHIVE_GAMES", True),
        archive_db_path=archive_db,
    )
    summary = run_training(
        profile,
        run_id=run_id,
        base_dir=ROOT / "runs",
        data_dir=ROOT / "data",
        replay_backend="engine",
        resume=True,
    )
    print(
        f"RUN COMPLETE: {summary.run_id} iterations={summary.iterations_completed} "
        f"steps={summary.steps} games={summary.games_played} "
        f"champion={summary.champion} elo={summary.elo}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())