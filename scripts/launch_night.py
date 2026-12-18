"""Detached overnight launcher for the current night-v2 run.

Environment overrides:
  FSG_RUN_ID            run id (default: night-v2-2026-12-09d)
  FSG_PROFILE           night-v2 (default; resume-safe) or night-v3 (optimized)
  FSG_SIMS              self-play MCTS simulations (default: 100 for night-v2,
                        600 for night-v3)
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

from training.pipeline import NIGHT_V2_PROFILE, NIGHT_V3_PROFILE, run_training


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
    profile_name = os.environ.get("FSG_PROFILE", "night-v2")
    if profile_name == "night-v3":
        # Optimized fresh-run profile: keep 600 sims / rust_workers unless
        # explicitly overridden; EMA and reduced gate cadence come from the
        # profile itself.
        profile = replace(
            NIGHT_V3_PROFILE,
            sims=_int_env("FSG_SIMS", NIGHT_V3_PROFILE.sims),
            parallel_games=_int_env(
                "FSG_PARALLEL_GAMES", NIGHT_V3_PROFILE.parallel_games or 32
            ),
            archive_games=_bool_env("FSG_ARCHIVE_GAMES", True),
            archive_db_path=archive_db,
        )
    elif profile_name == "night-v2":
        # Resume-safe legacy launcher path for the live run.
        profile = replace(
            NIGHT_V2_PROFILE,
            selfplay_backend="python",
            sims=_int_env("FSG_SIMS", 100),
            parallel_games=_int_env("FSG_PARALLEL_GAMES", 32),
            archive_games=_bool_env("FSG_ARCHIVE_GAMES", True),
            archive_db_path=archive_db,
        )
    else:
        raise ValueError(f"unknown FSG_PROFILE: {profile_name!r}")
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