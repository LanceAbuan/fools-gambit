"""Opt-in engine run planning (Phase F): `python scripts/train_engine.py`.

The new engine path is opt-in only. Without ``--engine-v2`` this command
refuses to run; with it, ``--dry-run`` builds and prints the engine run
plan plus the shadow fixture it expands to. No training is wired yet
(Phase F-2); ``run_training`` remains the default path.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# `python scripts/train_engine.py` puts scripts/ on sys.path, not the repo
# root — make `training` resolvable.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.engine.plan import RunPlan, build_fixture


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Opt-in engine run planning (Phase F)")
    parser.add_argument(
        "--engine-v2",
        action="store_true",
        help="explicitly opt in to the engine path (required)",
    )
    parser.add_argument("--run-id", default="engine-dry-run")
    parser.add_argument("--iterations", type=int, default=2)
    parser.add_argument("--games-per-iteration", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print the engine run plan + shadow fixture and exit",
    )
    args = parser.parse_args(argv)

    if not args.engine_v2:
        print(
            "the engine path is opt-in: pass --engine-v2 to build a plan "
            "(the default remains run_training)",
            file=sys.stderr,
        )
        return 2

    try:
        plan = RunPlan(
            run_id=args.run_id,
            iterations=args.iterations,
            games_per_iteration=args.games_per_iteration,
            seed=args.seed,
        )
    except ValueError as exc:
        print(f"invalid plan: {exc}", file=sys.stderr)
        return 2

    fixture = build_fixture(plan)
    if args.dry_run:
        print(
            json.dumps(
                {"plan": plan.to_dict(), "fixture": fixture.to_dict()},
                indent=2,
                sort_keys=True,
            )
        )
        return 0

    print(
        "the engine training path is not wired yet (Phase F-2); "
        "use --dry-run to inspect the plan",
        file=sys.stderr,
    )
    return 2


if __name__ == "__main__":
    raise SystemExit(main())