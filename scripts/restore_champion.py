"""Restore champion.json from a checkpoint + the trainer's known state.

The pointer was missing after the 2026-11-27 crash cascade (the run's state knew
champion=ckpt-002016-0642 elo=808.8, but runs/<regime>/<run>/champion.json had
been lost), so the play server had nothing to serve. This writes it back in the
exact format `pipeline._save_champion` produces.

    python scripts/restore_champion.py \
        --checkpoint runs/scratch/night-v2-2026-12-09d/checkpoints/ckpt-000288-0192.pt
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(
        "--run-root",
        default=None,
        help="directory holding champion.json; default = the REGIME dir derived "
             "from the checkpoint path (runs/<regime>), which is where the trainer "
             "writes it and where server/model_server.py scans",
    )
    parser.add_argument(
        "--elo",
        type=float,
        default=None,
        help="explicit champion Elo (supply together with --glicko-r/--glicko-rd; "
        "default derives from the arena ledger / run state)",
    )
    parser.add_argument(
        "--glicko-r",
        type=float,
        default=None,
        help="explicit Glicko rating (supply together with --elo/--glicko-rd)",
    )
    parser.add_argument(
        "--glicko-rd",
        type=float,
        default=None,
        help="explicit Glicko RD (supply together with --elo/--glicko-r)",
    )
    parser.add_argument("--run-id", default="night-v2-2026-12-09d")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    import torch

    from training.model import ModelConfig

    ckpt = pathlib.Path(args.checkpoint).resolve()
    if not ckpt.is_file():
        print(f"checkpoint not found: {ckpt}", file=sys.stderr)
        return 1
    data = torch.load(ckpt, map_location="cpu", weights_only=True)
    config = ModelConfig.from_dict(data["config"])
    tag = ckpt.stem

    explicit = [args.elo, args.glicko_r, args.glicko_rd]
    if any(value is not None for value in explicit) and not all(
        value is not None for value in explicit
    ):
        print(
            "--elo, --glicko-r and --glicko-rd must be supplied together",
            file=sys.stderr,
        )
        return 1
    elo: float | None = None
    glicko_r: float | None = None
    glicko_rd: float | None = None
    if all(value is not None for value in explicit):
        elo = float(args.elo)
        glicko_r = float(args.glicko_r)
        glicko_rd = float(args.glicko_rd)
    else:
        # Probe legacy path: no fabricated defaults; derive provenance from
        # the ledger replay (or the run's safe-loaded state file).
        try:
            from training.ledger import ArenaLedger, recompute_elos, recompute_glickos

            rows = ArenaLedger(ROOT / "data" / "arena.jsonl").read()
            elo_map = recompute_elos(rows)
            glicko_map = recompute_glickos(rows)
            if tag in elo_map:
                elo = float(elo_map[tag])
            if tag in glicko_map:
                glicko_r = float(glicko_map[tag].r)
                glicko_rd = float(glicko_map[tag].rd)
        except Exception as exc:  # noqa: BLE001 - fall back / report cleanly
            print(f"warning: ledger rating derivation failed: {exc}", file=sys.stderr)
        if elo is None or glicko_r is None or glicko_rd is None:
            state_dir = ckpt.parents[1] / "state" if len(ckpt.parents) > 1 else None
            state_files = (
                [p for p in state_dir.glob("state-*.pt") if p.is_file()]
                if state_dir is not None and state_dir.is_dir()
                else []
            )
            states = sorted(state_files, key=lambda state_path: state_path.name)
            if states:
                try:
                    state = torch.load(states[-1], map_location="cpu", weights_only=True)
                    if isinstance(state, dict) and str(state.get("champion_tag") or "") == tag:
                        raw_elo = state.get("champion_elo")
                        if raw_elo is not None and math.isfinite(float(raw_elo)):
                            elo = float(raw_elo)
                        glicko_data = state.get("champion_glicko")
                        if isinstance(glicko_data, dict):
                            glicko_r = float(glicko_data["r"])
                            glicko_rd = float(glicko_data["rd"])
                except Exception as exc:  # noqa: BLE001 - state may be unreadable under weights_only
                    print(
                        f"warning: could not derive ratings from state {states[-1].name}: {exc}",
                        file=sys.stderr,
                    )
    if elo is None or glicko_r is None or glicko_rd is None:
        print(
            "could not derive Elo/Glicko provenance from ledger/state for "
            f"{tag}; pass explicit --elo --glicko-r --glicko-rd",
            file=sys.stderr,
        )
        return 1
    if not (math.isfinite(elo) and math.isfinite(glicko_r) and math.isfinite(glicko_rd)):
        print("rating inputs must be finite", file=sys.stderr)
        return 1
    if glicko_r <= 0 or glicko_rd <= 0:
        print("glicko rating and RD must be positive", file=sys.stderr)
        return 1
    payload = {
        "tag": tag,
        "checkpoint_path": str(ckpt),
        "elo": float(elo),
        "glicko": {"r": float(glicko_r), "rd": float(glicko_rd)},
        "run_id": args.run_id,
        "model_config": config.to_dict(),
        "updated_at": time.time(),
    }
    target_dir = (
        pathlib.Path(args.run_root)
        if args.run_root
        # runs/<regime>/<run-id>/checkpoints/x.pt -> runs/<regime>
        else ckpt.parents[2]
    )
    target = target_dir / "champion.json"
    print(json.dumps(payload, indent=2))
    if args.dry_run:
        print(f"[champion] dry run; would write {target}")
        return 0
    target.parent.mkdir(parents=True, exist_ok=True)
    # Atomic: a torn champion.json disables the served model (it vanished once
    # already and had to be hand-restored).
    tmp = target.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, target)
    print(f"[champion] wrote {target} -> {tag}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
