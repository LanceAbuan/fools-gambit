"""Promote a checkpoint using an ALREADY-MEASURED match result.

This is the manual form of the arena gate: the gate does this automatically on
its cadence, but when a correct match has already been played (e.g. the 64-0
measurement after the colour-scoring fix) there is no reason to wait hours for
the scheduler -- and inventing an Elo for a pointer is exactly the fabrication
the review flagged, so the Elo comes from the ledger's own update rule.

    python scripts/promote_from_match.py \
        --candidate runs/scratch/second-light-v2/checkpoints/ckpt-093504-29892.pt \
        --champion  runs/scratch/second-light-v2/checkpoints/ckpt-002016-0642.pt \
        --games 64 --wins 64 --draws 0 --losses 0
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
from dataclasses import replace

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--champion", required=True)
    parser.add_argument("--games", type=int, required=True)
    parser.add_argument("--wins", type=int, required=True)
    parser.add_argument("--draws", type=int, required=True)
    parser.add_argument("--losses", type=int, required=True)
    parser.add_argument("--run-id", default="second-light-v2")
    parser.add_argument("--regime", default="scratch")
    parser.add_argument("--min-score", type=float, default=0.55)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    import torch

    from training.glicko import GlickoRating
    from training.ladder import LadderConfig, MatchResult, decide_promotion, score_rate
    from training.ledger import ArenaLedger, LedgerEntry, recompute_elos, recompute_glickos
    from training.model import ModelConfig

    candidate = pathlib.Path(args.candidate).resolve()
    champion = pathlib.Path(args.champion).resolve()
    if not candidate.is_file() or not champion.is_file():
        print("candidate or champion checkpoint missing", file=sys.stderr)
        return 1
    if args.wins + args.draws + args.losses != args.games:
        print("wins+draws+losses must equal games", file=sys.stderr)
        return 1

    match = MatchResult(
        candidate=candidate.stem,
        champion=champion.stem,
        games=args.games,
        wins=args.wins,
        draws=args.draws,
        losses=args.losses,
    )
    score = score_rate(args.wins, args.draws, args.games)
    print(f"[promote] {match.candidate} vs {match.champion}: score {score:.3f}")

    # Replay the ledger with this match appended so Elo/Glicko come from the
    # same estimator as automatic gates. The old code used update_elo(champ,
    # champ, ...) and a literal RD of 60, fabricating both provenance fields.
    data_dir = ROOT / "data"
    ledger = ArenaLedger(data_dir / "arena.jsonl")
    base = 800.0
    existing = ledger.read()
    entry = LedgerEntry(
        run_id=args.run_id,
        regime=args.regime,
        checkpoint=candidate.stem,
        opponent=champion.stem,
        games=args.games,
        wins=args.wins,
        draws=args.draws,
        losses=args.losses,
        elo=None,
        kind="gate-manual",
        promoted=False,
    )
    projected = [*existing, entry.to_dict()]
    pre_elos = recompute_elos(existing, base, 32.0)
    champ_elo = pre_elos.get(champion.stem, base)
    elos = recompute_elos(projected, base, 32.0)
    glickos = recompute_glickos(projected)
    cand_elo = elos.get(candidate.stem, base)
    cand_glicko = glickos.get(candidate.stem, GlickoRating())
    decision = decide_promotion(
        match,
        cand_glicko,
        LadderConfig(promote_win_rate=args.min_score),
    )
    promoted = decision.promote
    print(
        f"[promote] champion elo {champ_elo:.1f} -> candidate {cand_elo:.1f} "
        f"({'PROMOTE' if promoted else 'hold'}: {decision.reason})"
    )

    if not promoted:
        print(f"[promote] not promoting ({decision.reason})")
        return 0
    cfg = ModelConfig.from_dict(
        torch.load(candidate, map_location="cpu", weights_only=False)["config"]
    )
    payload = {
        "tag": candidate.stem,
        "checkpoint_path": str(candidate),
        "elo": round(cand_elo, 1),
        "glicko": cand_glicko.to_dict(),
        "run_id": args.run_id,
        "model_config": cfg.to_dict(),
        "updated_at": time.time(),
        "promoted_from": f"{args.games}-game match, score {score:.3f}",
    }
    if args.dry_run:
        print(json.dumps(payload, indent=2))
        return 0

    # 1) Ledger row (append-only): the audit trail for this promotion.
    entry = replace(
        entry,
        elo=cand_elo,
        glicko_r=cand_glicko.r,
        glicko_rd=cand_glicko.rd,
        promoted=True,
    )
    ledger.append(entry)
    # 2) champion.json (atomic) at the REGIME level, which is what the server scans.
    target = ROOT / "runs" / args.regime / "champion.json"
    tmp = target.with_suffix(".json.tmp")
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(target)
    # 3) Live metrics, so the dashboard stops advertising the old rating.
    metrics_path = data_dir / "metrics.json"
    try:
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        metrics = {}
    metrics.update({"elo": payload["elo"], "champion": candidate.stem,
                    "win_rate": round(score, 4), "updated_at": time.time()})
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    mtmp = metrics_path.with_suffix(".json.tmp")
    mtmp.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    mtmp.replace(metrics_path)

    elos = recompute_elos(ledger.read(), base, 32.0)
    print(f"[promote] champion.json -> {candidate.stem} (elo {payload['elo']}); "
          f"{len(elos)} checkpoints rated")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
