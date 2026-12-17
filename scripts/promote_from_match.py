"""Promote a checkpoint using an ALREADY-MEASURED match result.

This is the manual form of the arena gate: the gate does this automatically on
its cadence, but when a correct match has already been played (e.g. the 64-0
measurement after the colour-scoring fix) there is no reason to wait hours for
the scheduler -- and inventing an Elo for a pointer is exactly the fabrication
the review flagged, so the Elo comes from the ledger's own update rule.

    python scripts/promote_from_match.py \
        --candidate runs/scratch/night-v2-2026-12-09d/checkpoints/ckpt-000288-0192.pt \
        --champion  runs/scratch/night-v2-2026-12-09d/checkpoints/ckpt-000256-0170.pt \
        --games 64 --wins 64 --draws 0 --losses 0
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys
import time
from dataclasses import replace

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def _same_ledger_match(row: dict, entry) -> bool:
    """True when `row` already records this match's W/D/L identity.

    Ignore rating/promotion bookkeeping so a re-run of the same promotion
    does not append a second projected row (which would double-count the
    match in recompute_elos/recompute_glickos) while ledger.append() dedupes
    it away.
    """
    return (
        row.get("run_id") == entry.run_id
        and row.get("checkpoint") == entry.checkpoint
        and row.get("opponent") == entry.opponent
        and row.get("games") == entry.games
        and row.get("wins") == entry.wins
        and row.get("draws") == entry.draws
        and row.get("losses", 0) == entry.losses
        and int(row.get("confirm_games", 0) or 0) == entry.confirm_games
        and int(row.get("confirm_wins", 0) or 0) == entry.confirm_wins
        and int(row.get("confirm_draws", 0) or 0) == entry.confirm_draws
        and int(row.get("confirm_losses", 0) or 0) == entry.confirm_losses
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--champion", required=True)
    parser.add_argument("--games", type=int, required=True)
    parser.add_argument("--wins", type=int, required=True)
    parser.add_argument("--draws", type=int, required=True)
    parser.add_argument("--losses", type=int, required=True)
    parser.add_argument("--run-id", default="night-v2-2026-12-09d")
    parser.add_argument("--regime", default="scratch")
    parser.add_argument("--min-score", type=float, default=0.55)
    parser.add_argument(
        "--min-games",
        type=int,
        default=None,
        help="minimum total games floor (default: NIGHT_V2 production floor)",
    )
    parser.add_argument(
        "--min-decisive-games",
        type=int,
        default=None,
        help="minimum decisive games floor (default: NIGHT_V2 production floor)",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    import torch

    from training.glicko import GlickoRating
    from training.ladder import LadderConfig, MatchResult, decide_promotion, score_rate
    from training.ledger import (
        ArenaLedger,
        LedgerEntry,
        MetricsWriter,
        recompute_elos,
        recompute_glickos,
    )
    from training.model import ModelConfig
    from training.pipeline import NIGHT_V2_PROFILE
    from training.regimes import get_regime

    candidate = pathlib.Path(args.candidate).resolve()
    champion = pathlib.Path(args.champion).resolve()
    if not candidate.is_file() or not champion.is_file():
        print("candidate or champion checkpoint missing", file=sys.stderr)
        return 1
    if candidate == champion:
        print("candidate and champion checkpoints must differ (self-match evidence)", file=sys.stderr)
        return 1
    if args.games <= 0:
        print("games must be > 0", file=sys.stderr)
        return 1
    if args.wins < 0 or args.draws < 0 or args.losses < 0:
        print("wins/draws/losses must be non-negative", file=sys.stderr)
        return 1
    if args.wins + args.draws + args.losses != args.games:
        print("wins+draws+losses must equal games", file=sys.stderr)
        return 1
    try:
        get_regime(args.regime)
    except ValueError as exc:
        print(f"invalid regime/tier: {exc}", file=sys.stderr)
        return 1
    if (
        not args.run_id
        or args.run_id in (".", "..")
        or "\\" in args.run_id
        or "/" in args.run_id
        or pathlib.Path(args.run_id).name != args.run_id
    ):
        print(f"invalid run id: {args.run_id!r}", file=sys.stderr)
        return 1
    target = ROOT / "runs" / args.regime / "champion.json"
    try:
        target.resolve().relative_to((ROOT / "runs" / args.regime).resolve())
    except ValueError:
        print("champion pointer target escapes the runs tree", file=sys.stderr)
        return 1
    production = NIGHT_V2_PROFILE.ladder
    min_games = production.min_games if args.min_games is None else args.min_games
    min_decisive = (
        production.min_decisive_games
        if args.min_decisive_games is None
        else args.min_decisive_games
    )
    if min_games <= 0 or min_decisive <= 0:
        print(
            "min-games and min-decisive-games must be positive "
            "(production floors or explicit non-zero floors)",
            file=sys.stderr,
        )
        return 1

    def _sha256_file(path: pathlib.Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            while chunk := handle.read(1 << 20):
                digest.update(chunk)
        return digest.hexdigest()

    candidate_sha256 = _sha256_file(candidate)
    champion_sha256 = _sha256_file(champion)
    try:
        checkpoint_payload = torch.load(candidate, map_location="cpu", weights_only=True)
        if not isinstance(checkpoint_payload, dict) or not isinstance(
            checkpoint_payload.get("config"), dict
        ):
            raise TypeError("checkpoint must carry a config dict")
        cfg = ModelConfig.from_dict(checkpoint_payload["config"])
        champion_payload = torch.load(champion, map_location="cpu", weights_only=True)
        if not isinstance(champion_payload, dict):
            raise TypeError("champion checkpoint is not a dict")
    except Exception as exc:  # noqa: BLE001 - report bad evidence cleanly
        print(f"checkpoint evidence invalid: {exc}", file=sys.stderr)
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
    base = float(production.base_elo)
    k_factor = float(production.k_factor)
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
    projected = [*existing]
    if not any(_same_ledger_match(row, entry) for row in existing):
        projected.append(entry.to_dict())
    pre_elos = recompute_elos(existing, base, k_factor)
    champ_elo = pre_elos.get(champion.stem, base)
    elos = recompute_elos(projected, base, k_factor)
    glickos = recompute_glickos(projected)
    cand_elo = elos.get(candidate.stem, base)
    cand_glicko = glickos.get(candidate.stem, GlickoRating())
    decision = decide_promotion(
        match,
        cand_glicko,
        LadderConfig(
            promote_win_rate=args.min_score,
            min_games=min_games,
            min_decisive_games=min_decisive,
        ),
    )
    promoted = decision.promote
    print(
        f"[promote] champion elo {champ_elo:.1f} -> candidate {cand_elo:.1f} "
        f"({'PROMOTE' if promoted else 'hold'}: {decision.reason})"
    )

    if not promoted:
        print(f"[promote] not promoting ({decision.reason})")
        return 0
    evidence = {
        "games": args.games,
        "wins": args.wins,
        "draws": args.draws,
        "losses": args.losses,
        "score": round(score, 6),
        "min_games": min_games,
        "min_decisive_games": min_decisive,
        "decision": decision.reason,
        "candidate_sha256": candidate_sha256,
        "champion_sha256": champion_sha256,
    }
    payload = {
        "tag": candidate.stem,
        "checkpoint_path": str(candidate),
        "checkpoint_sha256": candidate_sha256,
        "elo": round(cand_elo, 1),
        "glicko": cand_glicko.to_dict(),
        "run_id": args.run_id,
        "model_config": cfg.to_dict(),
        "updated_at": time.time(),
        "promoted_from": (
            f"{args.games}-game match, score {score:.3f}, "
            f"candidate_sha256={candidate_sha256[:12]}"
        ),
        "evidence": evidence,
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
    tmp = target.with_suffix(".json.tmp")
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(target)
    # 3) Live metrics, so the dashboard stops advertising the old rating.
    metrics = MetricsWriter(data_dir / "metrics.json")
    metrics.update(
        elo=payload["elo"],
        champion=candidate.stem,
        win_rate=round(score, 4),
        run_id=args.run_id,
        source="manual-promotion",
        elo_estimator="per-game-v1",
    )
    # 4) Publish the same immutable manifest/channel advance as pipeline
    #    _save_champion. The server resolves channels/<champion> first; without
    #    this a previous manifest model would keep serving after a manual
    #    promotion. Best-effort matches the trainer's failure isolation.
    try:
        from training.engine.publishing import (
            default_artifacts_root,
            default_channel,
            publish_champion_manifest_best_effort,
        )

        published = publish_champion_manifest_best_effort(
            default_artifacts_root(),
            candidate,
            tag=candidate.stem,
            elo=payload["elo"],
            regime=target.parent.name,
            run_id=args.run_id,
            model_config=cfg.to_dict(),
            glicko=payload["glicko"],
            generation=None,
            channel=default_channel(),
        )
        if published:
            print(f"[promote] published manifest {published[:12]} to channel "
                  f"{default_channel()}")
        else:
            print("[promote] warning: manifest channel publication skipped; "
                  "legacy champion.json written", file=sys.stderr)
    except Exception as exc:  # noqa: BLE001 - manifest publication is additive
        print(f"[promote] warning: manifest publication skipped: {exc}", file=sys.stderr)

    elos = recompute_elos(ledger.read(), base, k_factor)
    print(f"[promote] champion.json -> {candidate.stem} (elo {payload['elo']}); "
          f"{len(elos)} checkpoints rated")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
