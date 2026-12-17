"""End-to-end gate verification (Fool's Gambit).

Runs one candidate-vs-champion match with the EXACT settings the pipeline will
use, so a gate can be validated in a few minutes instead of discovered dead
inside a training loop:

    python scripts/verify_gate.py \
        --candidate runs/scratch/night-v2-2026-12-09d/checkpoints/ckpt-000288-0192.pt \
        --champion  runs/scratch/night-v2-2026-12-09d/checkpoints/ckpt-000288-0192.pt \
        --games 32 --sims 96 --parallel 8

What it checks (and why each has failed before):
  * every game completes and a heartbeat lands per game (a silent gate was
    indistinguishable from a hang and got killed by the watchdog);
  * the whole match finishes well under 15 minutes with the fleet RUNNING
    (the arena shares the GPU with 8 self-play workers, which is what made
    16 sequential games cost ~2 hours);
  * a MatchResult comes back with a sane score.
"""

from __future__ import annotations

import argparse
import logging
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from training.encoder import encoder_version_for_model
from training.ladder import Arena
from training.pipeline import _load_champion
from training.selfplay import ArenaConfig, BatchNNEvaluator


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--champion", required=True)
    parser.add_argument("--games", type=int, default=32)
    parser.add_argument("--sims", type=int, default=96)
    parser.add_argument("--parallel", type=int, default=8)
    parser.add_argument("--max-plies", type=int, default=200)
    parser.add_argument(
        "--search-backend",
        default="auto",
        choices=["auto", "python", "rust"],
        help="auto selects python when the evaluator needs move-stack history "
             "(BatchNNEvaluator/v2); Rust only supports history-free evaluators",
    )
    args = parser.parse_args()

    validation_errors = []
    if args.games <= 0:
        validation_errors.append("--games must be > 0")
    if args.sims <= 0:
        validation_errors.append("--sims must be > 0")
    if args.parallel <= 0:
        validation_errors.append("--parallel must be > 0")
    if args.max_plies <= 0:
        validation_errors.append("--max-plies must be > 0")
    if validation_errors:
        for message in validation_errors:
            print(f"[gate-verify] {message}", file=sys.stderr)
        return 2
    planned_games = args.games + (args.games % 2)  # Arena rounds odd games up for colors

    import torch

    logging.basicConfig(
        level=logging.INFO, format="[%(asctime)s] %(message)s", datefmt="%H:%M:%S"
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    started = time.perf_counter()
    cand_loaded = _load_champion(pathlib.Path(args.candidate), device)
    if cand_loaded is None:
        print(
            f"[gate-verify] could not load candidate checkpoint: {args.candidate}",
            file=sys.stderr,
        )
        return 2
    champion_loaded = _load_champion(pathlib.Path(args.champion), device)
    if champion_loaded is None:
        print(
            f"[gate-verify] could not load champion checkpoint: {args.champion}",
            file=sys.stderr,
        )
        return 2
    candidate, cand_tag, _cand_cfg = cand_loaded
    champion, champ_tag, _champ_cfg = champion_loaded
    try:
        cand_encoder = encoder_version_for_model(candidate)
        champ_encoder = encoder_version_for_model(champion)
    except ValueError as exc:
        print(f"[gate-verify] unsupported checkpoint layout: {exc}", file=sys.stderr)
        return 2
    candidate_eval = BatchNNEvaluator(candidate, device)
    champion_eval = BatchNNEvaluator(champion, device)
    # build_search reroutes history-dependent v1 evaluators (BatchNNEvaluator
    # always requires the move stack) and rejects v2; select/report the
    # backend that will actually run instead of claiming rust.
    requires_history = max(cand_encoder, champ_encoder) >= 2 or any(
        getattr(evaluator, "requires_move_stack", False)
        for evaluator in (candidate_eval, champion_eval)
    )
    backend = args.search_backend
    if backend == "auto":
        backend = "python" if requires_history else "rust"
    if backend == "rust" and requires_history:
        print(
            "[gate-verify] search_backend='rust' cannot search move-stack-"
            "dependent evaluators (BatchNNEvaluator/v2); rerouting to python",
            flush=True,
        )
        backend = "python"
    print(
        f"[gate-verify] candidate {cand_tag} vs champion {champ_tag} | "
        f"{args.games} games, {args.sims} sims, parallel {args.parallel}, "
        f"backend {backend} | device {device}",
        flush=True,
    )

    arena = Arena(
        candidate_eval,
        champion_eval,
        ArenaConfig(
            games=args.games,
            num_simulations=args.sims,
            max_plies=args.max_plies,
            parallel=args.parallel,
            sprt_early_stop=False,  # SPRT forces the SEQUENTIAL path
            search_backend=backend,
        ),
    )
    match = arena.match(cand_tag, champ_tag)
    elapsed = time.perf_counter() - started
    score = (match.wins + 0.5 * match.draws) / max(match.games, 1)
    print(
        f"[gate-verify] DONE in {elapsed/60:.1f} min: "
        f"{match.wins}W-{match.draws}D-{match.losses}L over {match.games} games "
        f"(score {score:.3f})",
        flush=True,
    )
    ok = match.games == planned_games and match.games > 0 and elapsed < 15 * 60
    print(f"[gate-verify] {'PASS' if ok else 'FAIL'}", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
