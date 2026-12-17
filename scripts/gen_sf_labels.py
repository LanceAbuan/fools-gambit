"""Generate Stockfish-labelled spool games (policy distillation from a stronger engine).

Why this exists: pure self-play from a weak net is a slow, self-referential
signal. Research A35 measured that mixing ~25% engine-labelled rows into the
training data is a net win (+0.05 in the cited run) while 50% hurts - it adds
*volume with a better teacher* without displacing self-play.

What a record contains: SF plays both sides from a random short opening, and at
every position we store
  * policy = SF's chosen move as a one-hot over the 4672-action index space, and
  * value  = SF's normalized evaluation (a smoother, stronger value target than
             a single game result).
Records land in the normal spool inbox (worker_id "sf"), so the trainer consumes
them exactly like self-play games - no pipeline changes, and the staleness
horizon treats them as current.

Usage:
    python scripts/gen_sf_labels.py --games 40 --depth 8 --skill 8 \
        --spool-dir runs/scratch/night-v2-2026-12-09d/spool

Mix guidance: aim for SF rows at ~25% of new positions per iteration. At 600
games/hr self-play and ~60 usable rows/game, 40 SF games (~2400 rows) is a
reasonable daily top-up; check the [RUST-SPOOL] weight_version line.
"""

from __future__ import annotations

import argparse
import base64
import pathlib
import random
import sys

import chess
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from training.encoder import encode_move, encode_v2, v2_history_from_stack
from training.rust_workers import (
    SPOOL_ENCODING,
    SPOOL_SCHEMA_ID,
    write_game_record,
)


def _b64(array: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(array, dtype="<f4").tobytes()).decode()


def _random_opening(rng: random.Random, plies: int = 6) -> chess.Board:
    # A random walk can end on a terminal position (or with no legal move at
    # an early ply); retry until we have a playable opening instead of handing
    # build_record a position it must reject.
    for _ in range(64):
        board = chess.Board()
        for _ in range(plies):
            moves = list(board.legal_moves)
            if not moves:
                break
            board.push(rng.choice(moves))
        if not board.is_game_over(claim_draw=True) and any(board.legal_moves):
            return board
    raise ValueError("could not sample a non-terminal opening position")


FULL_SKILL = 20


def _normalize_skill(skill: int | None) -> int:
    """UCI skill with None/full-strength normalized to 20."""
    if skill is None:
        return FULL_SKILL
    return max(0, min(FULL_SKILL, int(skill)))


def _strength(skill: int | None) -> int:
    """Back-compat alias: full strength (None/20) normalizes to 20."""
    return _normalize_skill(skill)


def _resolve_strong_side(skill_white: int | None, skill_black: int | None) -> chess.Color | None:
    """Which side gets teachable policy targets; None when strengths match."""
    if skill_black is None:
        return None
    white = _normalize_skill(skill_white)
    black = _normalize_skill(skill_black)
    if white == black:
        return None
    return chess.WHITE if white > black else chess.BLACK


def _coerce_move(board: chess.Board, move) -> chess.Move | None:
    """Accept a chess.Move, a UCI string or a SAN string; None if unplayable."""
    if isinstance(move, chess.Move):
        return move if move in board.legal_moves else None
    if isinstance(move, str):
        for parse in (chess.Move.from_uci, board.parse_san):
            try:
                candidate = parse(move)
            except Exception:  # noqa: BLE001, S112 - try the next notation
                continue
            if candidate in board.legal_moves:
                return candidate
    return None


def build_record(
    engine,
    *,
    seed: int,
    weight_version: int,
    max_plies: int = 120,
    opening_plies: int = 6,
    worker_id: str = "sf",
    black_engine=None,
    strong_side: chess.Color | None = None,
) -> dict:
    """Play one SF-vs-SF game and return a schema-valid spool record.

    ``engine`` only needs ``get_move(board)`` and
    ``get_evaluation_normalized(board)`` - that is what makes this testable
    without a Stockfish binary.
    """
    rng = random.Random(seed)
    board = _random_opening(rng, opening_plies)
    opening_fen = board.fen()
    # encode_v2 expects NEWEST-FIRST history: history[0] == t-1, history[1] == t-2.
    # This list used to be oldest-first and to include the CURRENT position, which
    # duplicated the position into the prev-plane channels and shifted the deep
    # history planes for every Stockfish row (2026-11-28 review, confirmed by
    # decoding the generated records: planes[0:12] == planes[12:24]).
    # Seed the newest-first history from the opening moves already on the
    # board's stack: the first recorded rows must carry the true t-1..t-7
    # history and repetition channels instead of zeroed planes.
    history: list[chess.Board] = v2_history_from_stack(board)
    records: list[dict] = []
    ucis: list[str] = []
    sans: list[str] = []
    fens: list[str] = []

    engine_failed = False
    while not board.is_game_over(claim_draw=True) and len(ucis) < max_plies:
        active = black_engine if (black_engine is not None and not board.turn) else engine
        move = _coerce_move(board, active.get_move(board))
        if move is None:
            engine_failed = True
            break
        eval_norm_raw = active.get_evaluation_normalized(board)
        eval_norm = 0.0 if eval_norm_raw is None else float(eval_norm_raw)
        # SF eval is WHITE's perspective; spool `value` is the MOVER's. Every
        # Black-to-move row used to be inverted (2026-11-28 review).
        if board.turn == chess.BLACK:
            eval_norm = -eval_norm
        # Distillation: only the STRONG side's moves are teachable. Recording a
        # deliberately weak opponent's moves would train the net to play them
        # (that is what happened to the 12 probe games on 2026-11-27). The
        # spool schema still wants one example per ply, so weak-side plies are
        # kept as MASKED rows (zero policy, policy_masked=True): value is still
        # usable, no policy gradient flows.
        teachable = strong_side is None or board.turn == strong_side
        policy = np.zeros(4672, dtype=np.float32)
        if teachable:
            index = encode_move(board, move)
            if index is not None:
                policy[index] = 1.0
        planes = encode_v2(board, history)
        # History is NEWEST-FIRST and holds positions BEFORE the current one, so
        # capture the pre-move board and insert it after pushing.
        pre_move = board.copy(stack=False)
        records.append(
            {
                "board_tensor_b64": _b64(planes),
                "policy_b64": _b64(policy),
                "value": max(-1.0, min(1.0, eval_norm)),
                "policy_masked": not teachable,
            }
        )
        ucis.append(move.uci())
        sans.append(board.san(move))
        board.push(move)
        history.insert(0, pre_move)
        del history[7:]
        fens.append(board.fen())

    if not ucis:
        raise ValueError("engine produced no legal move; nothing to record")
    if not records:
        raise ValueError("no teachable plies (strong_side never moved)")

    game_over = board.is_game_over(claim_draw=True)
    if game_over:
        result = board.result(claim_draw=True)
        termination = "game-over"
    elif len(ucis) >= max_plies:
        result = "1/2-1/2"
        termination = "max-plies"
    else:
        raise ValueError(
            f"game stopped early at ply {len(ucis)}/{max_plies} without a terminal position "
            f"(engine_failed={engine_failed}); dropping truncated record"
        )
    if result not in ("1-0", "0-1", "1/2-1/2"):
        result = "1/2-1/2"
    return {
        "schema": SPOOL_SCHEMA_ID,
        "encoding": SPOOL_ENCODING,
        "weight_version": int(weight_version),
        "worker_id": worker_id,
        "seed": int(seed),
        "opening_seed": None,
        "sims": 0,
        "max_plies": int(max_plies),
        "temperature": 0.0,
        "temperature_plies": 0,
        "opening_fen": opening_fen,
        "result": result,
        "termination": termination,
        "opponent": "stockfish",
        "ucis": ucis,
        "moves": sans,
        "fens": fens,
        "ply_count": len(ucis),
        "examples": records,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", type=int, default=20)
    parser.add_argument("--depth", type=int, default=8)
    parser.add_argument("--skill", type=int, default=None, help="UCI skill 0-20 (None = full)")
    parser.add_argument("--skill-black", type=int, default=None,
                        help="optional second skill for Black; a disparity (e.g. white 20 vs "
                             "black 0) produces DECISIVE games, which is what makes the "
                             "resulting positions useful as a value benchmark")
    parser.add_argument("--max-plies", type=int, default=120)
    parser.add_argument("--opening-plies", type=int, default=6)
    parser.add_argument("--seed", type=int, default=20261127)
    parser.add_argument("--spool-dir", default="runs/scratch/night-v2-2026-12-09d/spool")
    parser.add_argument("--weight-version", type=int, default=None,
                        help="default: the published latest.json version")
    args = parser.parse_args()

    from training.rust_workers import read_model_pointer
    from training.stockfish_engine import StockfishPlayer, resolve_stockfish_path

    if resolve_stockfish_path() is None:
        print(
            "no Stockfish binary found: set STOCKFISH_PATH or drop stockfish.exe in tools/",
            file=sys.stderr,
        )
        return 1
    version = args.weight_version
    if version is None:
        pointer = read_model_pointer(pathlib.Path(args.spool_dir).parent / "onnx")
        version = pointer.weight_version if pointer is not None else 0

    written = 0
    skipped = 0
    black_engine = None
    # Which side is the teacher? None = full strength (normalized to skill 20),
    # else the UCI skill value. Equal strength -> record both sides.
    strong_side = _resolve_strong_side(args.skill, args.skill_black)
    with StockfishPlayer(depth=args.depth, skill=args.skill) as engine:
        if strong_side is not None:
            black_engine = StockfishPlayer(depth=args.depth, skill=args.skill_black)
            black_engine.__enter__()
        try:
            for i in range(args.games):
                try:
                    record = build_record(
                        engine,
                        seed=args.seed + i,
                        weight_version=version,
                        max_plies=args.max_plies,
                        opening_plies=args.opening_plies,
                        black_engine=black_engine,
                        strong_side=strong_side,
                    )
                except ValueError as exc:
                    skipped += 1
                    print(
                        f"[sf-labels] skipping game {i+1}/{args.games}: {exc}",
                        file=sys.stderr,
                        flush=True,
                    )
                    continue
                path = write_game_record(args.spool_dir, record)
                written += 1
                print(
                    f"[sf-labels] {i+1}/{args.games} {record['result']} "
                    f"{record['ply_count']} plies -> {path.name}",
                    flush=True,
                )
        finally:
            if black_engine is not None:
                black_engine.__exit__(None, None, None)
    print(
        f"[sf-labels] wrote {written} games (weight_version {version})"
        + (f", skipped {skipped} failed game(s)" if skipped else ""),
        flush=True,
    )
    return 0 if written > 0 or args.games == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
