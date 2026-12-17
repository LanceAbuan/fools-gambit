"""Stockfish data plumbing for the sf-* regimes (plan §5.2, FS-3).

Two game generators share the self-play labeling conventions:

- :func:`play_nn_vs_sf` — `sf-games`: the NN (MCTS) plays full games against
  Stockfish on a skill ladder (skill 2 -> 12 scaled by run progress). Training
  examples are recorded for NN plies only (policy = MCTS visit counts, value =
  game outcome from the mover's perspective) — the SF plies are opponent
  pressure, not supervision.
- :func:`distill_game` — `sf-distill`: positions come from self-play play (the
  NN's own MCTS drives the moves), but the TEACHER labels every position:
  policy target = Stockfish's chosen move as a one-hot over the 4672 policy
  indices (via `legal_move_map`/`encode_move`), value target = Stockfish's
  evaluation of the position normalized to [-1, 1] from the mover's
  perspective. Where the engine cannot answer (dead process, game-over edge)
  the label falls back to the self-play label for that ply so data keeps
  flowing instead of crashing the run.

Every function degrades gracefully when no Stockfish binary exists: the
providers in `training.regimes` catch the resolution failure and fall back to
pure self-play so CI (no engine, no GPU) stays green.
"""
from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any, Protocol

import chess
import numpy as np

from .encoder import encode_move, encode_state, encode_state_v2, legal_move_map
from .selfplay import (
    Evaluator,
    GameStream,
    SelfPlayConfig,
    SelfPlayResult,
    TrainingExample,
    build_pgn,
    build_search,
    game_outcome,
    select_move_from_visits,
)
from .stockfish_engine import StockfishPlayer, resolve_stockfish_path

log = logging.getLogger(__name__)

# Centipawn normalization shared with the legacy wrapper (cp/2000 -> [-1, 1]).
SF_EVAL_CP_SCALE = 2000.0


class SFEngine(Protocol):
    """The slice of `StockfishPlayer` the data generators rely on."""

    def get_move(self, board: chess.Board, depth: int | None = None) -> str | None:
        ...  # pragma: no cover

    def get_evaluation(self, board: chess.Board) -> int | None:
        ...  # pragma: no cover

    def close(self) -> None:
        ...  # pragma: no cover


def sf_skill_for_progress(skill_start: int, skill_end: int, progress: float) -> int:
    """Linear skill ladder 2 -> 12 scaled by run progress in [0, 1]."""
    clamped = min(max(progress, 0.0), 1.0)
    return round(skill_start + (skill_end - skill_start) * clamped)


def create_stockfish(depth: int = 10, skill: int | None = None) -> StockfishPlayer | None:
    """Open a Stockfish player for data generation; None when no binary resolves."""
    if resolve_stockfish_path() is None:
        log.warning("[SF-DATA] no Stockfish binary found — sf-* data degrades to self-play")
        return None
    try:
        return StockfishPlayer(depth=depth, skill=skill)
    except (RuntimeError, FileNotFoundError, OSError) as exc:
        log.warning("[SF-DATA] Stockfish unavailable (%s) — degrading to self-play", exc)
        return None


def _encode_example_planes(
    board: chess.Board,
    prev_board: chess.Board | None,
    encoder_version: int,
) -> np.ndarray:
    """Encode one recorded example with the model's configured layout.

    v2 derives its newest-first history from ``board.move_stack``, matching the
    search-time encoding (encode_state_v2); the v1 path keeps the explicit
    1-ply prev_board contract. This keeps sf-* rows aligned with self-play
    rows for the same SelfPlayConfig.encoder_version.
    """
    if encoder_version == 2:
        return encode_state_v2(board)
    return encode_state(board, prev_board)


def _normalized_eval_from_mover_perspective(
    engine: SFEngine, board: chess.Board
) -> float | None:
    """SF eval of `board` in [-1, 1] from the side-to-move's perspective.

    Returns None when the engine cannot supply an evaluation (explicit
    failure, distinct from a genuine 0.0 draw eval).
    """
    cp = engine.get_evaluation(board)  # white-positive centipawns (legacy wrapper)
    if cp is None:
        return None
    value = max(-1.0, min(1.0, cp / SF_EVAL_CP_SCALE))
    return value if board.turn == chess.WHITE else -value


def _parse_uci_move(uci: str | None) -> chess.Move | None:
    """Parse an engine-supplied UCI string; malformed output is unavailable."""
    if not uci:
        return None
    try:
        return chess.Move.from_uci(uci)
    except ValueError:
        return None


def _label_sf_pending(
    pending: Sequence[tuple[np.ndarray, np.ndarray, chess.Color, float]],
    outcome: float,
    *,
    censored: bool,
    censored_value_policy: str,
) -> list[TrainingExample]:
    """Label recorded plies with outcome or per-ply root values when capped."""
    if censored and censored_value_policy == "root":
        return [
            TrainingExample(planes=planes, policy=policy, value=root_value)
            for planes, policy, _color, root_value in pending
        ]
    return [
        TrainingExample(
            planes=planes,
            policy=policy,
            value=outcome if color == chess.WHITE else -outcome,
        )
        for planes, policy, color, _root_value in pending
    ]


def _search_basis(result: Any) -> np.ndarray:
    """Training target distribution: Gumbel improved policy or PUCT visits."""
    if result.improved_policy is not None:
        return result.improved_policy
    return result.visit_counts


def _sampling_basis(result: Any) -> np.ndarray:
    """Action-sampling distribution: raw root visits (WP1) or improved policy."""
    if result.improved_policy is not None:
        return result.improved_policy
    raw = getattr(result, "raw_visit_counts", None)
    return raw if raw is not None else result.visit_counts


def _select_search_move(
    result: Any,
    legal_map: Any,
    config: SelfPlayConfig,
    ply: int,
    rng: np.random.Generator | None,
) -> chess.Move:
    """Mirror self_play_game's Gumbel/PUCT move-selection contract."""
    basis = _sampling_basis(result)
    temperature = config.temperature if ply < config.temperature_plies else 0.0
    if result.improved_policy is not None and temperature <= 1e-6:
        gumbel_move = result.chosen_move
        assert gumbel_move is not None, "gumbel search returned no action on a live position"
        return gumbel_move
    return select_move_from_visits(basis, legal_map, temperature, rng)


def play_nn_vs_sf(
    nn_evaluator: Evaluator,
    engine: SFEngine,
    nn_color: chess.Color,
    config: SelfPlayConfig,
    skill: int,
    rng: np.random.Generator | None = None,
    stream: GameStream | None = None,
) -> SelfPlayResult:
    """One NN-vs-Stockfish training game; examples recorded for NN plies only.

    With `stream` (FS-6b) every ply of BOTH sides is journaled live so the
    client sees the whole game; ``game_end`` fires at the finish.
    """
    if config.search.search_backend == "rust" and config.encoder_version == 2:
        raise ValueError(
            "search_backend='rust' does not support the 104-plane v2 encoder "
            "yet: leaf positions cross the bridge as FENs without move history"
        )
    search = build_search(nn_evaluator, config.search, rng=rng)
    board = chess.Board()
    prev_board: chess.Board | None = None
    pending: list[tuple[np.ndarray, np.ndarray, chess.Color, float]] = []
    sans: list[str] = []
    resigned_side: str | None = None
    streak = 0

    for ply in range(config.max_plies):
        if board.is_game_over(claim_draw=True):
            break

        if board.turn == nn_color:
            result = search.search(board)
            # Resignation (§10 convention): consecutive sub-threshold evals past
            # the minimum ply, default off via SelfPlayConfig. Check before
            # recording the example/SAN so resigned games stay aligned.
            if (
                config.resign_enabled
                and (ply + 1) >= config.resign_min_ply
                and result.root_value < config.resign_threshold
            ):
                streak += 1
                if streak >= config.resign_consecutive:
                    resigned_side = 'white' if board.turn == chess.WHITE else 'black'
                    break
            else:
                streak = 0
            legal_map = legal_move_map(board)
            basis = _search_basis(result)
            total = basis.sum()
            policy = basis / total if total > 0 else np.zeros_like(basis)
            pending.append(
                (
                    _encode_example_planes(board, prev_board, config.encoder_version),
                    policy.copy(),
                    board.turn,
                    float(result.root_value),
                )
            )
            move = _select_search_move(result, legal_map, config, ply, rng)
        else:
            uci = engine.get_move(board)
            move: chess.Move | None = None
            candidate = _parse_uci_move(uci)
            if candidate is not None and candidate in board.legal_moves:
                move = candidate
            if move is None:
                # Engine unavailable for this ply — keep the game alive with the
                # NN's own search so the training data never stalls.
                log.debug("[SF-DATA] engine gave no move at ply %d; NN substitutes", ply)
                result = search.search(board)
                legal_map = legal_move_map(board)
                move = _select_search_move(result, legal_map, config, ply, rng)

        sans.append(board.san(move))
        prev_board = board.copy()
        board.push(move)
        if stream is not None:
            stream.move(len(sans), move.uci(), board.fen())

    outcome, result_str = game_outcome(board, resigned_side)
    censored = resigned_side is None and not board.is_game_over(claim_draw=True)
    termination = (
        "resign" if resigned_side is not None
        else "max-plies" if censored
        else "game-over"
    )
    examples = _label_sf_pending(
        pending,
        outcome,
        censored=censored,
        censored_value_policy=config.censored_value_policy,
    )
    if stream is not None:
        stream.end(result_str, len(sans))
    return SelfPlayResult(
        examples=examples,
        moves=sans,
        pgn=build_pgn(sans, result_str),
        result=result_str,
        ply_count=len(sans),
        resigned_side=resigned_side,
        opponent=f"stockfish-skill-{skill}",
        opening_fen=chess.STARTING_FEN,
        termination=termination,
    )


def distill_game(
    nn_evaluator: Evaluator,
    engine: SFEngine,
    config: SelfPlayConfig,
    rng: np.random.Generator | None = None,
    stream: GameStream | None = None,
) -> SelfPlayResult:
    """Self-play positions, Stockfish teacher labels (`sf-distill` regime).

    The NN's MCTS chooses the moves (on-policy positions), while each recorded
    ply is labelled by the teacher: policy = one-hot at the encoder index of
    SF's chosen move, value = SF's evaluation from the mover's perspective.
    Terminal positions keep the exact game outcome (SF eval is meaningless
    there). If the engine fails for one ply, that ply falls back to the
    self-play label (visit counts + search value) so the run continues.
    """
    if config.search.search_backend == "rust" and config.encoder_version == 2:
        raise ValueError(
            "search_backend='rust' does not support the 104-plane v2 encoder "
            "yet: leaf positions cross the bridge as FENs without move history"
        )
    search = build_search(nn_evaluator, config.search, rng=rng)
    board = chess.Board()
    prev_board: chess.Board | None = None
    pending: list[tuple[np.ndarray, np.ndarray, chess.Color, float | None, float]] = []
    sans: list[str] = []
    teacher_plies = 0
    fallback_plies = 0

    for ply in range(config.max_plies):
        if board.is_game_over(claim_draw=True):
            break

        result = search.search(board)
        legal_map = legal_move_map(board)
        basis = _search_basis(result)
        total = basis.sum()
        visit_policy = basis / total if total > 0 else np.zeros_like(basis)

        teacher_policy: np.ndarray | None = None
        teacher_value: float | None = None
        if not board.is_game_over(claim_draw=True):
            uci = engine.get_move(board)
            sf_move = _parse_uci_move(uci)
            if sf_move is not None and sf_move in legal_map.values():
                index = encode_move(board, sf_move)
                one_hot = np.zeros(visit_policy.shape[0], dtype=np.float32)
                one_hot[index] = 1.0
                teacher_value = _normalized_eval_from_mover_perspective(engine, board)
                if teacher_value is not None:
                    teacher_policy = one_hot

        if teacher_policy is not None and teacher_value is not None:
            policy = teacher_policy
            value_override: float | None = teacher_value
            teacher_plies += 1
        else:
            policy = visit_policy
            value_override = None  # fall back to the outcome/root censored label
            fallback_plies += 1

        pending.append(
            (
                _encode_example_planes(board, prev_board, config.encoder_version),
                policy,
                board.turn,
                value_override,
                float(result.root_value),
            )
        )

        move = _select_search_move(result, legal_map, config, ply, rng)
        sans.append(board.san(move))
        prev_board = board.copy()
        board.push(move)
        if stream is not None:
            stream.move(len(sans), move.uci(), board.fen())

    outcome, result_str = game_outcome(board)
    censored = not board.is_game_over(claim_draw=True)
    termination = "max-plies" if censored else "game-over"
    if stream is not None:
        stream.end(result_str, len(sans))
    examples = []
    for planes, policy, color, value_override, root_value in pending:
        if value_override is not None:
            value = value_override
        elif censored and config.censored_value_policy == "root":
            value = root_value
        else:
            value = outcome if color == chess.WHITE else -outcome
        examples.append(TrainingExample(planes=planes, policy=policy, value=value))

    log.debug(
        "[SF-DATA] distill game: %d teacher plies, %d fallback plies, result %s",
        teacher_plies,
        fallback_plies,
        result_str,
    )
    return SelfPlayResult(
        examples=examples,
        moves=sans,
        pgn=build_pgn(sans, result_str),
        result=result_str,
        ply_count=len(sans),
        opponent="stockfish-distill",
        opening_fen=chess.STARTING_FEN,
        termination=termination,
    )


def skill_share_plan(num_games: int, sf_games_share: float) -> int:
    """How many of `num_games` are Stockfish games for a given share."""
    if num_games <= 0:
        return 0
    if sf_games_share <= 0.0:
        return 0
    if sf_games_share >= 1.0:
        return num_games
    return max(1, round(num_games * sf_games_share))


def alternate_colors(game_index: int) -> chess.Color:
    """Even SF games as White, odd as Black — balanced pressure over a run."""
    return chess.WHITE if game_index % 2 == 0 else chess.BLACK


def evaluate_positions_with_sf(
    engine: SFEngine,
    boards: Sequence[chess.Board],
) -> list[float]:
    """Batch helper: normalized mover-perspective evals for a list of positions."""
    return [_normalized_eval_from_mover_perspective(engine, board) for board in boards]
