"""WP-F C3: Python side of the Rust search backend (``gambit_core.search``).

``RustMCTSSearch`` is a drop-in replacement for
``training.selfplay.MCTSSearch``: same ``search(board) -> MCTSResult``
contract, same PUCT/noise/terminal semantics (the Rust core is a bit-faithful
port), but the tree walk runs in Rust under ``py.detach`` with the GIL only
re-acquired for the batched NN callback.

Evaluator protocol is UNCHANGED: ``evaluate(boards) -> (logits, values)``.
One callback fires per expansion wave with the wave leaves batched - the
mirror of how ``BatchNNEvaluator`` aggregates. ``batch_size=1`` (the default)
reduces to python-sequential semantics exactly, which is the C6 parity mode.

Known limitation: leaf positions cross the bridge as FENs, so a reconstructed
leaf board has NO move stack. Both the v1 encoder (previous-board planes) and
the v2 encoder (deep history/repetition planes) read the stack, so Rust search
would zero those planes for leaves. ``build_search`` reroutes history-dependent
v1 evaluators to the python search (and rejects v2); this bridge remains for
history-free evaluator implementations and raw parity tests.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import chess
import numpy as np

from .encoder import legal_move_map
from .model import NUM_POLICY_MOVES_V2
from .selfplay import MCTSResult, SearchConfig

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .selfplay import Evaluator

try:  # pragma: no cover - exercised only on machines without the wheel
    import gambit_core as _gambit_core
except ImportError:  # pragma: no cover
    _gambit_core = None

RUST_SEARCH_AVAILABLE = _gambit_core is not None and hasattr(_gambit_core, "search")

log = logging.getLogger(__name__)

__all__ = ["RUST_SEARCH_AVAILABLE", "RustMCTSSearch", "raw_fen"]


def _counts_array(value: object, what: str = "visit counts") -> np.ndarray:
    counts = np.asarray(value, dtype=np.float32)
    if counts.shape != (NUM_POLICY_MOVES_V2,):
        raise RuntimeError(
            f"rust search returned {what} of shape {counts.shape}, "
            f"expected ({NUM_POLICY_MOVES_V2},)"
        )
    return counts


def _unpack_search_output(output: object) -> tuple[object, float, object | None]:
    """Parse ``gambit_core.search`` output defensively.

    Older wheels return ``(visit_counts, root_value)``; the raw-counts-aware
    API adds the unpruned root counts (either as a mapping/object field or as
    a third tuple element). Both orderings of ``(counts, root_value, raw)``
    and ``(counts, raw, root_value)`` are accepted by identifying the scalar.
    """
    if isinstance(output, dict):
        counts = output.get("visit_counts", output.get("counts"))
        root_value = output.get("root_value", output.get("value"))
        raw = output.get("visit_counts_raw", output.get("raw_visit_counts"))
        if counts is None or root_value is None:
            raise RuntimeError(f"rust search returned incomplete mapping: {sorted(output)}")
        return counts, float(root_value), raw  # type: ignore[arg-type]
    if hasattr(output, "visit_counts") and hasattr(output, "root_value"):
        counts = output.visit_counts
        root_value = output.root_value
        raw = getattr(output, "visit_counts_raw", None)
        if raw is None:
            raw = getattr(output, "raw_visit_counts", None)
        return counts, float(root_value), raw  # type: ignore[arg-type]
    if not isinstance(output, (tuple, list)):
        raise RuntimeError(  # noqa: TRY004 - bridge error contract is RuntimeError
            f"rust search returned unexpected type {type(output).__name__}"
        )
    parts = list(output)
    if len(parts) == 2:
        return parts[0], float(parts[1]), None  # type: ignore[arg-type]
    scalar_indices = [
        index
        for index, part in enumerate(parts)
        if isinstance(part, (int, float, np.integer, np.floating))
        and not isinstance(part, (bool, np.bool_))
    ]
    array_indices = [index for index in range(len(parts)) if index not in scalar_indices]
    if not array_indices or not scalar_indices:
        raise RuntimeError(
            "rust search returned neither visit counts nor a root value: "
            f"{type(output).__name__} of length {len(parts)}"
        )
    counts = parts[array_indices[0]]
    root_value = float(parts[scalar_indices[0]])
    raw = parts[array_indices[1]] if len(array_indices) >= 2 else None
    return counts, root_value, raw


def raw_fen(board: chess.Board) -> str:
    """python-chess FEN with the RAW en-passant field re-injected.

    python-chess FEN output drops ep squares no enemy pawn can capture, while
    ``board.ep_square`` (and the Rust position state) carry the raw value.
    Re-injecting keeps the FEN handed to Rust exactly the state python sees -
    the same convention as the differential-fuzz helper in
    ``tests/test_gambit_core.py``.
    """
    parts = board.fen().split()
    if board.ep_square is not None:
        parts[3] = chess.SQUARE_NAMES[board.ep_square]
    return " ".join(parts)


def _history_spec(board: chess.Board) -> tuple[str, list[str]]:
    """(game root FEN, UCI move stack) - the rust board/history contract.

    The root carries the raw ep field; the move stack lets the Rust side
    replay the game so repetition and fifty-move claims match
    ``board.is_game_over(claim_draw=True)``.
    """
    root = board.root()
    moves = [move.uci() for move in board.move_stack]
    return raw_fen(root), moves


def _root_fen_of(start_fen: str, moves: list[str]) -> str:
    """FEN of the position reached by replaying ``moves`` from ``start_fen``.

    Only used to IDENTIFY the root call inside the callback; the board handed
    to the evaluator is the original (stacked) python board, not this replay.
    """
    replay = chess.Board(start_fen)
    for uci in moves:
        replay.push_uci(uci)
    return raw_fen(replay)


class RustMCTSSearch:
    """PUCT MCTS executed by ``gambit_core.search`` (WP-F C3 bridge)."""

    def __init__(
        self,
        evaluator: Evaluator,
        config: SearchConfig | None = None,
        rng: np.random.Generator | None = None,
        batch_size: int = 1,
    ) -> None:
        if config is None:
            config = SearchConfig()
        if not RUST_SEARCH_AVAILABLE:
            raise RuntimeError(
                "rust search backend unavailable: rebuild gambit_core with the C3 "
                "search pyfunction and install the wheel (maturin build --release)"
            )
        if config.search_kind != "puct":
            raise ValueError(
                "rust backend implements the PUCT root policy only, got "
                f"search_kind={config.search_kind!r}"
            )
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        encoder_version = getattr(
            evaluator,
            "encoder_version",
            getattr(evaluator, "_encoder_version", 1),
        )
        if encoder_version == 2:
            raise ValueError(
                "search_backend='rust' does not support the 104-plane v2 encoder "
                "yet: leaf positions cross the bridge as FENs without move history"
            )
        if getattr(evaluator, "requires_move_stack", False):
            raise ValueError(
                "search_backend='rust' cannot evaluate a history-dependent v1 "
                "encoder: leaf positions cross the bridge as bare FENs without "
                "the move stack needed for previous-board planes; use python search"
            )
        self.evaluator = evaluator
        self.config = config
        self._rng = rng
        self.batch_size = batch_size
        # Per-search root state for the callback (see _eval_callback).
        self._root_fen: str | None = None
        self._root_board: chess.Board | None = None

    def search(self, board: chess.Board, num_simulations: int | None = None) -> MCTSResult:
        """Search ``board``; same result contract as ``MCTSSearch.search``."""
        sims = num_simulations if num_simulations is not None else self.config.num_simulations
        cfg = _gambit_core.SearchConfig(
            cpuct=self.config.cpuct,
            dirichlet_alpha=self.config.dirichlet_alpha,
            dirichlet_epsilon=self.config.dirichlet_epsilon,
            root_noise=self.config.root_noise,
            num_simulations=sims,
            batch_size=self.batch_size,
            seed=self._next_seed(),
            forced_playouts=self.config.forced_playouts,
            fp_k=self.config.fp_k,
        )
        start_fen, moves = _history_spec(board)
        # Keep the stacked board for the root evaluation callback (v2 encoder
        # history planes); leaves are reconstructed from FENs.
        self._root_fen = _root_fen_of(start_fen, moves)
        self._root_board = board
        output = _gambit_core.search((start_fen, moves), self._eval_callback, cfg)
        raw_counts_obj, root_value, raw_obj = _unpack_search_output(output)
        counts = _counts_array(raw_counts_obj)
        raw_counts = (
            _counts_array(raw_obj, "raw visit counts") if raw_obj is not None else None
        )
        return self._to_result(board, counts, root_value, raw_counts)

    def _next_seed(self) -> int:
        """Root Dirichlet seed: derived from the run rng when provided."""
        if self._rng is not None:
            return int(self._rng.integers(0, 2**63 - 1))
        return 0

    def _eval_callback(self, fens: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
        """Bridge callback: FENs -> evaluator boards -> (logits, values).

        Exactly one position per call in the default sequential mode, one
        wave batch otherwise. The root evaluation (always a standalone
        single-position call) reuses the original stacked board.
        """
        boards: list[chess.Board]
        if len(fens) == 1 and self._root_fen is not None and fens[0] == self._root_fen:
            boards = [self._root_board]  # type: ignore[list-item]
        else:
            boards = [chess.Board(fen) for fen in fens]
        return self.evaluator.evaluate(boards)

    def _to_result(
        self,
        board: chess.Board,
        counts: np.ndarray,
        root_value: float,
        raw_counts: np.ndarray | None = None,
    ) -> MCTSResult:
        """Derive the MCTSResult fields the 2-tuple contract does not carry.

        ``chosen_move`` uses the python tie-break (first child in
        python-chess legal-move order on visit-count ties - ``max`` over the
        insertion-ordered legal map) over the RAW visit counts when available
        (forced-playout pruning must only change the policy target, never the
        sampled/selected move). A zero-count export means the root was never
        searched (terminal or claimable-draw root), matching the python
        ``visited_root=False`` + ``chosen_move=None`` short circuit. (A
        0-simulation search is the one case that misreports as unvisited -
        no pipeline caller issues one.)
        """
        if counts.sum() <= 0.0:
            return MCTSResult(counts, root_value, None, False)
        legal_map = legal_move_map(board)
        if len(legal_map) == 1:
            move = next(iter(legal_map.values()))
            return MCTSResult(counts, root_value, move, True)
        selection_counts = raw_counts if raw_counts is not None else counts
        best_index = max(legal_map, key=lambda idx: selection_counts[idx])
        return MCTSResult(
            counts,
            root_value,
            legal_map[best_index],
            True,
            None,
            raw_counts,
        )
