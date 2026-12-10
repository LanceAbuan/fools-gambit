"""Regression tests for training.selfplay hot-path fixes.

- the configured MCTS simulation budget must be exact (it silently lost
  up to NUM_MCTS_THREADS-1 sims for non-multiple budgets);
- the leaf eval cache must not alias positions that differ in turn,
  castling rights or en-passant (values are side-to-move-relative);
- the batched evaluator's bulk H2D/D2H transfers must preserve per-request
  policy/value exactly.
"""
import logging

import chess
import numpy as np
import pytest
import torch
from torch import nn

from training.selfplay import MCTS, BatchEvaluator, SelfPlayGame
from training.tensorize import NUM_POSSIBLE_MOVES


class FixedEvaluator:
    """Evaluator stub: fixed policy logits + value, counts calls."""

    def __init__(self, value=0.0, policy_value=0.0):
        self.value = value
        self.policy_value = policy_value
        self.calls = 0

    def get_eval(self, tensor):
        self.calls += 1
        return (
            np.full(NUM_POSSIBLE_MOVES, self.policy_value, dtype=np.float32),
            float(self.value),
        )


def test_mcts_runs_exact_configured_sim_budget():
    """sims=100 must run 100 sims (the old split ran 96)."""
    model = nn.Linear(1, 1)
    mcts = MCTS(model, evaluator=FixedEvaluator())
    visit_counts, _ = mcts.search(chess.Board(), num_simulations=100)
    assert int(visit_counts.sum()) == 100


def test_eval_cache_key_separates_turn_and_castling_rights():
    """board_fen() aliases positions that differ in turn or castling
    rights; both must be cache misses because values are
    side-to-move-relative."""
    model = nn.Linear(1, 1)
    evaluator = FixedEvaluator()
    mcts = MCTS(model, evaluator=evaluator)

    placement = "r3k2r/8/8/8/8/8/8/R3K2R"
    mcts._nn_evaluate(chess.Board(f"{placement} w KQkq - 0 1"))
    assert evaluator.calls == 1
    # Same placement, black to move.
    mcts._nn_evaluate(chess.Board(f"{placement} b KQkq - 0 1"))
    assert evaluator.calls == 2
    # Same placement and turn, castling rights lost.
    mcts._nn_evaluate(chess.Board(f"{placement} w - - 0 1"))
    assert evaluator.calls == 3


class _DummyNet(nn.Module):
    """Fixed policy logits + value batch for any input batch."""

    def __init__(self):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        batch = x.shape[0]
        policy = torch.arange(NUM_POSSIBLE_MOVES, dtype=torch.float32).repeat(batch, 1)
        values = torch.full((batch, 1), 0.5, dtype=torch.float32)
        return policy, values


def test_batch_evaluator_bulk_transfer_matches_per_item_values():
    """Bulk H2D/D2H must preserve each request's policy/value exactly."""
    evaluator = BatchEvaluator(_DummyNet(), batch_size=8)
    try:
        results = [
            evaluator.get_eval(np.zeros((2, 8, 8), dtype=np.float32))
            for _ in range(3)
        ]
    finally:
        evaluator.running = False

    for policy, value in results:
        assert value == pytest.approx(0.5)
        assert np.array_equal(
            policy, np.arange(NUM_POSSIBLE_MOVES, dtype=np.float32)
        )


def test_selfplay_move_logs_are_debug(caplog):
    """Per-move tracing must not hit INFO (logging-lock contention)."""
    model = nn.Linear(1, 1)

    class LosingEvaluator:
        def get_eval(self, tensor):
            return np.zeros(NUM_POSSIBLE_MOVES, dtype=np.float32), 0.0

    with caplog.at_level(logging.INFO, logger="training.selfplay"):
        game = SelfPlayGame(
            model,
            num_mcts_simulations=2,
            max_moves=2,
            evaluator=LosingEvaluator(),
        )
        game.play()

    noisy = [
        r
        for r in caplog.records
        if "[GAME] Move" in r.message
        or "Search done" in r.message
        or "[GAME] Played" in r.message
    ]
    assert noisy == []