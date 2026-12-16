"""Concurrency smoke for the 64-way self-play GPU feed."""
from __future__ import annotations

import numpy as np

from training.selfplay import SearchConfig, SelfPlayConfig, parallel_self_play


class _UniformEvaluator:
    def evaluate(self, boards):
        n = len(boards)
        return np.zeros((n, 4672), dtype=np.float32), np.zeros(n, dtype=np.float32)


def test_64_parallel_games_complete_without_leaking_state() -> None:
    config = SelfPlayConfig(
        search=SearchConfig(num_simulations=1, root_noise=False),
        max_plies=2,
        temperature_plies=0,
    )
    results = parallel_self_play(
        _UniformEvaluator(),
        64,
        config,
        parallel_games=64,
        rng=np.random.default_rng(7),
    )
    assert len(results) == 64
    assert all(game.ply_count == 2 for game in results)
    assert all(game.result == "1/2-1/2" for game in results)