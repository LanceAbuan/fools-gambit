"""Opt-in replay backend over the engine ``ReplayBuffer`` (Phase F, F-2).

The legacy :class:`training.trainer.TrainingBuffer` samples with the
process-global numpy RNG. The engine buffer samples from its own seeded
``random.Random`` stream, which is exactly why the swap is opt-in: draw
sequences (and therefore resume trajectories) differ from the legacy
path. This module presents the legacy surface — ``add`` / ``sample`` /
``__len__`` / ``clear`` / ``.buffer`` — over the engine buffer, with
explicit RNG state accessors so the F-3 run-state persistence can carry
the stream.

Nothing selects this backend yet; ``run_training`` keeps the legacy
``TrainingBuffer`` until the opt-in wiring (F-3/F-4).
"""
from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping

import torch

from .engine.learner import LearnerExample, ReplayBuffer
from .trainer import MAX_BUFFER_SIZE

__all__ = ["EngineReplayBackend"]


class _BufferView:
    """Legacy-shaped view over engine replay items (oldest→newest dicts)."""

    __slots__ = ("_replay",)

    def __init__(self, replay: ReplayBuffer) -> None:
        self._replay = replay

    @property
    def maxlen(self) -> int:
        return self._replay.capacity

    def __len__(self) -> int:
        return len(self._replay)

    def __iter__(self) -> Iterator[dict[str, object]]:
        for example in self._replay.items():
            yield {
                "board_tensor": example.state,
                "policy": example.policy,
                "value": example.value,
                "policy_mask": example.policy_mask,
            }

    def __getitem__(self, index: int) -> dict[str, object]:
        return tuple(self)[index]


class EngineReplayBackend:
    """``TrainingBuffer`` surface over the engine's seeded replay buffer."""

    def __init__(self, max_size: int = MAX_BUFFER_SIZE, *, seed: int = 0) -> None:
        self._replay = ReplayBuffer(max_size, seed=seed)
        self.seed = seed

    @property
    def buffer(self) -> _BufferView:
        """Legacy-compatible view for resume serialization (oldest→newest)."""

        return _BufferView(self._replay)

    def add(self, examples: Iterable[Mapping[str, object]]) -> None:
        converted = [
            LearnerExample(
                state=example["board_tensor"],
                policy=tuple(float(p) for p in example["policy"]),  # type: ignore[union-attr]
                value=float(example["value"]),  # type: ignore[arg-type]
                policy_mask=float(example.get("policy_mask", 1.0)),  # type: ignore[arg-type]
            )
            for example in examples
        ]
        self._replay.add(converted)

    def sample(self, batch_size: int):
        batch = self._replay.sample(batch_size)
        if batch is None:
            return None
        tensors = torch.stack([torch.FloatTensor(state) for state in batch.states])
        policies = torch.stack(
            [torch.FloatTensor(policy) for policy in batch.policies]
        )
        values = torch.FloatTensor(list(batch.values))
        masks = torch.FloatTensor(list(batch.policy_masks))
        return tensors, policies, values, masks

    def __len__(self) -> int:
        return len(self._replay)

    def clear(self) -> None:
        self._replay.clear()

    # -- F-3 run-state persistence hooks -----------------------------------

    def rng_state(self) -> object:
        """Serializable state of the engine sampling stream."""

        return self._replay._rng.getstate()

    def set_rng_state(self, state: object) -> None:
        self._replay._rng.setstate(state)  # type: ignore[arg-type]