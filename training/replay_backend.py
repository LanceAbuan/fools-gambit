"""Opt-in replay backend over the engine ``ReplayBuffer`` (Phase F, F-2).

The legacy :class:`training.trainer.TrainingBuffer` samples with the
process-global numpy RNG. The engine buffer samples from its own seeded
``random.Random`` stream, which is exactly why the swap is opt-in: draw
sequences (and therefore resume trajectories) differ from the legacy
path. This module presents the legacy surface — ``add`` / ``sample`` /
``__len__`` / ``clear`` / ``.buffer`` — over the engine buffer, with
explicit RNG state accessors so the F-3 run-state persistence can carry
the stream.

Storage is compact: a policy target is held as one float32 numpy array
per example. Routing examples through ``LearnerExample`` instead would
store 4672 Python floats per row (~150 KB) and validate them one by one -
~6 GB and tens of millions of checks for a 40k buffer, plus a second
conversion back to tensors at sample time. Sampling mirrors
``ReplayBuffer.sample_indices`` exactly (``random.Random.sample`` over
the live length), so the seeded draw sequence is unchanged.
"""
from __future__ import annotations

import math
import random
import threading
from collections import deque
from collections.abc import Iterable, Iterator, Mapping

import numpy as np
import torch

from .trainer import MAX_BUFFER_SIZE

__all__ = ["EngineReplayBackend"]


class _BufferView:
    """Legacy-shaped view over replay items (oldest→newest dicts)."""

    __slots__ = ("_backend",)

    def __init__(self, backend: EngineReplayBackend) -> None:
        self._backend = backend

    @property
    def maxlen(self) -> int:
        return self._backend.capacity

    def __len__(self) -> int:
        return len(self._backend)

    def __iter__(self) -> Iterator[dict[str, object]]:
        with self._backend._lock:
            items = list(self._backend._items)
        for state, policy, value, policy_mask in items:
            yield {
                "board_tensor": state,
                "policy": policy,
                "value": value,
                "policy_mask": policy_mask,
            }

    def __getitem__(self, index: int) -> dict[str, object]:
        return tuple(self)[index]


class EngineReplayBackend:
    """``TrainingBuffer`` surface with the engine's seeded sampling stream.

    Draw sequences match :class:`training.engine.learner.ReplayBuffer`
    exactly: both use ``random.Random.sample(range(len), min(batch, len))``
    and return ``None`` for an empty buffer or a zero batch size.
    """

    def __init__(self, max_size: int = MAX_BUFFER_SIZE, *, seed: int = 0) -> None:
        if not isinstance(max_size, int) or isinstance(max_size, bool) or max_size < 0:
            raise ValueError("capacity must be a non-negative integer")
        self.capacity = max_size
        self.seed = seed
        self._items: deque[tuple[object, np.ndarray, float, float]] = deque(
            maxlen=max_size
        )
        self._rng = random.Random(seed)
        self._lock = threading.RLock()

    @property
    def buffer(self) -> _BufferView:
        """Legacy-compatible view for resume serialization (oldest→newest)."""

        return _BufferView(self)

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)

    def add(self, examples: Iterable[Mapping[str, object]]) -> None:
        converted: list[tuple[object, np.ndarray, float, float]] = []
        for example in examples:
            policy = np.ascontiguousarray(example["policy"], dtype=np.float32)
            if policy.ndim != 1 or policy.size == 0:
                raise ValueError("policy must be a non-empty 1-D array")
            if not bool(np.all(np.isfinite(policy))):
                raise ValueError("policy probabilities must be finite")
            if bool(np.any(policy < 0.0)):
                raise ValueError("policy probabilities must be non-negative")
            value = float(example["value"])  # type: ignore[arg-type]
            if not math.isfinite(value):
                raise ValueError("value must be a finite number")
            mask = float(example.get("policy_mask", 1.0))  # type: ignore[arg-type]
            if not math.isfinite(mask) or not 0.0 <= mask <= 1.0:
                raise ValueError("policy_mask must be in [0, 1]")
            converted.append((example["board_tensor"], policy, value, mask))
        with self._lock:
            self._items.extend(converted)

    def _sample_indices(self, batch_size: int) -> tuple[int, ...] | None:
        if (
            not isinstance(batch_size, int)
            or isinstance(batch_size, bool)
            or batch_size < 0
        ):
            raise ValueError("batch_size must be a non-negative integer")
        with self._lock:
            if len(self._items) == 0 or batch_size == 0:
                return None
            count = min(batch_size, len(self._items))
            return tuple(self._rng.sample(range(len(self._items)), count))

    @staticmethod
    def _stack(
        batch: list[tuple[object, np.ndarray, float, float]],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        states = torch.stack(
            [torch.as_tensor(state, dtype=torch.float32) for state, _, _, _ in batch]
        )
        policies = torch.from_numpy(np.stack([policy for _, policy, _, _ in batch]))
        values = torch.tensor([value for _, _, value, _ in batch], dtype=torch.float32)
        masks = torch.tensor([mask for _, _, _, mask in batch], dtype=torch.float32)
        return states, policies, values, masks

    def _sample(self, batch_size: int):
        if (
            not isinstance(batch_size, int)
            or isinstance(batch_size, bool)
            or batch_size < 0
        ):
            raise ValueError("batch_size must be a non-negative integer")
        # Index selection and item snapshot happen under ONE lock so a
        # concurrent add/eviction/clear cannot shift indices between the two.
        with self._lock:
            if len(self._items) == 0 or batch_size == 0:
                return None
            count = min(batch_size, len(self._items))
            indices = tuple(self._rng.sample(range(len(self._items)), count))
            batch = [self._items[index] for index in indices]
        return self._stack(batch), indices

    def sample(self, batch_size: int):
        """Legacy 4-tuple (states, policies, values, masks)."""

        result = self._sample(batch_size)
        if result is None:
            return None
        return result[0]

    def sample_with_indices(self, batch_size: int):
        """4-tuple plus the sampled buffer indices (provenance)."""

        result = self._sample(batch_size)
        if result is None:
            return None
        stacked, indices = result
        return (*stacked, indices)

    def clear(self) -> None:
        with self._lock:
            self._items.clear()

    # -- F-3 run-state persistence hooks -----------------------------------

    def rng_state(self) -> object:
        """Serializable state of the engine sampling stream."""

        return self._rng.getstate()

    def set_rng_state(self, state: object) -> None:
        self._rng.setstate(state)  # type: ignore[arg-type]