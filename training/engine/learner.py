"""CPU-only learner contracts: replay, batches, targets, and learner protocol.

The live trainer remains untouched. This module defines the stable, testable
boundaries the future learner will use, with no NumPy, PyTorch, or GPU
dependency. Behavioral parity tests pin replay eviction/sampling semantics and
W/D/L target construction to the legacy implementation.
"""

from __future__ import annotations

import math
import random
import threading
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Protocol, TypeVar, runtime_checkable

StateT = TypeVar("StateT")


class LearnerError(ValueError):
    """Raised when a learner contract is violated."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise LearnerError(message)


def _finite(name: str, value: object) -> float:
    _require(
        isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value),
        f"{name} must be a finite number",
    )
    return float(value)


@dataclass(frozen=True, slots=True)
class LearnerExample[StateT]:
    """One training example: state, policy target, value target, and mask."""

    state: StateT
    policy: tuple[float, ...]
    value: float
    policy_mask: float = 1.0

    def __post_init__(self) -> None:
        policy = tuple(self.policy)
        _require(bool(policy), "policy must not be empty")
        for index, probability in enumerate(policy):
            probability = _finite(f"policy[{index}]", probability)
            _require(probability >= 0.0, "policy probabilities must be non-negative")
        object.__setattr__(self, "policy", policy)
        object.__setattr__(self, "value", _finite("value", self.value))
        mask = _finite("policy_mask", self.policy_mask)
        _require(0.0 <= mask <= 1.0, "policy_mask must be in [0, 1]")
        object.__setattr__(self, "policy_mask", mask)


@dataclass(frozen=True, slots=True)
class ReplayBatch[StateT]:
    """A sampled batch with source indices for provenance."""

    states: tuple[StateT, ...]
    policies: tuple[object, ...]
    values: tuple[float, ...]
    policy_masks: tuple[float, ...]
    indices: tuple[int, ...]

    def __post_init__(self) -> None:
        states = tuple(self.states)
        # Preserve policy row objects (tensor views / arrays / tuples).
        # Re-tupling every row materialized one 0-d tensor per action:
        # B=512 x A=4672 = 2.4M scalar tensors per optimize step.
        policies = tuple(self.policies)
        values = tuple(self.values)
        masks = tuple(self.policy_masks)
        indices = tuple(self.indices)
        sizes = {len(states), len(policies), len(values), len(masks), len(indices)}
        _require(len(sizes) == 1, "batch fields must have the same length")
        for index in indices:
            _require(
                isinstance(index, int) and not isinstance(index, bool) and index >= 0,
                "batch indices must be non-negative integers",
            )
        object.__setattr__(self, "states", states)
        object.__setattr__(self, "policies", policies)
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "policy_masks", masks)
        object.__setattr__(self, "indices", indices)

    def __len__(self) -> int:
        return len(self.states)


class _RingBuffer[StateT]:
    """Fixed-capacity oldest-to-newest ring with O(1) append and indexing."""

    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self._data: list[LearnerExample[StateT] | None] = [None] * capacity
        self._start = 0
        self._len = 0

    def __len__(self) -> int:
        return self._len

    def __iter__(self):
        for index in range(self._len):
            yield self._data[(self._start + index) % self.capacity]

    def __getitem__(self, index: int) -> LearnerExample[StateT]:
        if index < 0:
            index += self._len
        if index < 0 or index >= self._len:
            raise IndexError("replay index out of range")
        item = self._data[(self._start + index) % self.capacity]
        assert item is not None
        return item

    def append(self, item: LearnerExample[StateT]) -> None:
        if self.capacity == 0:
            return
        if self._len < self.capacity:
            self._data[(self._start + self._len) % self.capacity] = item
            self._len += 1
            return
        self._data[self._start] = item
        self._start = (self._start + 1) % self.capacity

    def clear(self) -> None:
        self._data = [None] * self.capacity
        self._start = 0
        self._len = 0


class ReplayBuffer[StateT]:
    """Thread-safe fixed-capacity replay with deterministic sampling.

    ``sample`` mirrors the legacy adaptive contract: an empty buffer returns
    ``None`` and a short buffer returns all available examples. Sampling is
    without replacement. Passing a ``random.Random`` makes a draw reproducible;
    otherwise the buffer's own seeded stream is used.
    """

    def __init__(self, capacity: int, *, seed: int = 0) -> None:
        _require(
            isinstance(capacity, int) and not isinstance(capacity, bool) and capacity >= 0,
            "capacity must be a non-negative integer",
        )
        _require(isinstance(seed, int) and not isinstance(seed, bool), "seed must be an integer")
        self.capacity = capacity
        self._items = _RingBuffer[StateT](capacity)
        self._rng = random.Random(seed)
        self._lock = threading.RLock()

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)

    def add(self, examples: Iterable[LearnerExample[StateT]] | LearnerExample[StateT]) -> None:
        if isinstance(examples, LearnerExample):
            examples = (examples,)
        with self._lock:
            for example in examples:
                _require(isinstance(example, LearnerExample), "replay items must be LearnerExample")
                self._items.append(example)

    def extend(self, examples: Iterable[LearnerExample[StateT]]) -> None:
        self.add(examples)

    def clear(self) -> None:
        with self._lock:
            self._items.clear()

    def items(self) -> tuple[LearnerExample[StateT], ...]:
        """Snapshot in oldest-to-newest order."""

        with self._lock:
            return tuple(self._items)

    def sample_indices(
        self, batch_size: int, *, rng: random.Random | None = None
    ) -> tuple[int, ...] | None:
        _require(
            isinstance(batch_size, int) and not isinstance(batch_size, bool) and batch_size >= 0,
            "batch_size must be a non-negative integer",
        )
        source = self._rng if rng is None else rng
        _require(isinstance(source, random.Random), "rng must be a random.Random")
        with self._lock:
            if len(self._items) == 0 or batch_size == 0:
                return None
            count = min(batch_size, len(self._items))
            return tuple(source.sample(range(len(self._items)), count))

    def sample(
        self, batch_size: int, *, rng: random.Random | None = None
    ) -> ReplayBatch[StateT] | None:
        with self._lock:
            indices = self.sample_indices(batch_size, rng=rng)
            if indices is None:
                return None
            examples = [self._items[index] for index in indices]
        return ReplayBatch(
            states=tuple(example.state for example in examples),
            policies=tuple(example.policy for example in examples),
            values=tuple(example.value for example in examples),
            policy_masks=tuple(example.policy_mask for example in examples),
            indices=indices,
        )


@runtime_checkable
class Learner(Protocol[StateT]):
    """The learner boundary used by orchestration and contract tests."""

    def train_step(self, batch: ReplayBatch[StateT]) -> Mapping[str, float]:
        """Consume one batch and return scalar metrics."""

    def state_dict(self) -> Mapping[str, object]:
        """Return serializable learner state."""

    def load_state_dict(self, state: Mapping[str, object]) -> None:
        """Restore learner state."""


def wdl_distribution(value: float) -> tuple[float, float, float]:
    """Map one scalar value to ``[win, draw, loss]`` probabilities."""

    value = _finite("value", value)
    value = min(max(value, -1.0), 1.0)
    win = max(value, 0.0)
    loss = max(-value, 0.0)
    draw = max(1.0 - win - loss, 0.0)
    return win, draw, loss


def wdl_distributions(values: Iterable[float]) -> tuple[tuple[float, float, float], ...]:
    return tuple(wdl_distribution(value) for value in values)


def wdl_class_target(value: float) -> int:
    """Hard class index: 0=win, 1=draw, 2=loss (legacy threshold semantics)."""

    value = _finite("value", value)
    if value > 0.5:
        return 0
    if value < -0.5:
        return 2
    return 1


def wdl_class_targets(values: Iterable[float]) -> tuple[int, ...]:
    return tuple(wdl_class_target(value) for value in values)