"""CPU-only contract and parity tests for the learner boundary."""

from __future__ import annotations

import random

import pytest
import torch

from training.engine.learner import (
    Learner,
    LearnerError,
    LearnerExample,
    ReplayBatch,
    ReplayBuffer,
    wdl_class_target,
    wdl_class_targets,
    wdl_distribution,
    wdl_distributions,
)
from training.trainer import TrainingBuffer
from training.value_targets import wdl_class_targets as legacy_class_targets
from training.value_targets import wdl_distributions as legacy_distributions


def example(index: int, *, value: float = 0.0, mask: float = 1.0) -> LearnerExample[str]:
    return LearnerExample(
        state=f"state-{index}",
        policy=(0.25, 0.75),
        value=value,
        policy_mask=mask,
    )


def test_example_validation_rejects_bad_fields():
    with pytest.raises(LearnerError):
        LearnerExample(state="s", policy=(), value=0.0)
    with pytest.raises(LearnerError):
        LearnerExample(state="s", policy=(-0.1, 1.1), value=0.0)
    with pytest.raises(LearnerError):
        LearnerExample(state="s", policy=(1.0,), value=float("nan"))
    with pytest.raises(LearnerError):
        LearnerExample(state="s", policy=(1.0,), value=0.0, policy_mask=1.5)
    with pytest.raises(LearnerError):
        LearnerExample(state="s", policy=(1.0,), value=0.0, policy_mask=True)


def test_replay_batch_requires_equal_lengths():
    with pytest.raises(LearnerError, match="same length"):
        ReplayBatch(states=("a",), policies=(), values=(0.0,), policy_masks=(1.0,), indices=(0,))


def test_replay_buffer_eviction_order_matches_legacy_ring():
    engine = ReplayBuffer[int](capacity=3)
    legacy = TrainingBuffer(max_size=3)
    for index in range(6):
        engine.add([LearnerExample(state=index, policy=(1.0,), value=float(index))])
        legacy.add([{"board_tensor": [index], "policy": [1.0], "value": float(index)}])
    assert [item.state for item in engine.items()] == [3, 4, 5]
    assert [item["board_tensor"][0] for item in legacy.buffer] == [3, 4, 5]
    assert len(engine) == len(legacy) == 3


def test_replay_buffer_adaptive_sample_size_and_empty_contract():
    engine = ReplayBuffer[int](capacity=10)
    assert engine.sample(4) is None
    engine.add(LearnerExample(state=i, policy=(1.0,), value=0.0) for i in range(3))
    batch = engine.sample(10, rng=random.Random(7))
    assert batch is not None
    assert len(batch) == 3
    assert set(batch.states) == {0, 1, 2}
    assert engine.sample(0) is None


def test_replay_buffer_zero_capacity_discards():
    engine = ReplayBuffer[int](capacity=0)
    engine.add([LearnerExample(state=1, policy=(1.0,), value=0.0)])
    assert len(engine) == 0
    assert engine.sample(1) is None


def test_replay_buffer_sampling_is_without_replacement():
    engine = ReplayBuffer[int](capacity=20)
    engine.add(LearnerExample(state=i, policy=(1.0,), value=0.0) for i in range(20))
    for seed in range(20):
        batch = engine.sample(10, rng=random.Random(seed))
        assert batch is not None
        assert len(batch.indices) == len(set(batch.indices)) == 10
        assert set(batch.states) == set(batch.indices)


def test_replay_buffer_seeded_sampling_is_reproducible():
    engine = ReplayBuffer[int](capacity=20, seed=123)
    engine.add(LearnerExample(state=i, policy=(1.0,), value=0.0) for i in range(20))
    first = engine.sample(8)
    second = engine.sample(8)
    assert first is not None and second is not None
    assert first.indices != second.indices  # the stream advances
    replay = ReplayBuffer[int](capacity=20, seed=123)
    replay.add(LearnerExample(state=i, policy=(1.0,), value=0.0) for i in range(20))
    assert replay.sample(8).indices == first.indices
    assert replay.sample(8).indices == second.indices


def test_replay_buffer_preserves_policy_masks_and_indices():
    engine = ReplayBuffer[str](capacity=4)
    engine.add(
        [
            example(0, value=1.0, mask=0.0),
            example(1, value=-1.0, mask=1.0),
            example(2, value=0.5, mask=0.0),
        ]
    )
    batch = engine.sample(3, rng=random.Random(4))
    assert batch is not None
    for index, state, mask in zip(batch.indices, batch.states, batch.policy_masks, strict=True):
        assert state == f"state-{index}"
        assert mask == (0.0 if index in (0, 2) else 1.0)


def test_replay_buffer_clear_and_validation():
    engine = ReplayBuffer[int](capacity=2)
    engine.add([example(0), example(1)])
    engine.clear()
    assert len(engine) == 0
    with pytest.raises(LearnerError):
        ReplayBuffer(capacity=-1)
    with pytest.raises(LearnerError):
        ReplayBuffer(capacity=True)
    with pytest.raises(LearnerError):
        engine.add([object()])
    with pytest.raises(LearnerError):
        engine.sample(-1)
    with pytest.raises(LearnerError):
        engine.sample(1, rng=object())


@pytest.mark.parametrize("value", [-2.0, -1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0, 2.0])
def test_wdl_distribution_matches_legacy(value):
    actual = wdl_distribution(value)
    expected = legacy_distributions(torch.tensor([value]))[0].tolist()
    assert actual == pytest.approx(expected)
    assert sum(actual) == pytest.approx(1.0)
    assert actual[0] + 0.5 * actual[1] == pytest.approx((min(max(value, -1.0), 1.0) + 1.0) / 2.0)


@pytest.mark.parametrize("value", [-2.0, -1.0, -0.51, -0.5, 0.0, 0.5, 0.51, 1.0, 2.0])
def test_wdl_class_target_matches_legacy(value):
    assert wdl_class_target(value) == legacy_class_targets(torch.tensor([value])).item()


def test_wdl_batch_helpers_match_legacy():
    values = [-1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0]
    assert wdl_distributions(values) == tuple(
        tuple(row) for row in legacy_distributions(torch.tensor(values)).tolist()
    )
    assert wdl_class_targets(values) == tuple(legacy_class_targets(torch.tensor(values)).tolist())


def test_wdl_helpers_reject_non_finite_values():
    for bad in (float("nan"), float("inf"), float("-inf"), True):
        with pytest.raises(LearnerError):
            wdl_distribution(bad)
        with pytest.raises(LearnerError):
            wdl_class_target(bad)


class _ToyLearner:
    def __init__(self):
        self.seen = []

    def train_step(self, batch):
        self.seen.append(batch.indices)
        return {"loss": 0.0, "policy_loss": 0.0, "value_loss": 0.0}

    def state_dict(self):
        return {"seen": list(self.seen)}

    def load_state_dict(self, state):
        self.seen = list(state["seen"])


def test_learner_protocol_accepts_a_minimal_cpu_implementation():
    learner = _ToyLearner()
    assert isinstance(learner, Learner)
    batch = ReplayBatch(
        states=("s",), policies=((1.0,),), values=(0.0,), policy_masks=(1.0,), indices=(0,)
    )
    assert learner.train_step(batch) == {"loss": 0.0, "policy_loss": 0.0, "value_loss": 0.0}
    restored = _ToyLearner()
    restored.load_state_dict(learner.state_dict())
    assert restored.seen == [(0,)]
def test_replay_batch_preserves_tensor_policy_rows():
    torch = pytest.importorskip("torch")
    rows = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    batch = ReplayBatch(
        states=("a", "b", "c"),
        policies=tuple(rows.unbind(0)),
        values=(0.0, 0.0, 0.0),
        policy_masks=(1.0, 1.0, 1.0),
        indices=(0, 1, 2),
    )
    # Rows must stay tensor views: re-tupling them materialized one 0-d
    # tensor per action (2.4M per optimize step at B=512, A=4672).
    assert all(isinstance(policy, torch.Tensor) for policy in batch.policies)
    assert batch.policies[1].shape == (4,)
    assert torch.equal(batch.policies[1], rows[1])
