"""Opt-in engine replay backend parity tests (Phase F, F-2).

The engine-backed buffer must present the legacy TrainingBuffer surface:
add/len/clear, oldest-to-newest buffer view, adaptive sampling, 4-tuple
tensor batches, and mask defaulting. Its draws are deterministic from
the seeded engine stream (the opt-in difference) and its RNG state must
round-trip for run-state persistence.
"""
from __future__ import annotations

import torch

from training.replay_backend import EngineReplayBackend
from training.trainer import TrainingBuffer


def make_example(value: float, *, policy_size: int = 6, mask: float | None = None):
    example = {
        "board_tensor": [value, value + 0.5],
        "policy": [1.0 / policy_size] * policy_size,
        "value": value,
    }
    if mask is not None:
        example["policy_mask"] = mask
    return example


def test_surface_add_len_clear_and_buffer_view():
    backend = EngineReplayBackend(max_size=5, seed=0)
    backend.add(make_example(float(i)) for i in range(3))
    assert len(backend) == 3
    assert backend.buffer.maxlen == 5
    assert [item["value"] for item in backend.buffer] == [0.0, 1.0, 2.0]
    assert backend.buffer[0]["value"] == 0.0
    assert backend.buffer[-1]["value"] == 2.0
    backend.clear()
    assert len(backend) == 0
    assert tuple(backend.buffer) == ()


def test_eviction_matches_legacy_ring_order():
    examples = [make_example(float(i)) for i in range(10)]
    legacy = TrainingBuffer(max_size=4)
    backend = EngineReplayBackend(max_size=4, seed=0)
    legacy.add(examples)
    backend.add(examples)
    assert [item["value"] for item in backend.buffer] == [
        item["value"] for item in legacy.buffer
    ] == [6.0, 7.0, 8.0, 9.0]


def test_sample_shapes_and_mask_defaulting():
    backend = EngineReplayBackend(max_size=10, seed=1)
    backend.add([make_example(1.0), make_example(-1.0, mask=0.0)])
    batch = backend.sample(2)
    assert batch is not None
    tensors, policies, values, masks = batch
    assert tensors.shape == (2, 2)
    assert policies.shape == (2, 6)
    assert sorted(values.tolist()) == [-1.0, 1.0]
    assert sorted(masks.tolist()) == [0.0, 1.0]


def test_sample_adaptive_and_without_replacement():
    backend = EngineReplayBackend(max_size=10, seed=3)
    assert backend.sample(4) is None
    backend.add(make_example(float(i)) for i in range(5))
    small = backend.sample(3)
    assert small is not None and small[0].shape[0] == 3
    everything = backend.sample(99)
    assert everything is not None
    assert sorted(everything[2].tolist()) == [0.0, 1.0, 2.0, 3.0, 4.0]


def test_same_seed_replays_identical_batches():
    examples = [make_example(float(i)) for i in range(20)]
    first = EngineReplayBackend(max_size=20, seed=42)
    second = EngineReplayBackend(max_size=20, seed=42)
    first.add(examples)
    second.add(examples)
    for _ in range(3):
        batch_a = first.sample(8)
        batch_b = second.sample(8)
        assert batch_a is not None and batch_b is not None
        for tensor_a, tensor_b in zip(batch_a, batch_b):
            assert torch.equal(tensor_a, tensor_b)


def test_different_seeds_diverge():
    examples = [make_example(float(i)) for i in range(20)]
    first = EngineReplayBackend(max_size=20, seed=1)
    second = EngineReplayBackend(max_size=20, seed=2)
    first.add(examples)
    second.add(examples)
    assert first.sample(8)[2].tolist() != second.sample(8)[2].tolist()


def test_rng_state_roundtrip_continues_same_sequence():
    backend = EngineReplayBackend(max_size=20, seed=7)
    backend.add(make_example(float(i)) for i in range(20))
    state = backend.rng_state()
    expected = backend.sample(8)
    backend.set_rng_state(state)
    actual = backend.sample(8)
    assert expected is not None and actual is not None
    for tensor_a, tensor_b in zip(expected, actual):
        assert torch.equal(tensor_a, tensor_b)


def test_zero_capacity_discards():
    backend = EngineReplayBackend(max_size=0, seed=0)
    backend.add([make_example(1.0)])
    assert len(backend) == 0
    assert backend.sample(4) is None

def test_policy_storage_is_compact_float32():
    import numpy as np

    backend = EngineReplayBackend(max_size=8)
    backend.add([make_example(0.0, policy_size=6)])
    stored = backend.buffer[0]["policy"]
    # Compact storage: one float32 array per row, not 6 Python floats.
    assert isinstance(stored, np.ndarray)
    assert stored.dtype == np.float32
    assert stored.shape == (6,)
    assert np.allclose(stored, [1.0 / 6.0] * 6)


def test_sample_with_indices_matches_seeded_stream():
    backend = EngineReplayBackend(max_size=8, seed=3)
    backend.add([make_example(float(i)) for i in range(6)])
    batch = backend.sample_with_indices(4)
    assert batch is not None
    *_, indices = batch
    assert len(indices) == 4
    assert len(set(indices)) == 4
    assert all(0 <= index < 6 for index in indices)
    plain = backend.sample(4)
    assert plain is not None and len(plain) == 4


def test_add_rejects_invalid_policy_rows():
    import pytest

    backend = EngineReplayBackend(max_size=4)
    bad = make_example(0.0)
    bad["policy"] = [float("nan")] * 6
    with pytest.raises(ValueError, match="finite"):
        backend.add([bad])
    empty = make_example(0.0)
    empty["policy"] = []
    with pytest.raises(ValueError, match="non-empty"):
        backend.add([empty])
    assert len(backend) == 0


def test_sampling_matches_engine_replay_buffer_sequence():
    from training.engine.learner import LearnerExample, ReplayBuffer

    examples = [make_example(float(i), policy_size=6) for i in range(10)]
    engine = ReplayBuffer(16, seed=5)
    engine.add(
        [
            LearnerExample(
                state=example["board_tensor"],
                policy=tuple(example["policy"]),
                value=example["value"],
            )
            for example in examples
        ]
    )
    backend = EngineReplayBackend(max_size=16, seed=5)
    backend.add(examples)

    for _ in range(5):
        expected = engine.sample(4)
        actual = backend.sample_with_indices(4)
        assert expected is not None and actual is not None
        # Same seeded draw: indices, values, and masks line up exactly.
        assert tuple(expected.indices) == actual[4]
        assert list(expected.values) == actual[2].tolist()
        assert list(expected.policy_masks) == actual[3].tolist()
