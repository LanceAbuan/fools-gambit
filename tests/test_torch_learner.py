"""Bit-exact parity: TorchLearner vs. the pipeline's inline optimize step.

The reference implementation in this file is copied verbatim from
``training/pipeline.py`` lines ~1160-1192 (the run_training optimize loop):
same op order, same formulas. The learner must produce identical losses and
identical parameter updates on identical inputs â€” that is the Phase C
extraction contract.

CPU-only: tiny GambitNet (MODEL_TINY), no CUDA, no training runs.
"""
from __future__ import annotations

import math
from typing import Any

import pytest
import torch
from torch import optim

from training.engine.learner import LearnerExample, ReplayBatch
from training.model import MODEL_TINY, GambitNet, ModelConfig
from training.torch_learner import TorchLearner, replay_batch_from_legacy
from training.value_targets import wdl_soft_cross_entropy

# Production v2 models use the WDL head (pipeline default); MODEL_TINY alone
# is scalar-headed, so stamp the head explicitly for parity with pipeline.py.
TINY_WDL = ModelConfig(**{**MODEL_TINY.to_dict(), "value_head": "wdl"})
ACTIONS = TINY_WDL.policy_moves


def _reference_pipeline_step(model, optimizer, tensors, policies, values, masks, *, grad_clip):
    """Verbatim pipeline optimize step (pipeline.py ~1160-1192)."""
    model.train()
    optimizer.zero_grad()
    pred_policy, pred_value = model(tensors)
    log_probs = torch.log_softmax(pred_policy, dim=-1)
    per_row_policy = -(policies * log_probs).sum(dim=-1)
    policy_loss = (per_row_policy * masks).sum() / masks.sum().clamp(min=1.0)
    value_loss = wdl_soft_cross_entropy(pred_value, values)
    loss = policy_loss + value_loss
    loss.backward()
    if grad_clip > 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    optimizer.step()
    return {
        "loss": float(loss.item()),
        "policy_loss": float(policy_loss.item()),
        "value_loss": float(value_loss.item()),
    }


def _synthetic_batch(rows: int = 8) -> ReplayBatch[Any]:
    """Deterministic synthetic batch: planes, valid-ish policies, W/D/L values."""
    g = torch.Generator().manual_seed(42)
    states = [torch.rand(MODEL_TINY.in_channels, 8, 8, generator=g).numpy() for _ in range(rows)]
    batch_rows = []
    for index in range(rows):
        logits = torch.rand(ACTIONS, generator=g)
        policy = (logits / logits.sum()).tolist()
        value = [1.0, 0.0, -1.0, 0.37][index % 4]
        mask = 0.0 if index % 4 == 3 else 1.0  # WP2: PCR rows train value only
        batch_rows.append(LearnerExample(state=states[index], policy=policy, value=value, policy_mask=mask))
    return ReplayBatch(
        states=tuple(row.state for row in batch_rows),
        policies=tuple(row.policy for row in batch_rows),
        values=tuple(row.value for row in batch_rows),
        policy_masks=tuple(row.policy_mask for row in batch_rows),
        indices=tuple(range(rows)),
    )


def _fresh_pair():
    """Two identically-initialized models + optimizers (bit-identical start)."""
    torch.manual_seed(7)
    first = GambitNet(TINY_WDL)
    torch.manual_seed(7)
    second = GambitNet(TINY_WDL)
    return first, second


def test_torch_learner_is_bit_exact_with_pipeline_step():
    reference, candidate = _fresh_pair()
    batch = _synthetic_batch()
    tensors = torch.stack([torch.as_tensor(s) for s in batch.states]).float()
    policies = torch.stack([torch.as_tensor(p, dtype=torch.float32) for p in batch.policies])
    values = torch.tensor(list(batch.values), dtype=torch.float32)
    masks = torch.tensor(list(batch.policy_masks), dtype=torch.float32)

    ref_opt = optim.Adam(reference.parameters(), lr=1e-3)
    cand_opt = optim.Adam(candidate.parameters(), lr=1e-3)
    learner = TorchLearner(candidate, cand_opt, value_head="wdl")
    assert implements_protocol_ok(learner)

    for _ in range(3):  # multi-step: tiny float drift would compound
        expected = _reference_pipeline_step(reference, ref_opt, tensors, policies, values, masks, grad_clip=0.0)
        actual = learner.train_step(batch)
        assert actual.keys() == {"loss", "policy_loss", "value_loss"}
        for key in expected:
            assert actual[key] == pytest.approx(expected[key], abs=0.0), key

    # Parameter updates must be identical too, not just the losses.
    for (ref_name, ref_param), (cand_name, cand_param) in zip(
        reference.state_dict().items(), candidate.state_dict().items()
    ):
        assert ref_name == cand_name
        assert torch.equal(ref_param, cand_param), f"parameter diverged: {ref_name}"


def test_torch_learner_matches_with_grad_clip():
    reference, candidate = _fresh_pair()
    batch = _synthetic_batch()
    tensors = torch.stack([torch.as_tensor(s) for s in batch.states]).float()
    policies = torch.stack([torch.as_tensor(p, dtype=torch.float32) for p in batch.policies])
    values = torch.tensor(list(batch.values), dtype=torch.float32)
    masks = torch.tensor(list(batch.policy_masks), dtype=torch.float32)

    ref_opt = optim.Adam(reference.parameters(), lr=1e-3)
    cand_opt = optim.Adam(candidate.parameters(), lr=1e-3)
    learner = TorchLearner(candidate, cand_opt, value_head="wdl", grad_clip=0.5)

    expected = _reference_pipeline_step(reference, ref_opt, tensors, policies, values, masks, grad_clip=0.5)
    actual = learner.train_step(batch)
    for key in expected:
        assert actual[key] == pytest.approx(expected[key], abs=0.0), key


def test_torch_learner_scalar_head_uses_mse():
    """Scalar-head branch: the value loss is plain MSE against (B,) values."""
    batch = _synthetic_batch(rows=4)
    tensors = torch.stack([torch.as_tensor(s) for s in batch.states]).float()

    class ScalarHeadModel(torch.nn.Module):
        """Minimal stand-in: policy logits + scalar value, same trunk shapes."""

        def __init__(self) -> None:
            super().__init__()
            self.net = torch.nn.Conv2d(MODEL_TINY.in_channels, 4, 1)
            self.policy_head = torch.nn.Linear(4 * 64, ACTIONS)
            self.value_head = torch.nn.Linear(4 * 64, 1)

        def forward(self, x):
            flat = self.net(x).flatten(1)
            return self.policy_head(flat), self.value_head(flat).squeeze(-1)

    torch.manual_seed(7)
    ref_model, cand_model = ScalarHeadModel(), ScalarHeadModel()
    cand_model.load_state_dict(ref_model.state_dict())
    ref_opt = optim.Adam(ref_model.parameters(), lr=1e-3)
    cand_opt = optim.Adam(cand_model.parameters(), lr=1e-3)
    learner = TorchLearner(cand_model, cand_opt, value_head="scalar")

    ref_model.train()
    ref_opt.zero_grad()
    pred_policy, pred_value = ref_model(tensors)
    log_probs = torch.log_softmax(pred_policy, dim=-1)
    policies = torch.stack([torch.as_tensor(p, dtype=torch.float32) for p in batch.policies])
    masks = torch.tensor(list(batch.policy_masks), dtype=torch.float32)
    per_row_policy = -(policies * log_probs).sum(dim=-1)
    policy_loss = (per_row_policy * masks).sum() / masks.sum().clamp(min=1.0)
    value_loss = torch.nn.functional.mse_loss(pred_value, torch.tensor(list(batch.values), dtype=torch.float32))
    loss = policy_loss + value_loss
    loss.backward()
    expected = {"loss": float(loss.item()), "policy_loss": float(policy_loss.item()), "value_loss": float(value_loss.item())}

    actual = learner.train_step(batch)
    for key, expected_value in expected.items():
        assert actual[key] == pytest.approx(expected_value, abs=0.0), key


def test_torch_learner_state_dict_round_trip():
    first, second = _fresh_pair()
    batch = _synthetic_batch(rows=4)
    opt_first = optim.Adam(first.parameters(), lr=1e-3)
    opt_second = optim.Adam(second.parameters(), lr=1e-3)
    learner_first = TorchLearner(first, opt_first, value_head="wdl")
    learner_second = TorchLearner(second, opt_second, value_head="wdl")

    metrics = learner_first.train_step(batch)
    assert all(math.isfinite(v) for v in metrics.values())
    learner_second.load_state_dict(learner_first.state_dict())

    # Same restored state + same batch â‡’ identical next-step metrics.
    metrics_again = learner_first.train_step(batch)
    metrics_restored = learner_second.train_step(batch)
    assert metrics_restored == pytest.approx(metrics_again, abs=0.0)


def test_torch_learner_rejects_empty_batch_and_bad_head():
    _, candidate = _fresh_pair()
    learner = TorchLearner(candidate, optim.Adam(candidate.parameters(), lr=1e-3))
    empty = ReplayBatch(states=(), policies=(), values=(), policy_masks=(), indices=())
    with pytest.raises(ValueError, match="non-empty"):
        learner.train_step(empty)
    with pytest.raises(ValueError, match="value_head"):
        TorchLearner(candidate, optim.Adam(candidate.parameters()), value_head="bogus")


def test_legacy_tuple_conversion_is_lossless_and_bit_exact():
    """C-2 wiring: the pipeline samples a legacy tuple; the conversion to
    ReplayBatch must be lossless so train_step matches the inline math on the
    original stacked tensors."""
    reference, candidate = _fresh_pair()
    g = torch.Generator().manual_seed(11)
    rows = 6
    tensors = torch.rand(rows, TINY_WDL.in_channels, 8, 8, generator=g)
    logits = torch.rand(rows, ACTIONS, generator=g)
    policies = logits / logits.sum(dim=-1, keepdim=True)
    values = torch.tensor([1.0, 0.0, -1.0, 0.37, -0.5, 0.5])
    masks = torch.tensor([1.0, 1.0, 0.0, 1.0, 1.0, 0.0])

    converted = replay_batch_from_legacy(tensors, policies, values, masks)
    # Lossless roundtrip: unbind/stack and float32->python->float32.
    assert torch.equal(torch.stack(list(converted.states)), tensors)
    assert torch.equal(torch.stack([torch.as_tensor(p, dtype=torch.float32) for p in converted.policies]), policies)
    assert converted.values == pytest.approx(values.tolist(), abs=0.0)
    assert converted.policy_masks == pytest.approx(masks.tolist(), abs=0.0)

    ref_opt = optim.Adam(reference.parameters(), lr=1e-3)
    cand_opt = optim.Adam(candidate.parameters(), lr=1e-3)
    learner = TorchLearner(candidate, cand_opt, value_head="wdl")

    expected = _reference_pipeline_step(
        reference, ref_opt, tensors, policies, values, masks, grad_clip=0.0
    )
    actual = learner.train_step(converted)
    for key, expected_value in expected.items():
        assert actual[key] == pytest.approx(expected_value, abs=0.0), key

    for (ref_name, ref_param), (cand_name, cand_param) in zip(
        reference.state_dict().items(), candidate.state_dict().items()
    ):
        assert ref_name == cand_name
        assert torch.equal(ref_param, cand_param), f"parameter diverged: {ref_name}"


def implements_protocol_ok(learner: TorchLearner) -> bool:
    from training.engine.learner import Learner as Protocol

    return isinstance(learner, Protocol)

def test_learner_batch_keeps_tensor_rows_from_legacy_sample():
    rows = 8
    tensors = torch.rand(rows, 3, 4, 4)
    policies = torch.rand(rows, 16)
    values = torch.rand(rows)
    masks = torch.ones(rows)
    batch = replay_batch_from_legacy(tensors, policies, values, masks)
    assert all(isinstance(policy, torch.Tensor) for policy in batch.policies)
    assert batch.policies[0].shape == (16,)
    assert batch.indices == tuple(range(rows))

    custom = replay_batch_from_legacy(tensors, policies, values, masks, indices=[7, 3, 1, 9, 0, 2, 4, 5])
    assert custom.indices == (7, 3, 1, 9, 0, 2, 4, 5)

def test_scalar_value_head_does_not_broadcast_against_unsqueezed_prediction():
    class UnsqueezedValueNet(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.policy_head = torch.nn.Linear(2, 4)
            self.value_head = torch.nn.Linear(2, 1)

        def forward(self, x):
            return self.policy_head(x), self.value_head(x)

    model = UnsqueezedValueNet()
    with torch.no_grad():
        model.value_head.weight.zero_()
        model.value_head.bias.copy_(torch.tensor([2.0]))
    learner = TorchLearner(
        model, optim.SGD(model.parameters(), lr=0.0), value_head="scalar"
    )
    batch = ReplayBatch(
        states=tuple(torch.zeros(2) for _ in range(3)),
        policies=tuple(torch.full((4,), 0.25) for _ in range(3)),
        values=(2.0, 2.0, 2.0),
        policy_masks=(1.0, 1.0, 1.0),
        indices=(0, 1, 2),
    )
    metrics = learner.train_step(batch)
    # (B,1) preds vs (B,) targets must be per-row MSE (0.0), not the
    # (B,B) broadcast matrix (which returned 1.333 with nonzero gradient).
    assert metrics["value_loss"] == pytest.approx(0.0, abs=1e-7)


def test_state_dict_round_trips_ema_shadow():
    from training.ema import EmaWeights

    model_a = GambitNet(TINY_WDL)
    model_b = GambitNet(TINY_WDL)
    ema_a = EmaWeights(model_a, decay=0.9)
    ema_b = EmaWeights(model_b, decay=0.9)
    learner_a = TorchLearner(model_a, optim.Adam(model_a.parameters()), ema=ema_a)
    learner_b = TorchLearner(model_b, optim.Adam(model_b.parameters()), ema=ema_b)

    with torch.no_grad():
        for param in model_a.parameters():
            param.add_(1.0)
    ema_a.update(model_a)

    state = learner_a.state_dict()
    assert "ema" in state
    learner_b.load_state_dict(state)
    for shadow_a, shadow_b in zip(
        ema_a.state_dict().values(), ema_b.state_dict().values(), strict=True
    ):
        assert torch.equal(shadow_a, shadow_b)
