"""Shared WDL target semantics used by training and frozen evaluation."""
import torch

from training.value_targets import wdl_class_targets, wdl_distributions, wdl_soft_cross_entropy


def test_exact_terminal_values_are_one_hot():
    values = torch.tensor([1.0, 0.0, -1.0])
    dist = wdl_distributions(values)
    assert torch.equal(dist, torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]))
    assert wdl_class_targets(values).tolist() == [0, 1, 2]


def test_continuous_values_keep_expected_score():
    values = torch.tensor([0.5, -0.5, 0.25, -0.25])
    dist = wdl_distributions(values)
    assert torch.all(dist >= 0)
    assert torch.allclose(dist.sum(dim=-1), torch.ones(4))
    expected = dist[:, 0] + 0.5 * dist[:, 1]
    assert torch.allclose(expected, (values + 1.0) / 2.0)


def test_soft_loss_prefers_matching_distribution():
    values = torch.tensor([0.5, -0.5])
    target = wdl_distributions(values)
    logits = torch.log(target.clamp(min=1e-6))
    inverted = torch.log(target.flip(-1).clamp(min=1e-6))
    assert wdl_soft_cross_entropy(logits, values) < wdl_soft_cross_entropy(inverted, values)
