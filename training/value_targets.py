"""Shared WDL target semantics for training and evaluation.

Class order is always ``[win, draw, loss]`` from the mover's perspective.
Continuous values in ``[-1, 1]`` are represented as a distribution that
preserves the scalar expected score::

    E[score] = p_win + 0.5 * p_draw = (value + 1) / 2

Exact terminal values ``+1``, ``0`` and ``-1`` therefore become one-hot rows,
while engine/tablebase-style continuous values retain a graded signal.
"""
from __future__ import annotations

import torch


def wdl_distributions(values: torch.Tensor) -> torch.Tensor:
    """Map scalar values to ``(B, 3)`` W/D/L probability distributions."""
    values = values.float().clamp(-1.0, 1.0)
    win = values.clamp(min=0.0)
    loss = (-values).clamp(min=0.0)
    draw = (1.0 - win - loss).clamp(min=0.0)
    return torch.stack((win, draw, loss), dim=-1)


def wdl_class_targets(values: torch.Tensor) -> torch.Tensor:
    """Hard class indices for metrics/compatibility (0=win, 1=draw, 2=loss)."""
    targets = torch.ones(values.shape, dtype=torch.long, device=values.device)
    return torch.where(
        values > 0.5,
        torch.zeros_like(targets),
        torch.where(values < -0.5, torch.full_like(targets, 2), targets),
    )


def wdl_soft_cross_entropy(logits: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
    """Cross-entropy against the shared soft WDL distribution."""
    target = wdl_distributions(values).to(device=logits.device, dtype=logits.dtype)
    log_probs = torch.log_softmax(logits, dim=-1)
    return -(target * log_probs).sum(dim=-1).mean()
