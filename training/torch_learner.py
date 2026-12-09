"""Torch-backed implementation of the engine `Learner` protocol (plan Phase C).

Extracts the v2 pipeline's optimize step (``training/pipeline.py`` lines
~1171-1192) behind the :class:`training.engine.learner.Learner` boundary:

* masked soft policy cross-entropy (``-(p * log_softmax(z)).sum(-1)`` weighted
  by ``policy_mask`` — WP2 PCR rows carry mask 0.0 and train value only);
* value loss per head: soft W/D/L cross-entropy (TRN-001) or scalar MSE;
* zero-grad → forward → backward → optional grad-clip → step → optional EMA.

The engine package itself stays torch-free; this module is the trainer-side
bridge. ``run_training`` remains the default path until the opt-in gate
(plan Phase F); this module is proven by bit-exact parity tests against the
pipeline's inline math (``tests/test_torch_learner.py``).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from torch import optim

from training.engine.learner import Learner, ReplayBatch
from training.value_targets import wdl_soft_cross_entropy

__all__ = ["TorchLearner"]


class TorchLearner:
    """Optimize-step learner with the pipeline's exact loss semantics."""

    def __init__(
        self,
        model: torch.nn.Module,
        optimizer: optim.Optimizer,
        *,
        value_head: str = "wdl",
        grad_clip: float = 0.0,
        ema: Any = None,
        device: torch.device | None = None,
    ) -> None:
        if value_head not in ("wdl", "scalar"):
            raise ValueError(f"unsupported value_head: {value_head!r}")
        self.model = model
        self.optimizer = optimizer
        self.value_head = value_head
        self.grad_clip = float(grad_clip)
        self.ema = ema
        self.device = device

    def _to_device(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor if self.device is None else tensor.to(self.device)

    def train_step(self, batch: ReplayBatch[Any]) -> Mapping[str, float]:
        """One optimize step over ``batch``; returns scalar loss metrics."""

        if len(batch) == 0:
            raise ValueError("train_step requires a non-empty batch")

        # Pipeline shapes: stacked float32 planes (B, C, 8, 8), policy rows
        # (B, A), scalar values (B,), masks (B,). Bulk stacking is numerically
        # identical to the pipeline's per-row torch.FloatTensor construction.
        tensors = torch.stack([torch.as_tensor(state) for state in batch.states]).float()
        policies = torch.stack(
            [torch.as_tensor(policy, dtype=torch.float32) for policy in batch.policies]
        )
        values = torch.tensor(list(batch.values), dtype=torch.float32)
        masks = torch.tensor(list(batch.policy_masks), dtype=torch.float32)
        tensors = self._to_device(tensors)
        policies = self._to_device(policies)
        values = self._to_device(values)
        masks = self._to_device(masks)

        self.model.train()
        self.optimizer.zero_grad()
        pred_policy, pred_value = self.model(tensors)
        log_probs = torch.log_softmax(pred_policy, dim=-1)
        # WP2: PCR fast rows carry an all-zero policy and mask 0.0 —
        # they train the value head only.
        per_row_policy = -(policies * log_probs).sum(dim=-1)
        policy_loss = (per_row_policy * masks).sum() / masks.sum().clamp(min=1.0)
        if self.value_head == "wdl":
            # TRN-001: soft cross-entropy on W/D/L distributions from the
            # mover's perspective; exact terminals stay one-hot.
            value_loss = wdl_soft_cross_entropy(pred_value, values)
        else:
            value_loss = torch.nn.functional.mse_loss(pred_value, values)
        loss = policy_loss + value_loss
        loss.backward()
        if self.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
        self.optimizer.step()
        if self.ema is not None:
            self.ema.update(self.model)
        return {
            "loss": float(loss.item()),
            "policy_loss": float(policy_loss.item()),
            "value_loss": float(value_loss.item()),
        }

    def state_dict(self) -> Mapping[str, object]:
        return {
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
        }

    def load_state_dict(self, state: Mapping[str, object]) -> None:
        self.model.load_state_dict(state["model"])  # type: ignore[arg-type]
        self.optimizer.load_state_dict(state["optimizer"])  # type: ignore[arg-type]


def implements_protocol(learner: TorchLearner) -> bool:
    """Runtime conformance to the engine ``Learner`` protocol."""

    return isinstance(learner, Learner)


def replay_batch_from_legacy(
    tensors: torch.Tensor,
    policies: torch.Tensor,
    values: torch.Tensor,
    masks: torch.Tensor,
) -> ReplayBatch[Any]:
    """Adapt one legacy ``TrainingBuffer.sample()`` tuple into a ReplayBatch.

    The pipeline's buffer returns stacked CPU tensors (float32); the engine
    contract wants per-row states and python floats. The roundtrip is exact:
    ``unbind`` is a view, and float32 → python float → float32 conversion is
    lossless. Proven bit-exact by ``tests/test_torch_learner.py``.
    """

    if tensors.ndim < 1:
        raise ValueError("legacy tensors must be a stacked batch")
    return ReplayBatch(
        states=tuple(tensors.unbind(0)),
        policies=tuple(policies.unbind(0)),
        values=tuple(values.tolist()),
        policy_masks=tuple(masks.tolist()),
        indices=tuple(range(tensors.shape[0])),
    )
