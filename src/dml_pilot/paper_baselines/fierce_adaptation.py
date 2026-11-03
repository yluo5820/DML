"""Our FIERCE-inspired visual progress/risk evaluator, NOT released FIERCE.

Declared departures: shared frozen V-JEPA visual features instead of Cosmos;
no RBM1M/Robometer general pretraining, language encoder, or LoRA. The separate
action predictor uses the Foresight reconstruction interface. This component
does not implement or claim FIERCE's SAC/RLPD policy improvement results.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .foresight import CausalFailureTransformer


class ProgressRiskEvaluator(nn.Module):
    """Observed-history progress; predicted-history risk with remaining budget."""

    def __init__(self):
        super().__init__()
        # Separate causal heads: current candidate predictions never feed progress.
        self.progress = CausalFailureTransformer(activation="gelu")
        self.risk = CausalFailureTransformer(activation="gelu")
        self.budget_embedding = nn.Linear(1, 1408, bias=False)

    def forward(self, observed: torch.Tensor, predicted: torch.Tensor,
                remaining_fraction: torch.Tensor, valid: torch.Tensor):
        if observed.shape != predicted.shape or remaining_fraction.shape != observed.shape[:2]:
            raise ValueError("Observed/predicted histories and budgets must align")
        if valid.shape != remaining_fraction.shape or valid.dtype != torch.bool:
            raise ValueError("Need boolean query validity")
        remaining = remaining_fraction[valid]
        if not torch.isfinite(remaining).all() or ((remaining < 0) | (remaining > 1)).any():
            raise ValueError("Remaining budget must be finite and in [0,1]")
        clean_budget = torch.where(valid, remaining_fraction, 0.)
        risk_input = predicted + self.budget_embedding(clean_budget[..., None])
        return {"progress_logits": self.progress(observed, valid),
                "risk_logits": self.risk(risk_input, valid)}


def masked_progress_loss(logits: torch.Tensor, targets: torch.Tensor,
                         valid: torch.Tensor):
    """MSE on probabilities, averaged within episodes then across episodes.

    Labels must be declared by the data protocol. This does not manufacture
    dense progress from failed rollouts or equate elapsed time with progress.
    """
    if logits.ndim != 2 or targets.shape != logits.shape or valid.shape != logits.shape or valid.dtype != torch.bool:
        raise ValueError("Need matching [episode,query] targets/logits and boolean mask")
    if not torch.isfinite(logits[valid]).all() or not torch.isfinite(targets[valid]).all():
        raise ValueError("Nonfinite supervised progress value")
    if ((targets[valid] < 0) | (targets[valid] > 1)).any():
        raise ValueError("Progress targets must be in [0,1]")
    clean = torch.where(valid, logits, 0.)
    target = torch.where(valid, targets, 0.)
    loss = torch.where(valid, (clean.sigmoid() - target).square(), 0.)
    count = valid.sum(1)
    if not (count > 0).any():
        return clean.sum() * 0.
    return (loss.sum(1) / count.clamp_min(1))[count > 0].mean()


def preference_loss(preferred: torch.Tensor, other: torch.Tensor, valid: torch.Tensor):
    """Higher observed-progress logit is preferred; matched comparisons only."""
    if preferred.shape != other.shape or valid.shape != other.shape or valid.dtype != torch.bool:
        raise ValueError("Need aligned preference pairs and boolean validity")
    if not torch.isfinite(preferred[valid]).all() or not torch.isfinite(other[valid]).all():
        raise ValueError("Nonfinite valid preference")
    a, b = torch.where(valid, preferred, 0.), torch.where(valid, other, 0.)
    return F.softplus(b[valid] - a[valid]).mean() if valid.any() else (a.sum() + b.sum()) * 0.
