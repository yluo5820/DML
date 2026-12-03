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
        # Our explicit lightweight task adaptation in place of unavailable
        # Cosmos/LoRA weights: shared trainable residual representation lets
        # progress supervision affect the risk representation too. The frozen
        # foundation encoder itself is unchanged. Start as an identity map.
        self.shared_adapter = nn.Sequential(nn.LayerNorm(1408), nn.Linear(1408, 256),
                                            nn.GELU(), nn.Linear(256, 1408))
        nn.init.zeros_(self.shared_adapter[-1].weight)
        nn.init.zeros_(self.shared_adapter[-1].bias)
        # Separate causal heads: current candidate predictions never feed progress.
        self.progress = CausalFailureTransformer(activation="gelu")
        self.risk = CausalFailureTransformer(activation="gelu")
        self.budget_embedding = nn.Linear(1, 1408, bias=False)

    def forward(self, observed: torch.Tensor, predicted: torch.Tensor,
                remaining_fraction: torch.Tensor, valid: torch.Tensor):
        if observed.shape != predicted.shape or remaining_fraction.shape != observed.shape[:2]:
            raise ValueError("Observed/predicted histories and budgets must align")
        return {"progress_logits":self.observed_progress(observed,valid),
                "risk_logits":self.predicted_risk(predicted,remaining_fraction,valid)}

    def observed_progress(self, observed: torch.Tensor, valid: torch.Tensor):
        """Actual history only; no invented observations for candidate futures."""
        if observed.ndim!=3 or valid.shape!=observed.shape[:2] or valid.dtype!=torch.bool:
            raise ValueError("Need observed [batch,time,feature] and boolean mask")
        clean=torch.where(valid[...,None],observed,0.)
        return self.progress(clean+self.shared_adapter(clean),valid)

    def predicted_risk(self, predicted: torch.Tensor, remaining_fraction: torch.Tensor,
                       valid: torch.Tensor):
        """May extend past observed history using action-conditioned predictions."""
        if predicted.ndim!=3 or remaining_fraction.shape!=predicted.shape[:2]:
            raise ValueError("Predicted history and budgets must align")
        if valid.shape != remaining_fraction.shape or valid.dtype != torch.bool:
            raise ValueError("Need boolean query validity")
        remaining = remaining_fraction[valid]
        if not torch.isfinite(remaining).all() or ((remaining < 0) | (remaining > 1)).any():
            raise ValueError("Remaining budget must be finite and in [0,1]")
        clean_budget = torch.where(valid, remaining_fraction, 0.)
        clean_predicted = torch.where(valid[..., None], predicted, 0.)
        risk_input = clean_predicted + self.shared_adapter(clean_predicted) + self.budget_embedding(clean_budget[..., None])
        return self.risk(risk_input, valid)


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
