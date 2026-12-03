"""Specified FIERCE loss/reward equations; no invented evaluator architecture.

Source: https://arxiv.org/html/2609.18651v1, equations 4–6 and dynamics loss.
These components require externally audited action/continuation correspondence.
They do not implement Cosmos feature extraction, RBM restoration, LoRA fitting,
or the SAC learning loop, whose missing settings are recorded in the report.
"""
from __future__ import annotations

import math

import torch
from torch.nn import functional as F


def _checked_mask(values: torch.Tensor, valid: torch.Tensor) -> None:
    if values.shape != valid.shape or valid.dtype != torch.bool:
        raise ValueError("A same-shaped boolean validity mask is required")
    if not torch.isfinite(values[valid]).all():
        raise ValueError("Nonfinite value at a valid query")


def episode_failure_loss(logits: torch.Tensor, success: torch.Tensor,
                         valid: torch.Tensor) -> torch.Tensor:
    """Eq. 4: mean within each nonempty episode, then mean over episodes.

    valid includes verified outcome, prefix, and continuation-policy checks.
    Unknown outcomes may be NaN only in episodes with no valid query.
    """
    if logits.ndim != 2 or success.shape != logits.shape[:1]:
        raise ValueError("Expected [episode, query] logits and [episode] success")
    _checked_mask(logits, valid)
    counts = valid.sum(1)
    eligible = counts > 0
    labels = success[eligible]
    if not torch.isfinite(labels).all() or not ((labels == 0) | (labels == 1)).all():
        raise ValueError("Valid queries require verified binary outcomes")
    clean_logits = torch.where(valid, logits, 0.0)
    clean_success = torch.where(eligible, success, 0.0)
    targets = (1.0 - clean_success[:, None]).expand_as(logits)
    loss = F.binary_cross_entropy_with_logits(clean_logits, targets, reduction="none")
    if not eligible.any():
        return clean_logits.sum() * 0.0
    episode_loss = torch.where(valid, loss, 0.0).sum(1) / counts.clamp_min(1)
    return episode_loss[eligible].mean()


def paired_risk_loss(better_logits: torch.Tensor, worse_logits: torch.Tensor,
                     valid_pair: torch.Tensor) -> torch.Tensor:
    """Eq. 5; valid_pair must certify matched source/policy/budget and ordering.

    Ties or uncertain empirical order must be masked by the data protocol. This
    function deliberately does not choose a statistical ordering threshold.
    """
    _checked_mask(better_logits, valid_pair)
    _checked_mask(worse_logits, valid_pair)
    better = torch.where(valid_pair, better_logits, 0.0)
    worse = torch.where(valid_pair, worse_logits, 0.0)
    if not valid_pair.any():
        return (better.sum() + worse.sum()) * 0.0
    return F.softplus(better[valid_pair] - worse[valid_pair]).mean()


def dynamics_loss(prediction: torch.Tensor, target: torch.Tensor,
                  fully_executed: torch.Tensor, *, feature_reduction: str) -> torch.Tensor:
    """L1 to a stop-gradient target; only fully executed prefixes are valid.

    Feature summation versus averaging is explicit, since the implementation
    scaling of the paper's L1 norm and its coefficient are not released.
    Valid queries are averaged after this feature reduction.
    """
    if feature_reduction not in {"mean", "sum"}:
        raise ValueError("Declare a feature reduction: mean or sum")
    if prediction.ndim < 2 or target.shape != prediction.shape:
        raise ValueError("Expected matching [query, ...latent] tensors")
    if fully_executed.shape != prediction.shape[:1] or fully_executed.dtype != torch.bool:
        raise ValueError("Need one boolean full-execution flag per query")
    mask = fully_executed.reshape((-1,) + (1,) * (prediction.ndim - 1)).expand_as(prediction)
    _checked_mask(prediction, mask)
    _checked_mask(target, mask)
    p = torch.where(mask, prediction, 0.0)
    t = torch.where(mask, target.detach(), 0.0)
    if not fully_executed.any():
        return p.sum() * 0.0
    error = (p[fully_executed] - t[fully_executed]).abs().flatten(1)
    reduced = error.mean(1) if feature_reduction == "mean" else error.sum(1)
    return reduced.mean()


def refinement_reward(progress: torch.Tensor, next_progress: torch.Tensor,
                      risk: torch.Tensor, success: torch.Tensor,
                      terminated: torch.Tensor, length: torch.Tensor, *,
                      gamma: float, dt: float, outcome_weight: float,
                      time_weight: float, risk_weight: float,
                      progress_weight: float) -> torch.Tensor:
    """Eq. 6, with zero terminal potential and discount per executed step.

    ``terminated`` means true task termination, not an external truncation.
    No default coefficients: numerical paper settings are not released.
    Unknown terminal outcomes and undefined post-reset contexts must be
    excluded by the caller, not imputed as failures.
    """
    if any(x.shape != progress.shape for x in
           (next_progress, risk, success, terminated, length)):
        raise ValueError("All transition fields must have the same shape")
    if terminated.dtype != torch.bool:
        raise ValueError("terminated must be boolean")
    coefficients = [gamma, dt, outcome_weight, time_weight, risk_weight, progress_weight]
    if (not all(math.isfinite(v) for v in coefficients) or not 0 <= gamma <= 1
            or dt <= 0 or any(v < 0 for v in coefficients[2:])):
        raise ValueError("Invalid reward coefficients")
    for x in (progress, risk, length):
        if not torch.isfinite(x).all():
            raise ValueError("Nonfinite transition field")
    if ((length <= 0) | (length != length.round())).any():
        raise ValueError("Executed lengths must be positive integers")
    if ((risk < 0) | (risk > 1)).any():
        raise ValueError("Risk must be in [0, 1]")
    labels = success[terminated]
    if not torch.isfinite(labels).all() or not ((labels == 0) | (labels == 1)).all():
        raise ValueError("True terminations require verified binary success")
    if not torch.isfinite(next_progress[~terminated]).all():
        raise ValueError("Nonterminal transitions need valid pre-reset next context")
    terminal = torch.where(terminated, success, 0.0)
    terminal_reward = torch.where(terminated, 2.0 * terminal - 1.0, 0.0)
    next_potential = torch.where(terminated, 0.0, next_progress)
    return (outcome_weight * terminal_reward - time_weight * length * dt
            - risk_weight * risk
            + progress_weight * (gamma ** length * next_potential - progress))
