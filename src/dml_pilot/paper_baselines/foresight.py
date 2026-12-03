"""Foresight Appendix 7 causal head and Appendix 9 band equations.

Source: https://arxiv.org/html/2606.23085v1
This is an independently written component reconstruction. It is not a fitted
Foresight model: the V-JEPA encoder/predictor and their temporal interface remain
external. Unspecified activation and calibration conventions must be explicit.
"""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn


class CausalFailureTransformer(nn.Module):
    """The stated 1408 -> 256, two-layer, four-head pre-norm architecture.

    Returns logits for numerically stable training; sigmoid gives paper scores.
    ``activation`` is required because Appendix 7 does not specify it. Padding
    must be a right-padded suffix; prediction tokens must already be causal.
    This head cannot make noncausal visual preprocessing safe.
    """

    def __init__(self, *, activation: str):
        super().__init__()
        if activation not in {"relu", "gelu"}:
            raise ValueError("Declare relu or gelu; the paper leaves this unspecified")
        self.projection = nn.Linear(1408, 256)
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=256, nhead=4, dim_feedforward=1024, dropout=0.1,
                activation=activation, batch_first=True, norm_first=True,
            ) for _ in range(2)
        ])
        self.readout = nn.Linear(256, 1)

    def forward(self, predicted_latents: torch.Tensor,
                valid: torch.Tensor | None = None) -> torch.Tensor:
        if predicted_latents.ndim != 3 or predicted_latents.shape[-1] != 1408:
            raise ValueError("Expected [episode, query, 1408] predicted latents")
        b, t, _ = predicted_latents.shape
        if b == 0 or t == 0:
            raise ValueError("Empty sequences are not detector inputs")
        if valid is None:
            valid = torch.ones((b, t), dtype=torch.bool, device=predicted_latents.device)
        if valid.shape != (b, t) or valid.dtype != torch.bool:
            raise ValueError("valid must be a boolean [episode, query] mask")
        if not valid[:, 0].all() or ((~valid[:, :-1]) & valid[:, 1:]).any():
            raise ValueError("Each episode needs a nonempty prefix with right padding")
        if not torch.isfinite(predicted_latents[valid]).all():
            raise ValueError("Nonfinite valid latent")
        # Remove padded NaNs before attention; masking alone does not sanitize Q/K/V.
        z = torch.where(valid[..., None], predicted_latents, 0.0)
        x = self.projection(z)
        positions = torch.arange(t, device=x.device, dtype=torch.float32)[:, None]
        rates = torch.exp(torch.arange(0, 256, 2, device=x.device, dtype=torch.float32)
                          * (-math.log(10000.0) / 256))
        pe = torch.empty((t, 256), device=x.device, dtype=torch.float32)
        pe[:, 0::2] = torch.sin(positions * rates)
        pe[:, 1::2] = torch.cos(positions * rates)
        x = x + pe.to(x.dtype)
        causal = torch.ones((t, t), dtype=torch.bool, device=x.device).triu(1)
        for layer in self.layers:
            x = layer(x, src_mask=causal, src_key_padding_mask=~valid)
        return self.readout(x).squeeze(-1).masked_fill(~valid, 0.0)

    @torch.inference_mode()
    def candidate_scores(self, past_predictions: torch.Tensor,
                         current_candidate_predictions: torch.Tensor) -> torch.Tensor:
        """Decision-use adaptation: append each candidate to the SAME past.

        Inputs are [past_query, 1408] and [candidate, 1408]. No candidate's
        prediction becomes another candidate's history. Eval mode is mandatory.
        This utility is not a published Foresight action-selection result.
        """
        if self.training:
            raise ValueError("Candidate scoring requires eval mode")
        if (past_predictions.ndim != 2 or past_predictions.shape[-1] != 1408
                or current_candidate_predictions.ndim != 2
                or current_candidate_predictions.shape[-1] != 1408):
            raise ValueError("Expected past/candidate matrices with 1408 features")
        k = current_candidate_predictions.shape[0]
        histories = past_predictions.unsqueeze(0).expand(k, -1, -1)
        inputs = torch.cat([histories, current_candidate_predictions[:, None]], dim=1)
        return self(inputs)[:, -1].sigmoid()


def functional_band(success_scores, scale, *, alpha: float, quantile_method: str):
    """Equations 14–17 on an explicitly aligned calibration time grid.

    ``scale`` is supplied: the paper does not fully specify its estimator or
    zero-variance handling. The NumPy quantile convention is also explicit.
    This reproduces the algebra, not an unconditional coverage guarantee.
    Irregular trajectory alignment and alpha selection are NOT guessed here.
    """
    scores = np.asarray(success_scores, dtype=np.float64)
    scale = np.asarray(scale, dtype=np.float64)
    if scores.ndim != 2 or min(scores.shape) == 0 or scale.shape != scores.shape[1:]:
        raise ValueError("Need nonempty [successful_episode, time] scores and [time] scale")
    if (not np.isfinite(scores).all() or not np.isfinite(scale).all()
            or np.any(scale <= 0) or np.any((scores < 0) | (scores > 1))):
        raise ValueError("Finite probabilities and strictly positive declared scale required")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")
    mean = scores.mean(axis=0)
    residual = ((scores - mean) / scale).max(axis=1)
    q = float(np.quantile(residual, 1 - alpha, method=quantile_method))
    return {"mean": mean, "scale": scale, "nonconformity": residual,
            "quantile": q, "threshold": mean + q * scale}


def paper_band_alarms(scores, threshold):
    """Paper Eq. 18: inclusive boundary, first crossing, then latched alarm.

    Separate from our frozen fixed-query diagnostic's strict-above convention.
    The caller must supply the same aligned query grid used for calibration.
    """
    scores=np.asarray(scores,dtype=np.float64);threshold=np.asarray(threshold,dtype=np.float64)
    if scores.ndim!=2 or min(scores.shape)==0 or threshold.shape!=scores.shape[1:]:
        raise ValueError('Need nonempty aligned score curves and one threshold per query')
    if not np.isfinite(scores).all() or not np.isfinite(threshold).all() or ((scores<0)|(scores>1)).any():
        raise ValueError('Finite probability scores and thresholds required')
    crossing=scores>=threshold
    first=np.where(crossing.any(1),crossing.argmax(1),-1)
    return {'crossing':crossing,'latched':np.maximum.accumulate(crossing,axis=1),'first_crossing_index':first}
