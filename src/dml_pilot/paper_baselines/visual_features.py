"""Causal local diagnostic interface; no continuation outcomes are inputs."""
from __future__ import annotations
import numpy as np
import torch


def decision_prefix(encoded, rgb_steps, commands, *, first=40, decision=60):
    """Select exact prefix from a natural record, even if it contains later RGB."""
    steps=np.asarray(rgb_steps)
    wanted=np.arange(first,decision+1)
    indices=np.searchsorted(steps,wanted)
    if len(steps)==0 or (indices>=len(steps)).any() or not np.array_equal(steps[indices],wanted):
        raise ValueError('Missing consecutive decision-prefix observations')
    z=np.asarray(encoded)[indices]
    a=np.asarray(commands)[first:decision]
    if z.ndim!=3 or a.shape!=(decision-first,7) or not np.isfinite(z).all() or not np.isfinite(a).all():
        raise ValueError('Invalid causal RGB/control alignment')
    return np.ascontiguousarray(z),np.ascontiguousarray(a)


@torch.inference_mode()
def past_risk_features(predictor, observed, executed):
    if predictor.training:raise ValueError('Freeze predictor before feature extraction')
    if observed.ndim!=3 or executed.shape!=(len(observed)-1,7):
        raise ValueError('Require T actual observations and T-1 executed controls')
    history=[]
    for t in range(len(executed)):
        start=max(0,t+1-predictor.context_frames)
        history.append(predictor(observed[start:t+1][None],executed[start:t+1][None])[0,-1].mean(0))
    return torch.stack(history)


@torch.inference_mode()
def readout_features(predictor, observed, executed, candidates, *, first=40, horizon=400, past=None):
    """Past one-step predictions plus six-step candidate imagination.

    observed: actual RGB tokens through decision. executed: past controls only.
    candidates: complete executable prefixes known before outcomes. Each candidate
    receives identical past prediction history; spatial token averaging follows
    the Foresight head interface. Progress uses only actually observed frames.
    """
    if predictor.training:raise ValueError('Freeze predictor before feature extraction')
    if observed.ndim!=3 or executed.shape!=(len(observed)-1,7):
        raise ValueError('Require T actual observations and T-1 executed controls')
    if candidates.ndim!=3 or candidates.shape[-1]!=7 or candidates.shape[1]!=6:
        raise ValueError('Require [candidates,6,7] known command prefixes')
    if past is None:past=past_risk_features(predictor,observed,executed)
    if past.shape!=(len(executed),observed.shape[-1]):raise ValueError('Invalid cached history')
    n=min(predictor.context_frames,len(observed))
    future=predictor.candidate_prefixes(observed[-n:],executed[-(n-1):] if n>1 else executed[:0],candidates).mean(2)
    risk=torch.cat([past[None].expand(len(candidates),-1,-1),future],dim=1)
    predicted_steps=torch.arange(first+1,first+1+risk.shape[1],device=risk.device)
    remaining=(horizon-predicted_steps).to(risk.dtype)/horizon
    if ((remaining<0)|(remaining>1)).any():raise ValueError('Predictions exceed task deadline')
    return {'predicted':risk,'observed':observed.mean(1),
            'remaining':remaining[None].expand(len(candidates),-1),
            'predicted_steps':predicted_steps}
