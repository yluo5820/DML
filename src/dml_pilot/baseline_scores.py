"""Raw monitoring signals. No fitted alarm thresholds or reproduction claims.

Diffusion loss implements Diff-DAgger Eq. 2 on the frozen Can checkpoint.
STAC uses the Sentinel biased RBF MMD estimator on overlapping xyz predictions.
"""
from __future__ import annotations

import numpy as np


def diffusion_loss_samples(policy, observations, full_actions, noise, timesteps):
    """Return per-candidate, per-noise-draw losses; common draws across candidates.

    observations: (2,23), full_actions: (K,10,10), noise: (R,10,10), times: (R,).
    The full prediction, including unexecuted slots, is deliberately explicit.
    """
    import torch
    actions = torch.as_tensor(full_actions, dtype=policy.dtype, device=policy.device)
    obs = torch.as_tensor(observations, dtype=policy.dtype, device=policy.device)
    noise = torch.as_tensor(noise, dtype=policy.dtype, device=policy.device)
    times = torch.as_tensor(timesteps, dtype=torch.long, device=policy.device)
    if (actions.ndim != 3 or tuple(actions.shape[1:]) != (policy.horizon, policy.action_dim)
            or tuple(obs.shape) != (policy.n_obs_steps, policy.obs_dim)
            or noise.ndim != 3 or tuple(noise.shape[1:]) != tuple(actions.shape[1:])
            or tuple(times.shape) != (len(noise),) or len(noise) < 1 or len(actions) < 1):
        raise ValueError("Invalid diffusion score input shapes")
    if not all(torch.isfinite(x).all() for x in (actions, obs, noise)):
        raise ValueError("Nonfinite diffusion score inputs")
    if torch.any(times < 0) or torch.any(times >= policy.noise_scheduler.config.num_train_timesteps):
        raise ValueError("Invalid diffusion timestep")
    if not policy.obs_as_cond or policy.pred_action_steps_only:
        raise ValueError("This scorer requires full-horizon observation-conditioned policy")
    if policy.training:
        raise ValueError("Failure scoring requires eval mode")
    k, r = len(actions), len(noise)
    with torch.inference_mode():
        a = policy.normalizer['action'].normalize(actions).repeat_interleave(r, dim=0)
        o = policy.normalizer['obs'].normalize(obs)[None].expand(k*r, -1, -1)
        eps = noise.repeat(k, 1, 1)
        t = times.repeat(k)
        noisy = policy.noise_scheduler.add_noise(a, eps, t)
        pred = policy.model(noisy, t, o)
        prediction_type = policy.noise_scheduler.config.prediction_type
        if prediction_type == 'epsilon':
            target = eps
        elif prediction_type == 'sample':
            target = a
        elif prediction_type == 'v_prediction':
            target = policy.noise_scheduler.get_velocity(a, eps, t)
        else:
            raise ValueError(f"Unsupported prediction type {prediction_type}")
        losses = (pred-target).square().mean(dim=(-1, -2)).reshape(k, r)
    if not torch.isfinite(losses).all():
        raise ValueError("Nonfinite diffusion losses")
    return losses.cpu().numpy()


def mmd_rbf(x, y, gamma=None):
    """Sentinel's biased MMD estimator; median bandwidth when requested."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if (x.ndim != 2 or y.ndim != 2 or x.shape[1] != y.shape[1]
            or min(len(x), len(y), x.shape[1]) == 0 or not np.isfinite(x).all() or not np.isfinite(y).all()):
        raise ValueError("Expected finite nonempty sample matrices of equal feature dimension")
    if gamma == 'median':
        z = np.vstack((x, y))
        distances = np.sum((z[:, None]-z[None])**2, axis=-1)
        positive = distances[distances > 0]
        if not len(positive):
            return 0.0
        gamma = 1 / (2 * np.median(positive))
    elif gamma is None:
        gamma = 1 / x.shape[1]
    if not np.isfinite(gamma) or gamma <= 0:
        raise ValueError("Expected positive finite kernel gamma")
    def kernel(a, b):
        return np.exp(-gamma*np.sum((a[:, None]-b[None])**2, axis=-1))
    return float(kernel(x, x).mean()+kernel(y, y).mean()-2*kernel(x, y).mean())


def temporal_mmd(current, previous, execution_steps=8, execution_start=1, position_scale=None):
    """Distribution score for future absolute xyz overlap, excluding past slots.

    The official ten-slot checkpoint leaves ONE future slot after executing eight.
    Changing candidate actions at the current state does not change this monitor.
    """
    current, previous = np.asarray(current), np.asarray(previous)
    if (current.ndim != 3 or previous.ndim != 3 or current.shape[1:] != previous.shape[1:]
            or current.shape[-1] != 10 or execution_steps <= 0 or execution_start < 0):
        raise ValueError("Expected matching batches of full 10D policy predictions")
    overlap = current.shape[1] - execution_start - execution_steps
    if overlap <= 0:
        raise ValueError("No overlapping future predictions")
    scale = np.ones(3) if position_scale is None else np.asarray(position_scale)
    if scale.shape != (3,) or not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError("Expected three positive position scales")
    x = current[:, execution_start:execution_start+overlap, :3] * scale
    y = previous[:, execution_start+execution_steps:, :3] * scale
    return mmd_rbf(x.reshape(len(x), -1), y.reshape(len(y), -1), gamma='median')
