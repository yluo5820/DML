"""Run released RND/logpZO networks on explicitly adapted low-dimensional inputs.

Two optimization steps check executable interfaces only. They are not trained
detectors and must never be included in a detector-performance leaderboard.
"""
import gc
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from dml_pilot.engine import atomic_json


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    torch.set_num_threads(1)
    torch.manual_seed(2026)
    upstream = Path('artifacts/upstream/FAIL-Detect').resolve()
    sys.path.insert(0, str(upstream))
    rnd_module = load_module('reference_rnd', upstream/'UQ_baselines/RND/net.py')
    flow_module = load_module('reference_cfm', upstream/'UQ_baselines/CFM/net_CFM.py')
    score_module = load_module('reference_scores', upstream/'UQ_test/eval_load_baseline.py')
    with h5py.File('artifacts/datasets/can_ph_low_dim_abs.hdf5') as data:
        observations, actions = [], []
        for name in ['demo_0', 'demo_1']:
            demo = data['data'][name]
            obs = np.concatenate([demo['obs'][key][:2] for key in
                                  ('object', 'robot0_eef_pos', 'robot0_eef_quat', 'robot0_gripper_qpos')], axis=-1)
            action = demo['actions'][:16]
            rot6d = Rotation.from_rotvec(action[:, 3:6]).as_matrix()[:, :2].reshape(-1, 6)
            observations.append(obs.reshape(-1))
            actions.append(np.concatenate((action[:, :3], rot6d, action[:, -1:]), axis=-1))
    x = torch.tensor(np.asarray(observations), dtype=torch.float32)
    a = torch.tensor(np.asarray(actions), dtype=torch.float32)
    # Explicitly low-dimensional Can adaptation: released model architecture,
    # 46 conditioning dimensions instead of released visual-policy features.
    start = time.perf_counter()
    rnd = rnd_module.RNDPolicy(input_dim=10, global_cond_dim=46)
    target_before = {k: v.detach().clone() for k, v in rnd.target.state_dict().items()}
    optimizer = torch.optim.Adam(rnd.predictor.parameters(), lr=1e-4)
    losses = []
    for _ in range(2):
        optimizer.zero_grad()
        loss = rnd(a, x).mean()
        assert torch.isfinite(loss)
        loss.backward()
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in rnd.predictor.parameters())
        optimizer.step()
        losses.append(loss.item())
    assert all(torch.equal(target_before[k], v) for k, v in rnd.target.state_dict().items())
    with torch.no_grad():
        expected = rnd.dist(rnd.predictor(a, torch.zeros(2), global_cond=x),
                            rnd.target(a, torch.zeros(2), global_cond=x)).sum(dim=1)
        actual = score_module.RND_UQ(rnd, a, x)
        error = float((expected-actual).abs().max())
        assert error == 0
        prefix = score_module.RND_UQ(rnd, a[:, :8], x)
        assert torch.isfinite(prefix).all()
        try:
            score_module.RND_UQ(rnd, a[:, :10], x)
        except RuntimeError as exc:
            horizon_ten = {'supported': False, 'error': str(exc)}
        else:
            horizon_ten = {'supported': True}
    rnd_report = {'status': 'released_network_forward_backward_smoke_with_46d_feature_adaptation',
                  'training_steps': 2, 'training_loss_trace_for_debugging_only': losses,
                  'target_unchanged': True, 'score_wrapper_max_error': error,
                  '16_step_input_passed': True, '8_step_input_passed': True,
                  '10_step_input': horizon_ten, 'seconds': time.perf_counter()-start}
    del rnd, optimizer, target_before, expected, actual, prefix, loss
    gc.collect()

    start = time.perf_counter()
    model = flow_module.get_unet(10)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    padded = score_module.adjust_xshape(x, 10)
    losses = []
    for _ in range(2):
        optimizer.zero_grad()
        noise = torch.randn_like(padded)
        target = noise-padded
        t = torch.rand(len(x))
        interpolated = padded + t[:, None, None]*target
        pred = model(interpolated, (t*100).long())
        loss = (pred-target).square().mean()
        assert torch.isfinite(loss)
        loss.backward()
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
        optimizer.step()
        losses.append(loss.item())
    model.eval()
    with torch.no_grad():
        actual = score_module.logpZO_UQ(model, x, task_name='can')
        expected = (padded + model(padded, torch.zeros(len(x)))).reshape(len(x), -1).square().sum(dim=1)
        error = float((expected-actual).abs().max())
        assert error == 0 and torch.isfinite(actual).all()
    logp_report = {'status': 'released_network_forward_backward_smoke_with_46d_feature_adaptation',
                   'training_steps': 2, 'training_loss_trace_for_debugging_only': losses,
                   'padded_observation_shape': list(padded.shape), 'score_wrapper_max_error': error,
                   'seconds': time.perf_counter()-start,
                   'score_semantics': 'Released logpZO_UQ returns squared norm of one-step transformed observations; higher is novelty risk. Not an exact log density.'}
    report = {'evidence_kind': 'interface_smoke_only_not_detector_effectiveness',
              'RND': rnd_report, 'logpZO': logp_report,
              'source_sha256': {str(p.relative_to(upstream)): hashlib.sha256(p.read_bytes()).hexdigest() for p in
                                [upstream/'UQ_baselines/RND/net.py', upstream/'UQ_baselines/CFM/net_CFM.py', upstream/'UQ_test/eval_load_baseline.py']},
              'adaptations': ['Two-step low-dimensional observations (46D) replace visual-policy features.',
                              'The full transformer prediction is length 10; released temporal U-Net requires a compatible length.',
                              'RND can use the 8 executed steps as an explicitly labeled adaptation; no padding-based reproduction claim.'],
              'limitations': ['Two demonstration windows and two updates only; weights intentionally not saved as trained detectors.',
                              'Need proper training split, normalization, successful calibration episodes and evaluation before reporting effectiveness.']}
    output = Path('reports/diffusion-pilot-2026-10-16/fail_detect_interface_verification.json')
    output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(output, report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
