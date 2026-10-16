"""Numerical reference checks on saved development inputs, not detector accuracy.

Extract only inspected pure scoring methods from pinned source ASTs so numerical
verification does not require the authors' complete training/simulator stacks.
The extracted method bodies are executed unchanged; their hashes are recorded.
"""
import argparse
import ast
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Optional, Union, List, Dict, Callable, Any

import numpy as np
import torch
import torch.nn.functional as F
from sklearn import metrics

from dml_pilot.baseline_scores import diffusion_loss_samples, mmd_rbf, temporal_mmd
from dml_pilot.diffusion_backend import load_policy
from dml_pilot.engine import atomic_json


def reference_function(path, name, namespace, class_name=None):
    source = path.read_text()
    tree = ast.parse(source)
    body = tree.body
    if class_name:
        body = next(n for n in body if isinstance(n, ast.ClassDef) and n.name == class_name).body
    node = next(n for n in body if isinstance(n, ast.FunctionDef) and n.name == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), namespace)
    return namespace[name], hashlib.sha256(ast.get_source_segment(source, node).encode()).hexdigest()


def model_digest(policy):
    h = hashlib.sha256()
    for name, tensor in policy.state_dict().items():
        h.update(name.encode()); h.update(tensor.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', default='runs/can-diffusion-pilot')
    parser.add_argument('--config', default='configs/can_diffusion_pilot.json')
    parser.add_argument('--output', default='reports/diffusion-pilot-2026-10-16/baseline_verification.json')
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    torch.set_num_threads(1)
    policy, _ = load_policy(cfg['checkpoint'], cfg['upstream'])
    run = Path(args.run)
    episode_file = next(iter(sorted(run.glob('episodes/episode-*/episode.json'))))
    episode = json.loads(episode_file.read_text())
    sid = episode['records'][0]['state_id']
    source_file = episode_file.parent / sid / 'source.json'
    source = json.loads(source_file.read_text())
    records = [r for r in episode['records'] if r['state_id'] == sid]
    full = np.asarray([r['full_prediction'] for r in records])
    obs = np.asarray(source['observation_history'])
    generator = torch.Generator().manual_seed(1042)
    noise = torch.randn((100, 10, 10), generator=generator)
    times = torch.arange(100)
    rng_before = torch.get_rng_state().clone()
    digest_before = model_digest(policy)
    start = time.perf_counter()
    scores = diffusion_loss_samples(policy, obs, full, noise, times)
    latency = time.perf_counter()-start
    dag_path = Path('artifacts/upstream/DiffDAgger/diffdagger/agents/diffusion_policy.py')
    ref, ref_hash = reference_function(dag_path, 'compute_loss', {'torch': torch, 'F': F}, 'DiffusionPolicy')
    adapter = SimpleNamespace(self_cond=False, noise_scheduler=policy.noise_scheduler,
                              model={'model': {'policy_head': policy.model}})
    expected = []
    with torch.inference_mode():
        o = policy.normalizer['obs'].normalize(torch.tensor(obs, dtype=torch.float32))[None].repeat(100, 1, 1)
        for a in full:
            a = policy.normalizer['action'].normalize(torch.tensor(a, dtype=torch.float32))[None].repeat(100, 1, 1)
            expected.append(ref(adapter, o, a, times, noise).item())
    error = float(np.max(np.abs(scores.mean(axis=1)-expected)))
    assert error < 1e-6, error
    assert torch.equal(rng_before, torch.get_rng_state())
    assert digest_before == model_digest(policy)
    # Reverse candidate order and noise seed reproducibility are independent of
    # simulator state and must not change the corresponding losses.
    reverse = diffusion_loss_samples(policy, obs, full[::-1].copy(), noise, times)[::-1]
    np.testing.assert_array_equal(scores, reverse)

    # STAC on two actual consecutive natural-policy contexts, with fresh samples
    # used only for monitoring. A one-slot overlap is a checkpoint limitation.
    with np.load(episode_file.parent / 'proposals.npz') as proposals:
        histories = proposals['observation_history'][:2]
        steps = proposals['steps'][:2]
    assert list(steps) == [0, 8]
    draws = []
    sample_start = time.perf_counter()
    with torch.random.fork_rng(devices=[]), torch.inference_mode():
        for i, history in enumerate(histories):
            torch.manual_seed(3100+i)
            h = torch.tensor(history, dtype=torch.float32)[None].repeat(8, 1, 1)
            draws.append(policy.predict_action({'obs': h})['action_pred'].numpy())
    sample_seconds = time.perf_counter()-sample_start
    scale = policy.normalizer['action'].params_dict['scale'].detach().numpy()[:3]
    start = time.perf_counter()
    stac = temporal_mmd(draws[1], draws[0], position_scale=scale)
    stac_latency = time.perf_counter()-start
    sentinel_path = Path('artifacts/upstream/sentinel/sentinel/bc/ood_detection/error_utils.py')
    ns = dict(np=np, metrics=metrics, Optional=Optional, Union=Union)
    mmd_ref, mmd_hash = reference_function(sentinel_path, 'compute_mmd_rbf', ns)
    ns.update(List=List, Dict=Dict, Callable=Callable, Any=Any,
              CONSISTENCY_ERROR_FNS={}, CONSISTENCY_DIST_ERROR_FNS={'mmd_rbf': mmd_ref}, TRAJECTORY_ERRORS=set())
    temporal_ref, temporal_hash = reference_function(sentinel_path, 'compute_temporal_error', ns)
    reference_stac = temporal_ref('mmd_rbf', (draws[1][:, 1:, :3]*scale).astype(np.float64),
                                  (draws[0][:, 1:, :3]*scale).astype(np.float64),
                                  pred_horizon=9, exec_horizon=8, action_dim=3, num_robots=1,
                                  ignore_gripper=False, ignore_rotation=False, gamma='median')
    assert abs(stac-reference_stac) < 1e-10, (stac, reference_stac)
    assert torch.equal(rng_before, torch.get_rng_state())
    report = {
        'status': 'raw_score_numerical_verification_only', 'source_run': str(run),
        'state_id': sid, 'source_sha256': hashlib.sha256(source_file.read_bytes()).hexdigest(),
        'upstream_revisions': {name: subprocess.check_output(['git', '-C', f'artifacts/upstream/{name}', 'rev-parse', 'HEAD'], text=True).strip()
                               for name in ['diffusion_policy', 'DiffDAgger', 'sentinel', 'FAIL-Detect']},
        'diffusion_loss': {'reference': str(dag_path), 'function_sha256': ref_hash,
                          'samples': 100, 'timestep_sampling': 'one draw for each of 100 training timesteps',
                          'max_absolute_error': error, 'candidate_order_invariant': True,
                          'rng_unchanged': True, 'policy_weights_unchanged': True,
                          'seconds_for_four_candidates': latency,
                          'candidate_ids': [r['candidate_id'] for r in records],
                          'raw_risk_scores': scores.mean(axis=1).tolist(),
                          'interpretation': 'Higher loss = higher novelty risk; not a calibrated probability.',
                          'scope': 'Diff-DAgger Eq.2 score port using Can EMA transformer; not DAgger reproduction.'},
        'stac_mmd': {'reference': str(sentinel_path), 'function_sha256': mmd_hash,
                     'temporal_function_sha256': temporal_hash,
                     'samples_per_context': 8, 'overlap_future_steps': 1,
                     'score': stac, 'upstream_score': reference_stac,
                     'absolute_error': abs(stac-reference_stac), 'score_only_seconds': stac_latency,
                     'sampling_seconds_for_two_contexts': sample_seconds,
                     'scope': 'Single temporal MMD increment on normalized absolute xyz; no alarm calibration or cumulative detector evaluation.'},
        'limitations': ['Development inputs only; no AUROC or detector effectiveness claim.',
                        'STAC has only one future overlap slot with this checkpoint/execution horizon.',
                        'RND and logpZO need separate training and calibration; see their interface smoke report.']}
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    atomic_json(Path(args.output), report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
