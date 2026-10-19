"""Fit released FAIL-Detect networks on successful frozen-policy rollouts.

Explicit adaptation: checkpoint-normalized low-dimensional two-frame history;
RND conditions on 46 features and scores the eight executed 10D action slots.
Episode splits precede success filtering. No hard-condition test labels are used.
"""
import argparse
import gc
import fcntl
import os
import platform
import signal
import sys
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import time

import numpy as np
import torch

from dml_pilot.diffusion_backend import load_policy
from dml_pilot.engine import atomic_json
from dml_pilot.training import configure_device, train_fit, sha256_file, atomic_torch_save

FAIL_REV = 'b758e55f7c0c988188f2e4876ffc03ae8a3c30ed'


def released_modules():
    root = Path('artifacts/upstream/FAIL-Detect').resolve()
    if subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip() != FAIL_REV:
        raise ValueError('Unexpected FAIL-Detect revision')
    if subprocess.check_output(['git', '-C', str(root), 'diff', 'HEAD', '--'], text=True).strip():
        raise ValueError('Modified FAIL-Detect source')
    modules = []
    for name, path in [('rnd', 'UQ_baselines/RND/net.py'), ('flow', 'UQ_baselines/CFM/net_CFM.py'),
                       ('score', 'UQ_test/eval_load_baseline.py')]:
        spec = importlib.util.spec_from_file_location('released_'+name, root/path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        modules.append(module)
    return modules


def normalize(obs, full, norm):
    x = np.asarray(obs, dtype=np.float32) * norm['obs_scale'] + norm['obs_offset']
    a = np.asarray(full, dtype=np.float32)[..., 1:9, :] * norm['action_scale'] + norm['action_offset']
    return x.reshape(-1, 46), a.reshape(-1, 8, 10)


def load_success_windows(run, seed_lo, seed_hi, norm):
    xs, actions, groups, episodes, excluded = [], [], [], [], []
    for path in sorted(Path(run).glob('episode-*')):
        row = json.loads((path/'episode.json').read_text())
        if not seed_lo <= row['seed'] <= seed_hi:
            continue
        if not row['success']:
            excluded.append(row['seed'])
            continue
        with np.load(path/'natural.npz') as d:
            x, a = normalize(d['observation_history'], d['full_prediction'], norm)
        groups.append(np.arange(sum(map(len, xs)), sum(map(len, xs))+len(x)))
        xs.append(x); actions.append(a); episodes.append(row['seed'])
    if not xs:
        raise ValueError('No successful training windows')
    return torch.tensor(np.concatenate(xs)), torch.tensor(np.concatenate(actions)), groups, episodes, excluded


def make_model(method, rnd_module, flow_module):
    return rnd_module.RNDPolicy(input_dim=10, global_cond_dim=46) if method == 'RND' else flow_module.get_unet(10)


def objective(model, method, x, a, score_module, generator=None, noise=None, times=None):
    if method == 'RND':
        return model(a, x).mean()
    padded = score_module.adjust_xshape(x, 10)
    noise = torch.randn(padded.shape, generator=generator, device=x.device, dtype=x.dtype) if noise is None else noise
    t = torch.rand(len(x), generator=generator, device=x.device, dtype=x.dtype) if times is None else times
    target = noise-padded
    return (model(padded+t[:, None, None]*target, (t*100).long())-target).square().mean()


def prepare_data(run, config):
    policy, _ = load_policy(config['checkpoint'], config['upstream'])
    norm = {f'{key}_{field}': policy.normalizer[key].params_dict[field].detach().cpu().numpy().copy()
            for key in ['obs','action'] for field in ['scale','offset']}
    del policy
    gc.collect()
    tx, ta, groups, train_eps, train_excluded = load_success_windows(run, 1000, 1059, norm)
    vx, va, val_groups, val_eps, val_excluded = load_success_windows(run, 1060, 1079, norm)
    if (len(train_eps)+len(train_excluded) != 60 or len(val_eps)+len(val_excluded) != 20
            or set(train_eps+train_excluded) != set(range(1000,1060))
            or set(val_eps+val_excluded) != set(range(1060,1080))):
        raise ValueError('Incomplete training or validation episode cohort')
    indices = np.concatenate([g[np.linspace(0,len(g)-1,4).astype(int)] for g in val_groups])
    files = {str(p.relative_to(run)): sha256_file(p) for p in sorted(Path(run).rglob('*')) if p.is_file()}
    details = {'source_manifest_sha256': sha256_file(Path(run)/'manifest.json'),
               'source_files_sha256': hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest(),
               'train_episode_seeds': train_eps, 'validation_episode_seeds': val_eps,
               'excluded_failed_train_seeds': train_excluded, 'excluded_failed_validation_seeds': val_excluded,
               'train_windows': len(tx), 'validation_windows': len(indices)}
    return (tx, ta, groups, vx[indices], va[indices]), norm, details


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run', default='runs/can-diffusion-natural')
    p.add_argument('--config', default='configs/can_diffusion_pilot.json')
    p.add_argument('--output', default='runs/can-baselines-b8')
    p.add_argument('--steps', type=int, default=600)
    p.add_argument('--budgets', type=int, nargs='+')
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--seeds', nargs='+', type=int, default=[11,22,33])
    p.add_argument('--device', default='cpu')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--checkpoint-every', type=int, default=250)
    p.add_argument('--validation-every', type=int, default=50)
    p.add_argument('--deadline-unix', type=float, default=float('inf'))
    args = p.parse_args()
    budgets = sorted(set(args.budgets or [args.steps]))
    if (args.steps < 1 or args.batch_size < 1 or budgets[0] < 1 or budgets[-1] != args.steps
            or len(set(args.seeds)) != len(args.seeds) or not args.seeds):
        raise ValueError('Invalid training budget or duplicate seeds')
    device = configure_device(args.device)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    lock = (out/'.writer.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    stopped = []
    for sig in (signal.SIGTERM, signal.SIGUSR1, signal.SIGINT):
        signal.signal(sig, lambda signum, frame: stopped.append(signum))
    config = json.loads(Path(args.config).read_text())
    data, norm, details = prepare_data(args.run, config)
    rnd, flow, score = released_modules()
    manifest = {**details, 'schema': 2, 'source_run': args.run,
        'driver_sha256': sha256_file(__file__),
        'training_module_sha256': sha256_file(Path('src/dml_pilot/training.py')),
        'upstream_revision': FAIL_REV, 'steps': args.steps, 'budgets': budgets,
        'batch_size': args.batch_size, 'seeds': args.seeds, 'device': str(device),
        'validation_every': args.validation_every, 'checkpoint_every': args.checkpoint_every,
        'policy_config': config, 'torch_version': torch.__version__, 'python': platform.python_version(),
        'platform': platform.platform(), 'numpy_version': np.__version__,
        'cuda_build': torch.version.cuda, 'cudnn': torch.backends.cudnn.version(),
        'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
        'gpu_driver': subprocess.check_output(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],
                      text=True).splitlines()[0] if device.type == 'cuda' else None,
        'cublas_workspace_config': os.environ['CUBLAS_WORKSPACE_CONFIG'],
        'deterministic_algorithms': True, 'tf32': False, 'mixed_precision': False,
        'optimizer': 'Adam lr=1e-4, foreach=False; no weight decay',
        'sampling': 'Uniform episode, then uniform query within episode, with replacement',
        'selection': 'Minimum fixed successful validation objective within each update budget; no failure labels',
        'normalization': 'Frozen official policy checkpoint affine normalizers; no test fit or clipping',
        'adaptations': ['46D low-dimensional condition', 'RND uses eight executed action slots',
                        'Explicit update-budget study, not the paper training schedule'],
        'training_environment': 'Original nominal-friction Can; only successful policy rollouts',
        'supervision': 'Success-only novelty detection; no candidate outcome or hard-condition failure labels'}
    manifest_path = out/'manifest.json'
    if manifest_path.exists():
        if not args.resume or json.loads(manifest_path.read_text()) != manifest:
            raise ValueError('Existing run requires --resume with identical code, data, runtime and settings')
        with np.load(out/'normalizer.npz') as saved:
            if set(saved.files) != set(norm) or any(not np.array_equal(saved[k], v) for k,v in norm.items()):
                raise ValueError('Normalizer changed')
    else:
        if any(path.name != '.writer.lock' for path in out.iterdir()):
            raise ValueError('Orphan training directory without manifest')
        np.savez(out/'normalizer.npz', **norm)
        atomic_json(manifest_path, manifest)
    identity = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    all_results = {budget: [] for budget in budgets}
    for method in ['RND', 'logpZO']:
        for seed in args.seeds:
            result = train_fit(lambda m: make_model(m, rnd, flow),
                lambda m, name, x, a, g: objective(m, name, x, a, score, g),
                method, seed, data, out/'fits'/f'{method}-{seed}', identity,
                device=device, steps=args.steps, batch_size=args.batch_size, budgets=budgets,
                validation_every=args.validation_every, checkpoint_every=args.checkpoint_every,
                resume=args.resume, compact_completed=True,
                should_stop=lambda: bool(stopped) or time.time() >= args.deadline_unix)
            for budget in budgets:
                row = result['budget_results'].get(str(budget))
                if row is None:
                    continue
                dest = out/f'budget-{budget}'
                dest.mkdir(exist_ok=True)
                atomic_json(dest/'manifest.json', {**manifest, 'steps': budget, 'parent_manifest_sha256': identity})
                if not (dest/'normalizer.npz').exists():
                    os.link(out/'normalizer.npz', dest/'normalizer.npz')
                source = out/'fits'/f'{method}-{seed}'/f'budget-{budget}.pt'
                target = dest/f'{method}-{seed}.pt'
                if target.exists():
                    if sha256_file(target) != row['checkpoint_sha256']:
                        raise ValueError('Budget export changed')
                else:
                    os.link(source, target)
                all_results[budget].append(row)
                atomic_json(dest/'summary.json', all_results[budget])
            if not result['complete']:
                atomic_json(out/'status.json', {'status': 'paused', 'method': method, 'seed': seed,
                                              'step': result['step'], 'reason': 'signal or deadline'})
                return 75
            gc.collect()
            if device.type == 'cuda':
                torch.cuda.empty_cache()
    atomic_json(out/'summary.json', all_results[budgets[-1]])
    atomic_json(out/'status.json', {'status': 'complete', 'fits': 2*len(args.seeds), 'budgets': budgets})
    return 0


if __name__ == '__main__':
    sys.exit(main())
