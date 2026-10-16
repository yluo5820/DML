"""Fit released FAIL-Detect networks on successful frozen-policy rollouts.

Explicit adaptation: checkpoint-normalized low-dimensional two-frame history;
RND conditions on 46 features and scores the eight executed 10D action slots.
Episode splits precede success filtering. No hard-condition test labels are used.
"""
import argparse
import gc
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


def objective(model, method, x, a, score_module, generator=None):
    if method == 'RND':
        return model(a, x).mean()
    padded = score_module.adjust_xshape(x, 10)
    noise = torch.randn(padded.shape, generator=generator)
    t = torch.rand(len(x), generator=generator)
    target = noise-padded
    return (model(padded+t[:, None, None]*target, (t*100).long())-target).square().mean()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run', default='runs/can-diffusion-natural')
    p.add_argument('--config', default='configs/can_diffusion_pilot.json')
    p.add_argument('--output', default='runs/can-baselines-b8')
    p.add_argument('--steps', type=int, default=600)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--seeds', nargs='+', type=int, default=[11,22,33])
    args = p.parse_args()
    if args.steps < 1 or args.batch_size < 1:
        raise ValueError('Positive training budget required')
    torch.set_num_threads(1)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    if (out/'manifest.json').exists():
        raise ValueError('Choose a new training directory; do not overwrite fitted models')
    config = json.loads(Path(args.config).read_text())
    policy, _ = load_policy(config['checkpoint'], config['upstream'])
    norm = {f'{key}_{field}': policy.normalizer[key].params_dict[field].detach().numpy().copy()
            for key in ['obs','action'] for field in ['scale','offset']}
    np.savez(out/'normalizer.npz', **norm)
    del policy
    gc.collect()
    rnd_module, flow_module, score_module = released_modules()
    train_x, train_a, groups, train_eps, train_excluded = load_success_windows(args.run, 1000, 1059, norm)
    val_x, val_a, _, val_eps, val_excluded = load_success_windows(args.run, 1060, 1079, norm)
    # Fixed stratified validation windows give every successful validation episode equal weight.
    _, _, val_groups, _, _ = load_success_windows(args.run, 1060, 1079, norm)
    val_indices = np.concatenate([g[np.linspace(0,len(g)-1,4).astype(int)] for g in val_groups])
    val_x, val_a = val_x[val_indices], val_a[val_indices]
    manifest = {'source_run': args.run, 'source_manifest_sha256': hashlib.sha256((Path(args.run)/'manifest.json').read_bytes()).hexdigest(),
                'driver_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'upstream_revision': FAIL_REV, 'steps': args.steps, 'batch_size': args.batch_size, 'seeds': args.seeds,
                'train_episode_seeds': train_eps, 'validation_episode_seeds': val_eps,
                'excluded_failed_train_seeds': train_excluded, 'excluded_failed_validation_seeds': val_excluded,
                'reserved_standard_calibration_seed_range': [1080,1099],
                'train_windows': len(train_x), 'validation_windows': len(val_x),
                'optimizer': 'Adam lr=1e-4; no weight decay',
                'sampling': 'Uniform episode, then uniform query within episode, with replacement',
                'selection': 'Minimum fixed successful validation objective at steps 0,50,... and final; no failure labels',
                'normalization': 'Frozen official policy checkpoint affine normalizers; no test fit or clipping',
                'adaptations': ['46D low-dimensional condition replaces visual feature condition',
                                'RND uses eight executed action slots; released temporal U-Net cannot accept length ten',
                                f'{args.steps}-update CPU budget, not the paper training schedule'],
                'training_environment': 'Original nominal-friction Can; only successful policy rollouts',
                'supervision': 'Success-only novelty detection; no candidate outcome or hard-condition failure labels'}
    atomic_json(out/'manifest.json', manifest)
    results = []
    for method in ['RND','logpZO']:
        for seed in args.seeds:
            torch.manual_seed(seed)
            rng = np.random.default_rng(seed)
            model = make_model(method, rnd_module, flow_module)
            optimizer = torch.optim.Adam(model.predictor.parameters() if method == 'RND' else model.parameters(), lr=1e-4)
            target_hash = None
            if method == 'RND':
                target_hash = hashlib.sha256(b''.join(v.numpy().tobytes() for v in model.target.state_dict().values())).hexdigest()
            trace, best, best_step = [], float('inf'), 0
            start = time.perf_counter()
            loss_sum = 0.
            for step in range(args.steps+1):
                if step % 50 == 0 or step == args.steps:
                    model.eval()
                    with torch.no_grad():
                        vg = torch.Generator().manual_seed(991)
                        losses = [float(objective(model,method,val_x[j:j+8],val_a[j:j+8],score_module,vg))
                                  for j in range(0,len(val_x),8)]
                        value = float(np.average(losses, weights=[len(val_x[j:j+8]) for j in range(0,len(val_x),8)]))
                    row = {'step': step, 'validation_loss': value, 'train_loss': loss_sum/min(50,step) if step else None}
                    trace.append(row); loss_sum=0.
                    if value < best:
                        best,best_step = value,step
                        torch.save({'model':model.state_dict(),'method':method,'seed':seed,'step':step}, out/f'{method}-{seed}.pt')
                    atomic_json(out/f'{method}-{seed}-trace.json', trace)
                    print(json.dumps({'method':method,'seed':seed,**row}),flush=True)
                if step == args.steps:
                    break
                ids = [int(rng.choice(groups[int(rng.integers(len(groups)))])) for _ in range(args.batch_size)]
                model.train(); optimizer.zero_grad(set_to_none=True)
                loss=objective(model,method,train_x[ids],train_a[ids],score_module)
                if not torch.isfinite(loss):
                    raise RuntimeError('Nonfinite training objective')
                loss.backward(); optimizer.step()
                loss_sum += float(loss.detach())
            if method == 'RND':
                assert target_hash == hashlib.sha256(b''.join(v.numpy().tobytes() for v in model.target.state_dict().values())).hexdigest()
            result={'method':method,'seed':seed,'updates':args.steps,'best_step':best_step,'validation_loss':best,
                    'initial_validation_loss':trace[0]['validation_loss'],'seconds':time.perf_counter()-start,
                    'checkpoint_sha256':hashlib.sha256((out/f'{method}-{seed}.pt').read_bytes()).hexdigest(),
                    'random_target_unchanged':method=='RND'}
            results.append(result); atomic_json(out/'summary.json',results)
            del model,optimizer,loss
            gc.collect()


if __name__=='__main__':
    main()
