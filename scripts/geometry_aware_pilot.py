"""Information-matched object-centered position inputs with a fixed fitting budget."""
import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from scipy.spatial.transform import Rotation

from action_fixed_budget import fixed_fit
from action_representation_study import sha, write, summarize, digest_state


class GeometryHead(nn.Module):
    def __init__(self, width=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(118, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU(), nn.Linear(width, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def matched_heads(seed, width=64, offset=50000):
    torch.manual_seed(seed + offset)
    absolute = GeometryHead(width)
    centered = copy.deepcopy(absolute)
    with torch.no_grad():
        w = absolute.net[0].weight
        centered.net[0].weight[:, 64:67] = w[:, 64:67] + w[:, 67:70] + w[:, 70:94].reshape(width, 8, 3).sum(1)
    return {'absolute': absolute, 'object_centered': centered}


def extract(raw):
    assert raw.ndim == 4 and raw.shape[1:] == (5, 6, 127) and np.isfinite(raw).all()
    for a in range(1, 5):
        np.testing.assert_array_equal(raw[:, a, :-1], raw[:, 0, :-1])
        np.testing.assert_array_equal(raw[:, a, -1, :46], raw[:, 0, -1, :46])
        np.testing.assert_array_equal(raw[:, a, -1, 126:], raw[:, 0, -1, 126:])
    obs = raw[:, 0, -1, :46].reshape(-1, 2, 23).astype(np.float64)
    return {'object': obs[:, -1, 0:3], 'eef': obs[:, -1, 14:17],
            'xyz': raw[:, :, -1, 46:126].reshape(-1, 5, 8, 10)[..., :3].reshape(-1, 5, 24).astype(np.float64),
            'observation_frames': obs}


def observed_geometry_check(obs):
    flat = obs.reshape(-1, 23)
    rotation = Rotation.from_quat(flat[:, 17:21])
    reconstructed = rotation.inv().apply(flat[:, :3] - flat[:, 14:17])
    error = float(np.max(np.abs(reconstructed - flat[:, 7:10])))
    assert error < 2e-6, ('recorded object/eef frame mismatch', error)
    return error


def build_features(context, fields, means, scale=.01):
    obj = (fields['object'] - means['object']) / scale
    eef = (fields['eef'] - means['eef']) / scale
    nominal = (fields['xyz'][:, 0] - means['nominal']) / scale
    residual = (fields['xyz'] - fields['xyz'][:, :1]) / scale
    common = np.concatenate([context, obj, eef, nominal], -1)
    absolute = np.concatenate([np.repeat(common[:, None], 5, 1), residual], -1)
    centered = absolute.copy()
    centered[:, :, 67:70] -= obj[:, None]
    centered[:, :, 70:94] -= np.tile(obj, (1, 8))[:, None]
    return {'absolute': absolute.astype(np.float32), 'object_centered': centered.astype(np.float32)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    cfg, manifest = json.loads(args.config.read_text()), json.loads(args.manifest.read_text())
    assert cfg['representations'] == ['absolute', 'object_centered'] and cfg['seeds'] == [11, 22, 33]
    for path, digest in manifest['files'].items():
        assert sha(path) == digest, path
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    out = args.output; out.mkdir(parents=True, exist_ok=False)
    identity = {'config_sha256': sha(args.config), 'manifest_sha256': sha(args.manifest),
                'source_hashes': {p.name: sha(p) for p in Path(__file__).parent.glob('*.py')}}
    write(out / 'identity.json', identity)
    started = time.time()
    with np.load(manifest['data'], allow_pickle=False) as f:
        assert not any('test' in k for k in f.files)
        assert f['train_seeds'].tolist() == list(range(28000, 28128))
        assert f['selection_seeds'].tolist() == list(range(28200, 28232))
        raw = {role: f[role + '_x'].copy() for role in ['train', 'selection']}
        y = torch.from_numpy(f['train_y'].copy()).float()
    fields = {role: extract(x) for role, x in raw.items()}
    geometry_errors = {role: observed_geometry_check(f['observation_frames']) for role, f in fields.items()}
    means = {'object': fields['train']['object'].mean(0), 'eef': fields['train']['eef'].mean(0),
             'nominal': fields['train']['xyz'][:, 0].mean(0)}
    np.savez(out / 'position_means.npz', **means)
    result = {'identity': identity, 'members': {}, 'ensembles': {}, 'initialization': {},
              'observed_geometry_errors': geometry_errors, 'endpoint_update': cfg['updates'],
              'source_counts': {'train': 128, 'selection': 32}, 'test_data_loaded': False}
    features_dir = Path(manifest['previous_fit'])
    receipts = {}
    for seed in cfg['seeds']:
        with np.load(features_dir / f'features-{seed}.npz') as cached:
            features = {role: build_features(cached[f'{role}_relative'][:, 0, :64].astype(float), fields[role], means, cfg['physical_scale_m'])
                        for role in fields}
        np.savez_compressed(out / f'features-{seed}.npz', **{f'{role}_{rep}': x for role, pairs in features.items() for rep, x in pairs.items()})
        heads = matched_heads(seed, cfg['head_width'], cfg['head_seed_offset'])
        assert all(sum(p.numel() for p in head.parameters()) == cfg['parameters'] == 11841 for head in heads.values())
        with torch.inference_mode():
            init_error = max(float((heads['absolute'](torch.from_numpy(features[role]['absolute']))
                                  - heads['object_centered'](torch.from_numpy(features[role]['object_centered']))).abs().max()) for role in features)
        assert init_error < 2e-5
        result['initialization'][str(seed)] = {'parameter_count_each': 11841, 'max_initial_function_error': init_error}
        for rep, initial in heads.items():
            key = f'{rep}-{seed}'
            torch.save(initial.state_dict(), out / f'initial-{key}.pt')
            x = torch.from_numpy(features['train'][rep])
            assert x.shape == (128, 5, 118) and y.shape == (128, 5, 8)
            _, receipt = fixed_fit(initial, x, y, cfg, out / key)
            receipt.update(identity=identity, representation=rep, seed=seed)
            write(out / key / 'receipt.json', receipt); receipts[key] = receipt
            write(out / 'status.json', {'phase': 'fitting', 'completed_fits': len(receipts), 'last_completed': key})
            print(key, 'finished', flush=True)
    write(out / 'training_complete.json', {'completed_fits': 6, 'updates_each': cfg['updates'],
          'elapsed_seconds': time.time() - started, 'receipt_hashes': {k: sha(out / k / 'receipt.json') for k in receipts}})
    with np.load(manifest['data'], allow_pickle=False) as f:
        outcomes = {role: f[role + '_y'].copy() for role in fields}
    predictions = {rep: {role: {step: [] for step in cfg['record_updates']} for role in fields} for rep in cfg['representations']}
    for key, receipt in receipts.items():
        rep, seed = receipt['representation'], receipt['seed']
        result['members'][key] = {'history': [], 'clip_events': receipt['clip_events'], 'maximum_gradient_norm': receipt['maximum_gradient_norm']}
        with np.load(out / f'features-{seed}.npz') as features:
            for step in cfg['record_updates']:
                path = out / key / f'update-{step}.pt'; assert sha(path) == receipt['snapshots'][str(step)]
                head = GeometryHead(cfg['head_width']); head.load_state_dict(torch.load(path, weights_only=False, map_location='cpu'))
                row = {'update': step}
                for role in fields:
                    with torch.inference_mode():
                        logits = head(torch.from_numpy(features[f'{role}_{rep}'])).numpy()
                    row[role] = summarize(logits, outcomes[role]); predictions[rep][role][step].append(logits)
                result['members'][key]['history'].append(row)
    for rep in cfg['representations']:
        result['ensembles'][rep] = {'history': []}
        for step in cfg['record_updates']:
            row = {'update': step}
            for role in fields:
                logits = np.stack(predictions[rep][role][step]); np.save(out / f'predictions-{rep}-{role}-{step}.npy', logits)
                row[role] = summarize(logits.mean(0), outcomes[role])
            result['ensembles'][rep]['history'].append(row)
    result['primary_development_difference'] = (result['ensembles']['object_centered']['history'][-1]['selection']['difference_mse']
                                               - result['ensembles']['absolute']['history'][-1]['selection']['difference_mse'])
    result['zero_effect_mse'] = {role: float(np.mean((z.mean(-1)[:, 1:] - z.mean(-1)[:, :1])**2)) for role, z in outcomes.items()}
    result.update(complete=True, elapsed_seconds=time.time() - started)
    for path, digest in manifest['files'].items(): assert sha(path) == digest
    write(out / 'results.json', result)
    write(out / 'status.json', {'phase': 'complete', 'completed_fits': 6, 'elapsed_seconds': result['elapsed_seconds']})
    print(json.dumps({'complete': True, 'elapsed_seconds': result['elapsed_seconds']}), flush=True)


if __name__ == '__main__':
    main()
