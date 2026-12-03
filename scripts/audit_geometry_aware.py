"""Independent geometry extraction, initialization and fixed-endpoint audit."""
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import torch
from torch import nn

from audit_action_representation import forward, metrics, compare, state_hash
from presentation_detector import Detector

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'runs/geometry-aware-2026-11-01'
OUT = RUN / 'fit'
REPORT = ROOT / 'reports/geometry-aware-2026-11-01'


def read(p): return json.loads(p.read_text())
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    torch.set_num_threads(1)
    launch, cfg = read(REPORT / 'launch.json'), read(RUN / 'source/config.json')
    manifest, result = read(RUN / 'input-manifest.json'), read(OUT / 'results.json')
    for name, rec in launch['sources'].items():
        path = RUN / 'source' / name
        assert sha(path) == rec['sha256']
        committed = subprocess.check_output(['git', 'show', f"{launch['revision']}:{rec['repository_path']}"], cwd=ROOT)
        assert hashlib.sha256(committed).hexdigest() == sha(path)
    for path, digest in manifest['files'].items(): assert sha(Path(path)) == digest
    for path, digest in launch['auditor_dependencies'].items(): assert sha(ROOT / path) == digest
    identity = read(OUT / 'identity.json')
    assert result['identity'] == identity
    assert identity['config_sha256'] == sha(RUN / 'source/config.json')
    assert identity['manifest_sha256'] == sha(RUN / 'input-manifest.json') == launch['input_manifest_sha256']
    assert identity['source_hashes'] == {p.name: sha(p) for p in (RUN / 'source').glob('*.py')}
    assert result['complete'] and result['endpoint_update'] == cfg['updates'] == 2000 and not result['test_data_loaded']
    assert cfg['parameters'] == 11841 and cfg['physical_scale_m'] == .01
    expected = {f'{rep}-{seed}' for rep in ['absolute', 'object_centered'] for seed in [11, 22, 33]}
    seal = read(OUT / 'training_complete.json')
    assert set(result['members']) == set(seal['receipt_hashes']) == expected
    assert seal['completed_fits'] == 6 and seal['updates_each'] == 2000
    with np.load(manifest['data']) as f:
        assert not any('test' in k for k in f.files)
        assert f['train_seeds'].tolist() == list(range(28000, 28128))
        assert f['selection_seeds'].tolist() == list(range(28200, 28232))
        data = {k: f[k].copy() for k in ['train_x', 'selection_x', 'train_y', 'selection_y']}
    pos, errors = {}, {}
    for role in ['train', 'selection']:
        x = data[role + '_x']
        assert x.shape == (128 if role == 'train' else 32, 5, 6, 127)
        for candidate in range(1, 5):
            np.testing.assert_array_equal(x[:, candidate, :-1], x[:, 0, :-1])
            np.testing.assert_array_equal(x[:, candidate, -1, :46], x[:, 0, -1, :46])
        pos[role] = {'object': x[:, 0, -1, 23:26].astype(float), 'eef': x[:, 0, -1, 37:40].astype(float),
                     'xyz': np.stack([x[:, :, -1, 46+10*j+k] for j in range(8) for k in range(3)], -1).astype(float)}
        # Manual quaternion-to-matrix formula, independent of SciPy's transform.
        observations = np.concatenate([x[:, 0, -1, :23], x[:, 0, -1, 23:46]], 0).astype(float)
        maximum = 0.
        for obs in observations:
            qx, qy, qz, qw = obs[17:21] / np.linalg.norm(obs[17:21])
            matrix = np.array([[1-2*(qy*qy+qz*qz), 2*(qx*qy-qw*qz), 2*(qx*qz+qw*qy)],
                               [2*(qx*qy+qw*qz), 1-2*(qx*qx+qz*qz), 2*(qy*qz-qw*qx)],
                               [2*(qx*qz-qw*qy), 2*(qy*qz+qw*qx), 1-2*(qx*qx+qy*qy)]])
            maximum = max(maximum, float(np.max(np.abs(matrix.T @ (obs[:3]-obs[14:17])-obs[7:10]))))
        assert maximum < 2e-6
        assert abs(maximum - result['observed_geometry_errors'][role]) < 1e-12
        errors[role] = maximum
    means = {'object': pos['train']['object'].mean(0), 'eef': pos['train']['eef'].mean(0),
             'nominal': pos['train']['xyz'][:, 0].mean(0)}
    with np.load(OUT / 'position_means.npz') as f:
        for k, v in means.items(): np.testing.assert_array_equal(f[k], v)
    audit = {'passed': True, 'source_revision': launch['revision'], 'test_data_loaded': False,
             'source_counts': {'train': 128, 'selection': 32}, 'observation_geometry_errors': errors,
             'initialization': {}, 'members': {}, 'ensembles': {}}
    predictions = {rep: {role: {step: [] for step in cfg['record_updates']} for role in ['train', 'selection']}
                   for rep in ['absolute', 'object_centered']}
    for seed in [11, 22, 33]:
        parent = torch.load(Path(manifest['data']).parent / f'parent-{seed}.pt', weights_only=False, map_location='cpu')
        encoder = Detector(parent['method'], parent['hidden'], *parent['norm'])
        encoder.load_state_dict(parent['state']); encoder.eval()
        context = {}
        for role in ['train', 'selection']:
            x = torch.from_numpy(data[role + '_x'][:, 0])
            with torch.inference_mode():
                enc = encoder.encoder((x-encoder.mean)/encoder.scale)
                hist, _ = encoder.recurrent(torch.cat([enc, encoder.future(enc)], -1))
                context[role] = hist[:, -1].numpy()
        mean = context['train'].mean(0, dtype=np.float64)
        std = np.maximum(context['train'].std(0, dtype=np.float64), .01)
        features = {}
        for role in ['train', 'selection']:
            ctx = ((context[role]-mean)/std).astype(np.float32)
            with np.load(Path(manifest['previous_fit']) / f'features-{seed}.npz') as old:
                np.testing.assert_array_equal(ctx, old[f'{role}_relative'][:, 0, :64])
            p = pos[role]
            obj = (p['object']-means['object'])/.01
            absolute = np.concatenate([ctx, obj, (p['eef']-means['eef'])/.01, (p['xyz'][:, 0]-means['nominal'])/.01], -1)
            relative_eef = ((p['eef']-p['object'])-(means['eef']-means['object']))/.01
            relative_plan = ((p['xyz'][:, 0]-np.tile(p['object'], (1, 8)))-(means['nominal']-np.tile(means['object'], 8)))/.01
            centered = np.concatenate([ctx, obj, relative_eef, relative_plan], -1)
            residual = (p['xyz']-p['xyz'][:, :1])/.01
            features[role] = {rep: np.concatenate([np.repeat(common[:, None], 5, 1), residual], -1).astype(np.float32)
                              for rep, common in [('absolute', absolute), ('object_centered', centered)]}
        with np.load(OUT / f'features-{seed}.npz') as cache:
            for role in features:
                for rep, value in features[role].items():
                    np.testing.assert_allclose(value, cache[f'{role}_{rep}'], atol=2e-6, rtol=1e-6)
        initial = {rep: torch.load(OUT / f'initial-{rep}-{seed}.pt', weights_only=False, map_location='cpu') for rep in predictions}
        torch.manual_seed(seed + cfg['head_seed_offset'])
        reference = nn.Sequential(nn.Linear(118, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))
        for name, value in reference.state_dict().items(): assert torch.equal(initial['absolute']['net.'+name], value)
        a, g = initial['absolute']['net.0.weight'], initial['object_centered']['net.0.weight']
        assert torch.equal(g[:, 64:67], a[:, 64:67]+a[:, 67:70]+a[:, 70:94].reshape(64, 8, 3).sum(1))
        assert torch.equal(g[:, :64], a[:, :64]) and torch.equal(g[:, 67:], a[:, 67:])
        for name in initial['absolute']:
            if name != 'net.0.weight': assert torch.equal(initial['absolute'][name], initial['object_centered'][name])
        init_error = max(float(np.max(np.abs(forward(initial['absolute'], features[role]['absolute'])
                                           - forward(initial['object_centered'], features[role]['object_centered'])))) for role in features)
        assert init_error < 2e-5
        audit['initialization'][str(seed)] = {'parameters_each': 11841, 'max_function_error': init_error}
        for rep in predictions:
            key = f'{rep}-{seed}'; receipt = read(OUT / key / 'receipt.json')
            assert sha(OUT / key / 'receipt.json') == seal['receipt_hashes'][key]
            assert receipt['identity'] == identity and receipt['updates'] == 2000
            assert receipt['initial_state_sha256'] == state_hash(initial[rep])
            assert [int(s) for s in receipt['snapshots']] == cfg['record_updates']
            assert [h['update'] for h in receipt['history']] == cfg['record_updates']
            assert all(set(h) == {'update', 'train'} for h in receipt['history'])
            audit['members'][key] = {'updates': 2000, 'history': []}
            for i, step in enumerate(cfg['record_updates']):
                file = OUT / key / f'update-{step}.pt'
                assert sha(file) == receipt['snapshots'][str(step)]
                state = torch.load(file, weights_only=False, map_location='cpu')
                assert sum(v.numel() for v in state.values()) == 11841
                if step == 0: assert state_hash(state) == state_hash(initial[rep])
                row = {'update': step}
                for role in features:
                    logits = forward(state, features[role][rep]); predictions[rep][role][step].append(logits)
                    row[role] = metrics(logits, data[role + '_y'])
                    compare(row[role], result['members'][key]['history'][i][role])
                compare(row['train'], receipt['history'][i]['train'])
                audit['members'][key]['history'].append(row)
    for rep in predictions:
        history = []
        for i, step in enumerate(cfg['record_updates']):
            row = {'update': step}
            for role in predictions[rep]:
                logits = np.stack(predictions[rep][role][step])
                np.testing.assert_allclose(logits, np.load(OUT / f'predictions-{rep}-{role}-{step}.npy'), atol=2e-5, rtol=2e-6)
                row[role] = metrics(logits.mean(0), data[role + '_y'])
                compare(row[role], result['ensembles'][rep]['history'][i][role])
            history.append(row)
        audit['ensembles'][rep] = {'history': history}
    delta = (audit['ensembles']['object_centered']['history'][-1]['selection']['difference_mse']
             - audit['ensembles']['absolute']['history'][-1]['selection']['difference_mse'])
    assert abs(delta-result['primary_development_difference']) < 2e-6
    audit['primary_development_difference'] = delta
    audit['verified_snapshots'] = 54
    (REPORT / 'independent-verification.json').write_text(json.dumps(audit, indent=2, allow_nan=False)+'\n')
    print(json.dumps({'passed': True, 'fits': 6, 'snapshots': 54, 'primary_development_difference': delta}))


if __name__ == '__main__': main()
