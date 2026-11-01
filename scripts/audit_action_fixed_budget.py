"""Independently reconstruct inputs and all fixed-budget checkpoint metrics."""
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import torch

from audit_action_representation import forward, metrics, compare, state_hash
from presentation_detector import Detector

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'runs/action-fixed-budget-2026-10-31'
OUT = RUN / 'fit'
REPORT = ROOT / 'reports/action-fixed-budget-2026-10-31'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    torch.set_num_threads(1)
    launch = read(REPORT / 'launch.json')
    cfg = read(RUN / 'source/config.json')
    manifest = read(RUN / 'input-manifest.json')
    result = read(OUT / 'results.json')
    for name, record in launch['sources'].items():
        archive = RUN / 'source' / name
        assert sha(archive) == record['sha256']
        committed = subprocess.check_output(['git', 'show', f"{launch['revision']}:{record['repository_path']}"], cwd=ROOT)
        assert hashlib.sha256(committed).hexdigest() == sha(archive)
    for name, digest in launch['auditor_dependencies'].items():
        assert sha(ROOT / name) == digest
    for name, digest in manifest['files'].items():
        assert sha(Path(name)) == digest
    assert sha(RUN / 'input-manifest.json') == launch['input_manifest_sha256']
    identity = read(OUT / 'identity.json')
    assert identity == result['identity']
    assert identity['manifest_sha256'] == sha(RUN / 'input-manifest.json')
    assert identity['config_sha256'] == sha(RUN / 'source/config.json')
    assert identity['source_hashes'] == {p.name: sha(p) for p in (RUN / 'source').glob('*.py')}
    seal = read(OUT / 'training_complete.json')
    assert seal['completed_fits'] == 6 and seal['updates_each'] == 2000
    expected_keys = {f'{rep}-{seed}' for rep in ['absolute', 'relative'] for seed in [11, 22, 33]}
    assert result['complete'] and result['endpoint_update'] == 2000 and not result['test_data_loaded']
    assert set(result['members']) == set(seal['receipt_hashes']) == expected_keys
    with np.load(manifest['data'], allow_pickle=False) as arrays:
        assert not any('test' in k for k in arrays.files)
        assert arrays['train_seeds'].tolist() == list(range(28000, 28128))
        assert arrays['selection_seeds'].tolist() == list(range(28200, 28232))
        data = {name: arrays[name].copy() for name in ['train_x', 'train_y', 'selection_x', 'selection_y']}
    previous = Path(manifest['previous_fit'])
    arrays = {rep: {role: {s: [] for s in cfg['record_updates']} for role in ['train', 'selection']}
              for rep in ['absolute', 'relative']}
    verification = {'passed': True, 'test_data_loaded': False, 'source_counts': {'train': 128, 'selection': 32},
                    'source_revision': launch['revision'], 'initialization': {}, 'members': {}, 'ensembles': {}}
    for seed in [11, 22, 33]:
        parent_path = Path(manifest['data']).parent / f'parent-{seed}.pt'
        parent = torch.load(parent_path, map_location='cpu', weights_only=False)
        model = Detector(parent['method'], parent['hidden'], *parent['norm'])
        model.load_state_dict(parent['state']); model.eval()
        context, xyz = {}, {}
        for role in ['train', 'selection']:
            raw = data[role + '_x']
            assert raw.shape == (128 if role == 'train' else 32, 5, 6, 127)
            for action in range(1, 5):
                np.testing.assert_array_equal(raw[:, action, :-1], raw[:, 0, :-1])
                np.testing.assert_array_equal(raw[:, action, -1, :46], raw[:, 0, -1, :46])
                np.testing.assert_array_equal(raw[:, action, -1, 126:], raw[:, 0, -1, 126:])
            x = torch.from_numpy(raw[:, 0])
            with torch.inference_mode():
                enc = model.encoder((x - model.mean) / model.scale)
                hist, _ = model.recurrent(torch.cat([enc, model.future(enc)], dim=-1))
                context[role] = hist[:, -1].numpy()
            xyz[role] = np.stack([raw[:, :, -1, 46 + 10*j + k] for j in range(8) for k in range(3)], -1).astype(np.float64)
        cm = context['train'].mean(0, dtype=np.float64)
        cs = np.maximum(context['train'].std(0, dtype=np.float64), .01)
        mu = xyz['train'][:, 0].mean(0)
        features = {}
        for role in ['train', 'selection']:
            shared = np.repeat(np.concatenate([((context[role] - cm) / cs).astype(np.float32),
                               ((xyz[role][:, 0] - mu) / .01).astype(np.float32)], -1)[:, None], 5, axis=1)
            features[role] = {
                'absolute': np.concatenate([shared, ((xyz[role] - mu) / .01).astype(np.float32)], -1),
                'relative': np.concatenate([shared, ((xyz[role] - xyz[role][:, :1]) / .01).astype(np.float32)], -1)}
        with np.load(previous / f'features-{seed}.npz') as cached:
            for key, val in [('context_mean', cm), ('context_scale', cs), ('nominal_mean', mu)]:
                np.testing.assert_array_equal(cached[key], val)
            for role in features:
                for rep in features[role]:
                    np.testing.assert_array_equal(cached[f'{role}_{rep}'], features[role][rep])
        initial = {rep: torch.load(previous / f'initial-{rep}-{seed}.pt', map_location='cpu', weights_only=False)
                   for rep in ['absolute', 'relative']}
        a, r = initial['absolute']['net.0.weight'], initial['relative']['net.0.weight']
        assert torch.equal(r[:, 64:88], a[:, 64:88] + a[:, 88:])
        assert torch.equal(r[:, :64], a[:, :64]) and torch.equal(r[:, 88:], a[:, 88:])
        for name in initial['absolute']:
            if name != 'net.0.weight':
                assert torch.equal(initial['absolute'][name], initial['relative'][name])
        error = max(float(np.max(np.abs(forward(initial['absolute'], features[role]['absolute'])
                                      - forward(initial['relative'], features[role]['relative'])))) for role in features)
        assert error < 2e-5
        verification['initialization'][str(seed)] = {'max_initial_function_difference': error, 'parameters': 11457}
        for rep in ['absolute', 'relative']:
            key = f'{rep}-{seed}'
            receipt = read(OUT / key / 'receipt.json')
            assert sha(OUT / key / 'receipt.json') == seal['receipt_hashes'][key]
            assert receipt['identity'] == identity and receipt['updates'] == cfg['updates'] == 2000
            assert receipt['initial_state_sha256'] == state_hash(initial[rep])
            assert [h['update'] for h in receipt['history']] == cfg['record_updates']
            assert [int(s) for s in receipt['snapshots']] == cfg['record_updates']
            assert all(set(row) == {'update', 'train'} for row in receipt['history'])
            verification['members'][key] = {'updates': 2000, 'history': []}
            for i, step in enumerate(cfg['record_updates']):
                path = OUT / key / f'update-{step}.pt'
                assert sha(path) == receipt['snapshots'][str(step)]
                state = torch.load(path, map_location='cpu', weights_only=False)
                assert sum(t.numel() for t in state.values()) == 11457
                if step == 0:
                    assert state_hash(state) == state_hash(initial[rep])
                assert result['members'][key]['history'][i]['update'] == step
                row = {'update': step}
                for role in features:
                    logits = forward(state, features[role][rep])
                    arrays[rep][role][step].append(logits)
                    row[role] = metrics(logits, data[role + '_y'])
                    compare(row[role], result['members'][key]['history'][i][role])
                compare(row['train'], receipt['history'][i]['train'])
                verification['members'][key]['history'].append(row)
    for rep in arrays:
        history = []
        for i, step in enumerate(cfg['record_updates']):
            row = {'update': step}
            for role in arrays[rep]:
                raw = np.stack(arrays[rep][role][step])
                saved = np.load(OUT / f'predictions-{rep}-{role}-{step}.npy')
                np.testing.assert_allclose(raw, saved, atol=2e-5, rtol=2e-6)
                row[role] = metrics(raw.mean(0), data[role + '_y'])
                compare(row[role], result['ensembles'][rep]['history'][i][role])
            history.append(row)
        verification['ensembles'][rep] = {'history': history}
    delta = (verification['ensembles']['relative']['history'][-1]['train']['difference_mse']
             - verification['ensembles']['absolute']['history'][-1]['train']['difference_mse'])
    assert abs(delta - result['primary_training_difference']) < 2e-6
    verification['primary_training_difference'] = delta
    verification['snapshots_verified'] = 54
    verification['auditor_dependencies'] = launch['auditor_dependencies']
    (REPORT / 'independent-verification.json').write_text(json.dumps(verification, indent=2) + '\n')
    print(json.dumps({'passed': True, 'fits_verified': 6, 'snapshots_verified': 54,
                      'primary_training_difference': delta}))


if __name__ == '__main__':
    main()
