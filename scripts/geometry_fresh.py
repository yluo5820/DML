"""Frozen geometry models: portable inference and a common development-only rule."""
import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from action_representation_study import sha, write
from geometry_aware_pilot import GeometryHead, build_features, extract
from loss_strength_probe import Detector

ARMS = ('absolute', 'object_centered')
STEPS = (0, 1, 10, 50, 100, 250, 500, 1000, 2000)
SEEDS = (11, 22, 33)


def select_update(history):
    assert sorted(h['update'] for h in history) == list(STEPS)
    assert all(np.isfinite(h['selection']['difference_mse']) for h in history)
    return min(history, key=lambda h: (h['selection']['difference_mse'], h['update']))['update']


def predict_member(saved, raw):
    """A batch of causal five-action banks; no outcome input is accepted."""
    assert saved['schema'] == 'dml-portable-geometry-v1'
    fields = extract(raw)
    parent = saved['parent']
    model = Detector(parent['hidden'], parent['norm'])
    model.load_state_dict(parent['state']); model.eval()
    nominal = torch.from_numpy(raw[:, 0])
    with torch.inference_mode():
        h = model.encoder((nominal - model.mean) / model.scale)
        h, _ = model.recurrent(torch.cat([h, model.future(h)], -1))
        context = h[:, -1].numpy()
    norms = saved['context_normalization']
    context = ((context-norms['mean'])/norms['scale']).astype(np.float32)
    features = build_features(context.astype(float), fields, saved['position_means'], .01)[saved['representation']]
    head = GeometryHead(); head.load_state_dict(saved['head']); head.eval()
    with torch.inference_mode():
        return head(torch.from_numpy(features)).numpy()


def scores(paths, x):
    result = {}
    assert set(paths) == set(ARMS) and x.shape == (5, 6, 127)
    for arm in ARMS:
        members = []
        assert len(paths[arm]) == 3
        for seed, path in zip(SEEDS, paths[arm]):
            saved = torch.load(path, map_location='cpu', weights_only=False)
            assert saved['representation'] == arm and saved['seed'] == seed
            members.append(predict_member(saved, x[None])[0])
        values = np.stack(members)
        assert values.shape == (3, 5) and np.isfinite(values).all()
        result[arm] = {'member_success_logits': values.tolist(),
                       'member_choices': values.argmax(1).tolist(), 'choice': int(values.mean(0).argmax())}
    return result


def verify_bundle(bundle, expected_manifest=None):
    manifest_path = bundle / 'manifest.json'
    if expected_manifest: assert sha(manifest_path) == expected_manifest
    manifest = json.loads(manifest_path.read_text())
    assert manifest['test_seen'] is False
    for name, digest in manifest['files'].items(): assert sha(bundle/name) == digest, name
    selected = json.loads((bundle/'selection.json').read_text())
    assert set(selected['updates']) == set(ARMS)
    for arm in ARMS: assert select_update(selected['development_curves'][arm]) == selected['updates'][arm]
    return manifest, selected


def check_portable(bundle):
    """Run on each platform before collecting any fresh source."""
    torch.set_num_threads(1)
    manifest, selected = verify_bundle(bundle)
    errors = {}
    with np.load(bundle/'development-gold.npz') as f:
        assert f['seeds'].tolist() == list(range(28200, 28232))
        raw = f['x']
        for arm in ARMS:
            pred = []
            for i, seed in enumerate(SEEDS):
                saved = torch.load(bundle/f'{arm}-{seed}.pt', map_location='cpu', weights_only=False)
                got = predict_member(saved, raw)
                np.testing.assert_allclose(got, f[arm][i], atol=2e-5, rtol=2e-5)
                # Online single-source batching must not change the selected action.
                single = np.stack([predict_member(saved, x[None])[0] for x in raw])
                np.testing.assert_allclose(single, got, atol=2e-5, rtol=2e-5)
                errors[f'{arm}-{seed}'] = float(np.max(np.abs(got-f[arm][i])))
                pred.append(single)
            assert np.array_equal(np.asarray(pred).mean(0).argmax(1), f[arm].mean(0).argmax(1))
    return {'passed': True, 'manifest_sha256': sha(bundle/'manifest.json'),
            'maximum_errors': errors, 'selected_updates': selected['updates'], 'test_seen': False}


def prepare(bundle):
    torch.set_num_threads(1)
    root = Path(__file__).resolve().parents[1]
    fit = root/'runs/geometry-aware-2026-11-01/fit'
    report = root/'reports/geometry-aware-2026-11-01'
    audit = json.loads((report/'independent-verification.json').read_text())
    assert audit['passed'] and audit['verified_snapshots'] == 54 and not audit['test_data_loaded']
    result = json.loads((fit/'results.json').read_text())
    evidence = {str(p): sha(p) for p in [report/'independent-verification.json', fit/'results.json', fit/'training_complete.json']}
    # Reverify immutable original inputs and snapshots before exporting.
    original = json.loads((fit.parent/'input-manifest.json').read_text())
    for path, digest in original['files'].items(): assert sha(path) == digest, path
    seal = json.loads((fit/'training_complete.json').read_text())
    bundle.mkdir(parents=True, exist_ok=False)
    with np.load(fit/'position_means.npz') as f: means = {k:f[k].copy() for k in f.files}
    selected = {'rule': 'Minimum ensemble development action-difference MSE over all nine saved updates; exact ties earlier; retain all three members',
                'test_seen': False, 'created_unix': time.time(), 'updates': {}, 'development_curves': {},
                'provenance': 'Rule formulated after inspecting development curves, before collecting the new test cohort.'}
    gold = {}
    source_data = root/'runs/loss-strength-2026-10-30-inputs/development.npz'
    with np.load(source_data) as f:
        assert not any('test' in k for k in f.files)
        assert f['selection_seeds'].tolist() == list(range(28200, 28232))
        gold.update(x=f['selection_x'].copy(), seeds=f['selection_seeds'].copy())
        selected['constant_rates'] = f['selection_y'].mean(axis=(0, 2)).tolist()
        selected['constant_choice'] = int(np.argmax(selected['constant_rates']))
    for arm in ARMS:
        history = result['ensembles'][arm]['history']
        step = select_update(history); selected['updates'][arm] = step
        selected['development_curves'][arm] = history
        pred_path = fit/f'predictions-{arm}-selection-{step}.npy'
        gold[arm] = np.load(pred_path); evidence[str(pred_path)] = sha(pred_path)
        for seed in SEEDS:
            key = f'{arm}-{seed}'; receipt_path = fit/key/'receipt.json'
            assert sha(receipt_path) == seal['receipt_hashes'][key]
            receipt = json.loads(receipt_path.read_text()); source = fit/key/f'update-{step}.pt'
            assert sha(source) == receipt['snapshots'][str(step)]
            evidence[str(source)] = sha(source); evidence[str(receipt_path)] = sha(receipt_path)
            parent_path = source_data.parent/f'parent-{seed}.pt'
            parent = torch.load(parent_path, map_location='cpu', weights_only=False)
            shutil.copy2(parent_path, bundle/f'parent-{seed}.pt')
            with np.load(root/f'runs/action-representation-2026-10-30/fit/features-{seed}.npz') as f:
                norms = {'mean':f['context_mean'].copy(), 'scale':f['context_scale'].copy()}
            torch.save({'schema':'dml-portable-geometry-v1','representation':arm,'seed':seed,'update':step,
                        'parent':parent, 'context_normalization':norms, 'position_means':means,
                        'head':torch.load(source, map_location='cpu', weights_only=False)}, bundle/f'{key}.pt')
    np.savez_compressed(bundle/'development-gold.npz', **gold)
    write(bundle/'selection.json', selected)
    write(bundle/'source-evidence.json', {'files':evidence,'original_geometry_revision':audit['source_revision'],
          'original_manifest_sha256':sha(fit.parent/'input-manifest.json'), 'test_seen':False})
    write(bundle/'manifest.json', {'test_seen':False, 'created_unix':time.time(),
          'files':{p.name:sha(p) for p in bundle.iterdir() if p.is_file()}})
    check = check_portable(bundle)
    print(json.dumps(check), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--check', action='store_true'); args = parser.parse_args()
    if args.check: print(json.dumps(check_portable(args.bundle)))
    else: prepare(args.bundle)
