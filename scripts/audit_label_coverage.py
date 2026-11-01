"""Independent 70-direction enumeration and explicit coverage recomputation."""
import hashlib
import itertools
import json
import subprocess
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

from audit_action_representation import forward

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'runs/label-coverage-2026-10-31'
REPORT = ROOT / 'reports/label-coverage-2026-10-31'


def read(p): return json.loads(p.read_text())
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()


def close(a, b):
    np.testing.assert_allclose(a, b, atol=2e-12, rtol=1e-11, equal_nan=True)


def main():
    torch.set_num_threads(1)
    cfg = read(RUN / 'source/config.json')
    launch = read(REPORT / 'launch.json')
    manifest = read(RUN / 'input-manifest.json')
    out = RUN / 'analysis'
    result = read(out / 'results.json')
    for name, rec in launch['sources'].items():
        path = RUN / 'source' / name
        assert sha(path) == rec['sha256']
        committed = subprocess.check_output(['git', 'show', f"{launch['revision']}:{rec['repository_path']}"], cwd=ROOT)
        assert hashlib.sha256(committed).hexdigest() == sha(path)
    for name, digest in launch['auditor_dependencies'].items():
        assert sha(ROOT / name) == digest
    for name, digest in manifest['files'].items():
        assert sha(Path(name)) == digest
    assert result['identity']['source_sha256'] == sha(RUN / 'source/label_coverage_diagnostic.py')
    assert result['identity']['config_sha256'] == sha(RUN / 'source/config.json')
    assert result['identity']['manifest_sha256'] == sha(RUN / 'input-manifest.json') == launch['input_manifest_sha256']
    assert result['complete'] and not result['test_data_loaded'] and not result['trained_models']
    with np.load(manifest['data']) as raw:
        assert not any('test' in k for k in raw.files)
        data = {k: raw[k].copy() for k in ['train_y', 'selection_y', 'train_x', 'selection_x', 'train_seeds', 'selection_seeds']}
    receipt = read(out / 'collection-verification.json')
    assert receipt['verified_banks'] == 160 and receipt['verified_branch_results'] == 6400
    assert len(receipt['receipts']) == 160
    for p, h in receipt['receipts'].items():
        assert sha(Path(p)) == h == manifest['files'][p]
    verification = {'passed': True, 'source_revision': launch['revision'], 'test_data_loaded': False,
                    'trained_models': False, 'source_counts': {'train': 128, 'selection': 32},
                    'reliability': {}, 'coverage': {}, 'frozen_predictions': {}}
    effects, variances = {}, {}
    for ri, role in enumerate(['train', 'selection']):
        assert data[role + '_seeds'].tolist() == list(range(*cfg['sources'][role]))
        y = data[role + '_y'].astype(float)
        gain, same, agreement, concordance, both_counts, signs_agree = [], [], [], [], 0, 0
        n = len(y)
        target_pairs, prediction_ties, excluded = 0, 0, 0
        for selected in itertools.combinations(range(8), 4):
            held = [k for k in range(8) if k not in selected]
            a = np.stack([y[:, :, k] for k in selected]).sum(0) / 4
            b = np.stack([y[:, :, k] for k in held]).sum(0) / 4
            choice = a.argmax(1)
            gain.append([b[i, choice[i]] - b[i, 0] for i in range(n)])
            same.append([a[i, choice[i]] - a[i, 0] for i in range(n)])
            agreement.append(choice == b.argmax(1))
            row = []
            for i in range(n):
                terms = []
                for p, q in itertools.combinations(range(5), 2):
                    ps, ts = np.sign(a[i, p] - a[i, q]), np.sign(b[i, p] - b[i, q])
                    if ps and ts:
                        both_counts += 1
                        signs_agree += int(ps == ts)
                    if ts:
                        terms.append(.5 if not ps else float(ps == ts))
                        target_pairs += 1
                        prediction_ties += int(not ps)
                row.append(np.mean(terms) if terms else np.nan)
                excluded += int(not terms)
            concordance.append(row)
        source_gain = np.mean(gain, axis=0)
        c = np.asarray(concordance)
        source_c = np.array([np.mean(c[np.isfinite(c[:, i]), i]) if np.isfinite(c[:, i]).any() else np.nan for i in range(n)])
        with np.load(out / f'reliability-{role}.npz') as saved:
            close(saved['opposite_half_gain'], source_gain)
            close(saved['same_half_gain'], np.mean(same, axis=0))
            close(saved['source_concordance'], source_c)
            close(saved['exact_choice_agreement'], np.mean(agreement, axis=0))
        r = result['reliability'][role]
        close(r['opposite_half_gain'], source_gain.mean())
        draws = np.random.default_rng(cfg['bootstrap_seed'] + ri).integers(0, n, (cfg['bootstrap_repetitions'], n))
        means = np.array([np.bincount(ids, minlength=n) @ source_gain / n for ids in draws])
        interval = np.quantile(means, [.025, .975])
        close(interval, r['opposite_half_gain_interval'])
        close(r['same_half_apparent_gain'], np.mean(same))
        close(r['exact_choice_agreement'], np.mean(agreement))
        close(r['opposite_half_concordance']['mean'], np.nanmean(source_c))
        assert r['pair_counts']['both_nonzero'] * 2 == both_counts
        assert r['pair_counts']['strict_agreements'] * 2 == signs_agree
        assert r['pair_counts']['directed_target_unequal_pairs'] == target_pairs
        assert r['pair_counts']['directed_prediction_ties'] == prediction_ties
        assert r['pair_counts']['excluded_source_directions'] == excluded
        d = y[:, 1:] - y[:, :1]
        variance = sum((d[..., i] - d[..., j]) ** 2 for i, j in itertools.combinations(range(8), 2)) / (8 * 7 * 8)
        effects[role], variances[role] = d.mean(-1), variance
        with np.load(out / f'reliability-{role}.npz') as saved:
            close(saved['effect_variance'], variance)
            close(saved['partition_variance'], variance)
            close(saved['effect'], effects[role])
        close(r['estimated_mean_variance'], variance.mean())
        close(r['observed_effect_second_moment'], (effects[role] ** 2).mean())
        verification['reliability'][role] = {'opposite_half_gain': float(source_gain.mean()),
            'interval': interval.tolist(), 'enumerated_directions': 70, 'source_gains_verified': n,
            'estimated_mean_variance': float(variance.mean()), 'concordance': float(np.nanmean(source_c))}
    raw_views = {}
    for role in ['train', 'selection']:
        x = data[role + '_x']
        xyz = np.stack([x[:, 0, -1, 46 + 10*j + k] for j in range(8) for k in range(3)], -1).astype(float)
        raw_views[role] = {'nominal_xyz': xyz,
            'raw_current_plus_nominal': np.hstack([x[:, 0, -1, :46], xyz]),
            'raw_history_plus_nominal': np.hstack([x[:, 0, :, :46].reshape(len(x), -1), xyz])}
    model_errors = {}
    for rep in ['absolute', 'relative']:
        member = []
        for seed in [11, 22, 33]:
            fixed = Path(manifest['fixed_fit']) / f'{rep}-{seed}'
            saved = read(fixed / 'receipt.json')
            assert sha(fixed / 'update-2000.pt') == saved['snapshots']['2000']
            state = torch.load(fixed / 'update-2000.pt', weights_only=False, map_location='cpu')
            with np.load(Path(manifest['previous_fit']) / f'features-{seed}.npz') as f:
                member.append(forward(state, f[f'selection_{rep}']))
        p = np.load(Path(manifest['fixed_fit']) / f'predictions-{rep}-selection-2000.npy')
        np.testing.assert_allclose(member, p, atol=2e-5, rtol=2e-6)
        # Match the archived float32 member outputs, but independent probability arithmetic.
        probabilities = 1 / (1 + np.exp(-p.astype(float).mean(0)))
        model_errors[rep] = ((probabilities[:, 1:] - probabilities[:, :1] - effects['selection']) ** 2).mean(1)
        close(model_errors[rep], result['model_errors'][rep])
        verification['frozen_predictions'][rep] = {'members_verified': 3, 'development_mse': float(model_errors[rep].mean())}
    for name in cfg['views']:
        if name in raw_views['train']:
            tr, dv = raw_views['train'][name], raw_views['selection'][name]
            mean = tr.mean(0); std = tr.std(0); active = std >= cfg['training_constant_threshold']
            tr, dv = (tr[:, active] - mean[active]) / std[active], (dv[:, active] - mean[active]) / std[active]
        else:
            prefix, seed = name.split('_'); dim = 64 if prefix == 'context' else 88
            with np.load(Path(manifest['previous_fit']) / f'features-{seed}.npz') as f:
                tr, dv = f['train_relative'][:, 0, :dim].astype(float), f['selection_relative'][:, 0, :dim].astype(float)
        tt = np.stack([np.sqrt(((tr - row) ** 2).mean(1)) for row in tr]); np.fill_diagonal(tt, np.inf)
        dt = np.stack([np.sqrt(((tr - row) ** 2).mean(1)) for row in dv])
        with np.load(out / f'coverage-{name}.npz') as saved:
            close(tr, saved['train_vectors']); close(dv, saved['selection_vectors'])
            close(tt, saved['train_distances']); close(dt, saved['selection_distances'])
            record = result['coverage'][name]
            verification['coverage'][name] = {'complete': True}
            for k in cfg['neighbors']:
                ref = np.sort(tt, axis=1)[:, :k].mean(1)
                cutoff = np.quantile(ref, .95)
                distances = np.sort(dt, axis=1)[:, :k].mean(1)
                assert int((distances > cutoff).sum()) == record['distances'][str(k)]['development_above_training_p95']
                close(cutoff, record['distances'][str(k)]['training_loo_p95'])
                for role, matrix in [('train', tt), ('selection', dt)]:
                    ids = np.argsort(matrix, axis=1, kind='stable')[:, :k]
                    pred = np.stack([np.mean([effects['train'][j] for j in row], axis=0) for row in ids])
                    error = ((pred - effects[role]) ** 2).mean(1)
                    noise = (variances[role] + np.stack([sum(variances['train'][j] for j in row) / k**2 for row in ids])).mean(1)
                    close(error, saved[f'{role}_knn{k}_error'])
                    close(error - noise, saved[f'{role}_knn{k}_noise_corrected_error'])
                    close(error.mean(), record['transfer'][str(k)][role]['mse'])
            for rep, err in model_errors.items():
                close(spearmanr(dt.min(1), err).statistic, record['error_distance_spearman'][rep])
    (REPORT / 'independent-verification.json').write_text(json.dumps(verification, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'passed': True, 'sources': 160, 'views': 9, 'directed_partitions_per_source': 70}))


if __name__ == '__main__':
    main()
