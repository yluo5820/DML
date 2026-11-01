"""Existing-data reliability and coverage diagnostics; no training or test reads."""
import argparse
import hashlib
import itertools
import json
import time
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import rankdata


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def correlation(x, y, ranks=False):
    x, y = np.asarray(x).ravel(), np.asarray(y).ravel()
    if ranks:
        x, y = rankdata(x), rankdata(y)
    x, y = x - x.mean(), y - y.mean()
    den = np.linalg.norm(x) * np.linalg.norm(y)
    return float(x @ y / den) if den > 0 else None


def summary(values):
    x = np.asarray([v for v in values if v is not None], float)
    x = x[np.isfinite(x)]
    return {'n': len(x), 'mean': float(x.mean()) if len(x) else None,
            'median': float(np.median(x)) if len(x) else None,
            'p90': float(np.quantile(x, .9)) if len(x) else None,
            'min': float(x.min()) if len(x) else None, 'max': float(x.max()) if len(x) else None}


def bootstrap(values, seed, repetitions):
    x = np.asarray(values, float)
    assert x.ndim == 1 and np.isfinite(x).all()
    draws = np.random.default_rng(seed).integers(0, len(x), size=(repetitions, len(x)))
    return [float(v) for v in np.quantile(x[draws].mean(1), [.025, .975])]


def partitions():
    return [(np.array((0,) + c), np.array([j for j in range(8) if j not in (0,) + c]))
            for c in itertools.combinations(range(1, 8), 3)]


def reliability(y, seed, repetitions):
    y = y.astype(np.float64)
    assert y.shape[1:] == (5, 8) and np.isin(y, [0, 1]).all()
    n = len(y)
    effect_draws = y[:, 1:] - y[:, :1]
    effect = effect_draws.mean(-1)
    variance = effect_draws.var(-1, ddof=1) / 8
    gain, apparent, exact, concordance, delta_gap = [], [], [], [], []
    raw_corr, centered_corr = [], []
    counts = dict(both_nonzero=0, strict_agreements=0, either_tied=0, repeated_pair_partitions=0,
                  directed_target_unequal_pairs=0, directed_prediction_ties=0, excluded_source_directions=0)
    i, j = np.triu_indices(5, 1)
    for left, right in partitions():
        a, b = y[:, :, left].mean(-1), y[:, :, right].mean(-1)
        ca, cb = a.argmax(1), b.argmax(1)
        ix = np.arange(n)
        gain.append(((b[ix, ca] - b[:, 0]) + (a[ix, cb] - a[:, 0])) / 2)
        apparent.append(((a[ix, ca] - a[:, 0]) + (b[ix, cb] - b[:, 0])) / 2)
        exact.append((ca == cb).astype(float))
        da, db = a[:, 1:] - a[:, :1], b[:, 1:] - b[:, :1]
        delta_gap.append((da - db) ** 2)
        raw_corr.append(correlation(da, db))
        centered_corr.append(correlation(da - da.mean(0), db - db.mean(0)))
        sa, sb = np.sign(a[:, i] - a[:, j]), np.sign(b[:, i] - b[:, j])
        both = (sa != 0) & (sb != 0)
        counts['both_nonzero'] += int(both.sum())
        counts['strict_agreements'] += int(((sa == sb) & both).sum())
        counts['either_tied'] += int((~both).sum())
        counts['repeated_pair_partitions'] += both.size
        for predicted, target in [(sa, sb), (sb, sa)]:
            mask = target != 0
            score = (predicted == target).astype(float) + .5 * (predicted == 0)
            denom = mask.sum(1)
            row = np.full(n, np.nan)
            np.divide((score * mask).sum(1), denom, out=row, where=denom > 0)
            concordance.append(row)
            counts['directed_target_unequal_pairs'] += int(mask.sum())
            counts['directed_prediction_ties'] += int(((predicted == 0) & mask).sum())
            counts['excluded_source_directions'] += int((denom == 0).sum())
    g = np.stack(gain, 1).mean(1)
    app = np.stack(apparent, 1).mean(1)
    conc = np.stack(concordance, 1)
    cden = np.isfinite(conc).sum(1)
    source_conc = np.full(n, np.nan)
    np.divide(np.nansum(conc, 1), cden, out=source_conc, where=cden > 0)
    partition_variance = np.mean(delta_gap, axis=0) / 4
    np.testing.assert_allclose(partition_variance, variance, atol=1e-15, rtol=1e-14)
    observed = float(np.mean(effect ** 2))
    noise = float(variance.mean())
    result = {'sources': n, 'unordered_partitions': 35, 'directed_partitions_per_source': 70,
              'opposite_half_gain': float(g.mean()), 'opposite_half_gain_interval': bootstrap(g, seed, repetitions),
              'same_half_apparent_gain': float(app.mean()), 'optimism_gap': float((app - g).mean()),
              'sources_positive_opposite_half_gain': int((g > 0).sum()),
              'exact_choice_agreement': float(np.mean(exact)),
              'opposite_half_concordance': summary(source_conc), 'pair_counts': counts,
              'strict_agreement_both_nonzero': counts['strict_agreements'] / counts['both_nonzero'] if counts['both_nonzero'] else None,
              'either_half_tie_fraction': counts['either_tied'] / counts['repeated_pair_partitions'],
              'effect_standard_error': summary(np.sqrt(variance).ravel()),
              'zero_variance_action_labels': int((variance == 0).sum()),
              'observed_effect_second_moment': observed, 'estimated_mean_variance': noise,
              'estimated_signal_second_moment': observed - noise,
              'estimated_variance_fraction': noise / observed if observed > 0 else None,
              'raw_half_effect_correlation': summary(raw_corr),
              'action_centered_half_effect_correlation': summary(centered_corr)}
    arrays = {'opposite_half_gain': g, 'same_half_gain': app, 'source_concordance': source_conc,
              'effect': effect, 'effect_variance': variance, 'partition_variance': partition_variance,
              'exact_choice_agreement': np.stack(exact, 1).mean(1)}
    return result, arrays


def standardize(train, development, threshold):
    mean, std = train.mean(0), train.std(0)
    active = std >= threshold
    assert active.any()
    info = {'input_dimensions': train.shape[1], 'active_dimensions': int(active.sum()),
            'omitted_constant_dimensions': int((~active).sum()),
            'development_changed_omitted_coordinates': int((np.abs(development[:, ~active] - mean[~active]) > threshold).any(0).sum())}
    return (train[:, active] - mean[active]) / std[active], (development[:, active] - mean[active]) / std[active], info


def coverage(train, development, train_effect, development_effect, train_variance, development_variance, model_errors, ks=(1, 5)):
    tt = cdist(train, train) / np.sqrt(train.shape[1])
    dt = cdist(development, train) / np.sqrt(train.shape[1])
    np.fill_diagonal(tt, np.inf)
    neighbors = {role: np.argsort(dist, axis=1, kind='stable')[:, :max(ks)] for role, dist in [('train', tt), ('selection', dt)]}
    arrays = {'train_vectors': train, 'selection_vectors': development, 'train_distances': tt,
              'selection_distances': dt, 'train_neighbor_indices': neighbors['train'],
              'selection_neighbor_indices': neighbors['selection']}
    result = {'dimensions': train.shape[1], 'distances': {}, 'transfer': {}, 'error_distance_spearman': {}}
    for k in ks:
        distances = {}
        for role, dist in [('train', tt), ('selection', dt)]:
            distances[role] = np.take_along_axis(dist, neighbors[role][:, :k], axis=1).mean(1)
            arrays[f'{role}_distance_k{k}'] = distances[role]
        cutoff = float(np.quantile(distances['train'], .95))
        result['distances'][str(k)] = {'train': summary(distances['train']), 'selection': summary(distances['selection']),
            'training_loo_p95': cutoff, 'development_above_training_p95': int((distances['selection'] > cutoff).sum()),
            'development_median_over_training_median': float(np.median(distances['selection']) / np.median(distances['train']))}
        result['transfer'][str(k)] = {}
        for role, target, target_var in [('train', train_effect, train_variance), ('selection', development_effect, development_variance)]:
            ids = neighbors[role][:, :k]
            pred = train_effect[ids].mean(1)
            error = np.mean((pred - target) ** 2, axis=1)
            mc = (target_var + train_variance[ids].sum(1) / (k*k)).mean(1)
            arrays[f'{role}_knn{k}_error'] = error
            arrays[f'{role}_knn{k}_noise_corrected_error'] = error - mc
            result['transfer'][str(k)][role] = {'mse': float(error.mean()), 'estimated_noise_variance': float(mc.mean()),
                                               'noise_corrected_mse': float((error - mc).mean())}
    for rep, errors in model_errors.items():
        result['error_distance_spearman'][rep] = correlation(arrays['selection_distance_k1'], errors, ranks=True)
    low, high = train.min(0), train.max(0)
    outside = (development < low) | (development > high)
    result['coordinate_ranges'] = {'development_any_outside': int(outside.any(1).sum()),
                                   'development_mean_fraction_outside': float(outside.mean()),
                                   'training_exact_neighbor_duplicates': int((arrays['train_distance_k1'] == 0).sum()),
                                   'development_exact_training_duplicates': int((arrays['selection_distance_k1'] == 0).sum())}
    return result, arrays


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    cfg, manifest = json.loads(args.config.read_text()), json.loads(args.manifest.read_text())
    for path, digest in manifest['files'].items():
        assert sha(path) == digest, path
    started = time.time()
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    with np.load(manifest['data'], allow_pickle=False) as f:
        assert not any('test' in k for k in f.files)
        data = {k: f[k].copy() for k in ['train_x', 'train_y', 'train_seeds', 'selection_x', 'selection_y', 'selection_seeds']}
    collection = Path(manifest['collection'])
    protocol = json.loads((collection / 'protocol.json').read_text())
    assert protocol['candidate_order'] == cfg['candidate_order']
    assert protocol['evaluation_streams'] == cfg['future_streams']
    receipt_hashes = {}
    for role in cfg['roles']:
        seeds = data[role + '_seeds'].tolist()
        assert seeds == list(range(*cfg['sources'][role]))
        for i, seed in enumerate(seeds):
            folder = collection / role / f'episode-{seed}'
            receipt_path = folder / 'complete.json'
            receipt = json.loads(receipt_path.read_text())
            assert receipt['eligible'] and receipt['seed'] == seed and receipt['phase'] == role
            receipt_hashes[str(receipt_path)] = sha(receipt_path)
            assert sha(folder / 'bank_inputs.npz') == receipt['files']['bank_inputs.npz']
            with np.load(folder / 'bank_inputs.npz') as bank:
                np.testing.assert_array_equal(bank['x'], data[role + '_x'][i])
            np.testing.assert_array_equal(receipt['outcomes'], data[role + '_y'][i])
            for a, name in enumerate(cfg['candidate_order']):
                for f, stream in enumerate(cfg['future_streams']):
                    file = folder / f'branch-{stream}-{name}.json'
                    assert sha(file) == receipt['files'][file.name]
                    branch = json.loads(file.read_text())
                    assert branch['stream'] == stream and branch['success'] == bool(data[role + '_y'][i, a, f])
    write(out / 'collection-verification.json', {'receipts': receipt_hashes, 'verified_banks': 160, 'verified_branch_results': 6400})
    result = {'identity': {'config_sha256': sha(args.config), 'manifest_sha256': sha(args.manifest), 'source_sha256': sha(__file__)},
              'test_data_loaded': False, 'trained_models': False, 'reliability': {}, 'coverage': {}, 'model_errors': {}}
    reli = {}
    for index, role in enumerate(cfg['roles']):
        result['reliability'][role], reli[role] = reliability(data[role + '_y'], cfg['bootstrap_seed'] + index, cfg['bootstrap_repetitions'])
        np.savez_compressed(out / f'reliability-{role}.npz', seeds=data[role + '_seeds'], **reli[role])
    fixed = Path(manifest['fixed_fit'])
    errors = {}
    for rep in ['absolute', 'relative']:
        raw = np.load(fixed / f'predictions-{rep}-selection-2000.npy')
        assert raw.shape == (3, 32, 5)
        p = np.exp(-np.logaddexp(0, -raw.mean(0, dtype=np.float64)))
        errors[rep] = ((p[:, 1:] - p[:, :1] - reli['selection']['effect']) ** 2).mean(1)
        result['model_errors'][rep] = errors[rep].tolist()
    nominal = {role: data[role + '_x'][:, 0, -1, 46:126].reshape(-1, 8, 10)[..., :3].reshape(-1, 24).astype(np.float64) for role in cfg['roles']}
    views = {}
    for name, raw in [
        ('raw_current_plus_nominal', {role: np.concatenate([data[role + '_x'][:, 0, -1, :46], nominal[role]], axis=1).astype(np.float64) for role in cfg['roles']}),
        ('raw_history_plus_nominal', {role: np.concatenate([data[role + '_x'][:, 0, :, :46].reshape(len(nominal[role]), -1), nominal[role]], axis=1).astype(np.float64) for role in cfg['roles']}),
        ('nominal_xyz', nominal)]:
        train, dev, meta = standardize(raw['train'], raw['selection'], cfg['training_constant_threshold'])
        views[name] = train, dev, {**meta, 'scale': 'training mean/std; constant coordinates omitted'}
    features_dir = Path(manifest['previous_fit'])
    for seed in cfg['parent_seeds']:
        with np.load(features_dir / f'features-{seed}.npz') as f:
            for prefix, dim in [('context', 64), ('common', 88)]:
                views[f'{prefix}_{seed}'] = (f['train_relative'][:, 0, :dim].astype(np.float64),
                                           f['selection_relative'][:, 0, :dim].astype(np.float64),
                                           {'scale': 'unchanged model features', 'input_dimensions': dim, 'active_dimensions': dim})
    assert set(views) == set(cfg['views'])
    for name in cfg['views']:
        train, dev, meta = views[name]
        val, arrays = coverage(train, dev, reli['train']['effect'], reli['selection']['effect'],
                              reli['train']['effect_variance'], reli['selection']['effect_variance'], errors, tuple(cfg['neighbors']))
        val['representation'] = meta
        result['coverage'][name] = val
        np.savez_compressed(out / f'coverage-{name}.npz', **arrays)
    te, de = reli['train']['effect'], reli['selection']['effect']
    result['effect_transfer_baselines'] = {'zero': {'train': float((te**2).mean()), 'selection': float((de**2).mean())},
        'training_action_mean': {'train_loo': float((((te.sum(0)-te)/(len(te)-1)-te)**2).mean()),
                                 'selection': float(((te.mean(0)-de)**2).mean())}}
    result['complete'] = True
    result['elapsed_seconds'] = time.time() - started
    for path, digest in manifest['files'].items():
        assert sha(path) == digest
    write(out / 'results.json', result)
    print(json.dumps({'complete': True, 'sources': 160, 'views': len(views), 'elapsed_seconds': result['elapsed_seconds']}))


if __name__ == '__main__':
    main()
