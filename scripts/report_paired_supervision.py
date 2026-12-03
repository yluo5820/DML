"""Audit complete cohorts and report every planned paired-supervision arm."""
import argparse
import itertools
from pathlib import Path
import time

import numpy as np
from scipy.special import expit
from sklearn.metrics import roc_auc_score

import run_mechanism_pilot as base
import paired_supervision as learning


def paired(a, b, draws):
    difference = (a - b).mean(1)
    return {'difference': float(difference.mean()),
            'interval_95': np.quantile(difference[draws].mean(1), [.025, .975]).tolist(),
            'rescued_futures': float(((1 - b) * a).sum()),
            'lost_futures': float((b * (1 - a)).sum()),
            'per_source_difference': difference.tolist()}


def crossfit_selector(y):
    assert y.shape[1:] == (5, 8)
    a = y[:, :, :4].mean(-1).argmax(1)
    b = y[:, :, 4:].mean(-1).argmax(1)
    ids = np.arange(len(y))
    return np.concatenate([y[ids, b, :4], y[ids, a, 4:]], axis=1), a, b


def concordance(scores, means):
    values, count = [], 0
    for s, q in zip(scores, means):
        pairs = []
        for i, j in itertools.combinations(range(5), 2):
            if q[i] == q[j]: continue
            product = (s[i] - s[j]) * (q[i] - q[j])
            pairs.append(1. if product > 0 else .5 if product == 0 else 0.)
        if pairs: values.append(float(np.mean(pairs))); count += len(pairs)
    return {'mean': float(np.mean(values)) if values else None,
            'informative_sources': len(values), 'discordant_pairs': count,
            'interpretation': 'Descriptive rankings of noisy eight-future empirical means; equal source weight'}


def report(run):
    from run_paired_supervision import validate, verify_complete
    config = base.read(run / 'protocol.json'); validate(config); base.verify_inputs(run)
    frozen = learning.verify_frozen(run)
    for path, digest in frozen['development_hashes'].items():
        assert base.sha(path) == digest, f'Development data changed after freezing: {path}'
    audit_hashes = {}
    for role in ('train', 'selection', 'test'):
        for seed in config[role + '_seeds']:
            folder = run / role / f'episode-{seed}'; verify_complete(folder, config)
            audit_hashes[str(folder / 'complete.json')] = base.sha(folder / 'complete.json')
    selected = base.read(run / 'selection.json')
    eligible, excluded, ys, members, choices = [], [], [], {a: [] for a in learning.ARMS}, {a: [] for a in learning.ARMS}
    per_source = []
    for seed in config['test_seeds']:
        folder = run / 'test' / f'episode-{seed}'; complete = base.read(folder / 'complete.json')
        if not complete['eligible']:
            excluded.append(seed); continue
        row = base.read(folder / 'choices.json')
        assert row['locked_unix'] >= frozen['frozen_unix']
        assert row['payload']['selection_sha256'] == base.sha(run / 'selection.json')
        with np.load(folder / 'bank_inputs.npz', allow_pickle=False) as data:
            score = learning.scores(selected['paths'], data['x'])
        assert score == row['payload']['scores'], 'Independent score reproduction changed'
        y = np.asarray([[float(base.read(folder / f'branch-{s}-{cid}.json')['success']) for s in config['evaluation_streams']]
                        for cid in config['candidate_order']])
        assert y.tolist() == complete['outcomes']
        for arm in learning.ARMS:
            values = np.asarray(score[arm]['member_success_logits'])
            assert int(values.mean(0).argmax()) == score[arm]['choice']
            members[arm].append(values); choices[arm].append(score[arm]['choice'])
        eligible.append(seed); ys.append(y)
        per_source.append({'seed': seed, 'outcomes': y.tolist(), 'scores': score})
    y = np.asarray(ys); assert len(eligible) + len(excluded) == 64 and len(y)
    members = {a: np.asarray(v) for a, v in members.items()}
    choices = {a: np.asarray(v, int) for a, v in choices.items()}
    ids = np.arange(len(y)); eligible_map = {seed: i for i, seed in enumerate(eligible)}
    def include_all(values):
        return np.asarray([values[eligible_map[s]] if s in eligible_map else np.ones(8) for s in config['test_seeds']])
    outcomes = {a: include_all(y[ids, c]) for a, c in choices.items()}
    outcomes.update(nominal=include_all(y[:, 0]), uniform_expected=include_all(y.mean(1)),
                    always_minus_full=include_all(y[:, 1]),
                    development_constant=include_all(y[:, selected['constant_choice']]),
                    realized_hindsight=include_all(y.max(1)))
    crossfit, first, second = crossfit_selector(y); outcomes['split_half_simulator'] = include_all(crossfit)
    rng = np.random.default_rng(config['bootstrap_seed'])
    draws = rng.integers(0, 64, (config['bootstrap_repetitions'], 64))
    results = {}
    for arm, values in outcomes.items():
        rates = values.mean(1)
        results[arm] = {'success_rate': float(rates.mean()), 'successes_or_expectation_over_512_futures': float(values.sum()),
                        'success_interval_95': np.quantile(rates[draws].mean(1), [.025, .975]).tolist(),
                        'versus_nominal': paired(values, outcomes['nominal'], draws)}
        if arm in choices:
            results[arm]['choices'] = choices[arm].tolist()
            results[arm]['replaced_sources'] = int((choices[arm] != 0).sum())
            p = expit(members[arm]).mean(1)
            predicted = p[:, 1:] - p[:, :1]; measured = y[:, 1:].mean(-1) - y[:, :1].mean(-1)
            squared = (predicted - measured) ** 2
            results[arm]['delta_mse'] = float(squared.mean())
            results[arm]['per_source_delta_mse'] = squared.mean(1).tolist()
            results[arm]['concordance'] = concordance(members[arm].mean(1), y.mean(-1))
            nominal_labels = 1 - y[:, 0].reshape(-1)
            nominal_risk = np.repeat(-members[arm][:, :, 0].mean(1), 8)
            results[arm]['nominal_failure_auroc_pooled_futures'] = float(roc_auc_score(nominal_labels, nominal_risk)) if len(np.unique(nominal_labels)) == 2 else None
            member_results = []
            for k in range(3):
                c = members[arm][:, k].argmax(1); v = include_all(y[ids, c])
                member_results.append({'seed': config['training']['seeds'][k], 'choices': c.tolist(),
                    'success_rate': float(v.mean()), 'versus_nominal': paired(v, outcomes['nominal'], draws)})
            results[arm]['members'] = member_results
    contrasts = {f'P_minus_{b}': paired(outcomes['P'], outcomes[b], draws)
                 for b in ('B', 'nominal', 'F', 'N', 'uniform_expected', 'always_minus_full', 'development_constant')}
    mse_delta = np.asarray(results['P']['per_source_delta_mse']) - results['B']['per_source_delta_mse']
    eligible_draws = np.random.default_rng(config['bootstrap_seed'] + 1).integers(0, len(y), (config['bootstrap_repetitions'], len(y)))
    summary = {'complete': True, 'allocated_test_seeds': config['test_seeds'], 'eligible_test_seeds': eligible,
        'early_success_exclusions': excluded, 'source_count': 64, 'futures_per_source': 8,
        'primary': contrasts['P_minus_B'], 'comparisons': contrasts, 'methods': results,
        'eligible_only_P_minus_B': {'difference': float((y[ids, choices['P']] - y[ids, choices['B']]).mean()),
            'interval_95': np.quantile((y[ids, choices['P']] - y[ids, choices['B']]).mean(1)[eligible_draws].mean(1), [.025, .975]).tolist()},
        'delta_mse_P_minus_B': {'difference': float(mse_delta.mean()), 'interval_95': np.quantile(mse_delta[eligible_draws].mean(1), [.025, .975]).tolist()},
        'development_constant': selected['constant_choice'], 'split_half_choices': [first.tolist(), second.tolist()],
        'uncertainty': 'Source-cluster percentile intervals, fitted models fixed; repeated futures are not independent sources.',
        'limitations': ['Pilot of one action family, task, decision time and continuation policy.',
                        'P versus B isolates the added loss; N differs in training-label count.',
                        'Empirical action means remain noisy; split-half selector has privileged outcome access.',
                        'All planned arms reported; no test model selection or gate fitting.']}
    output = run / 'evaluation'; output.mkdir(exist_ok=True)
    base.atomic_json(output / 'results.json', summary)
    base.atomic_json(output / 'raw_predictions.json', {'sources': per_source, 'outcomes_all_allocated': {k: v.tolist() for k, v in outcomes.items()}})
    text = ['# Paired supervision pilot results', '',
        f"Complete cohort: 64 allocated test episodes, {len(eligible)} eligible at step 40, {len(excluded)} early successes; eight paired futures each.", '',
        'Primary comparison is P (BCE plus action-difference loss) versus B (BCE on identical branch data).', '',
        '| Method | Success | Difference versus nominal | 95% interval | Rescues / lost futures |',
        '|---|---:|---:|---|---|']
    for arm, record in results.items():
        c = record['versus_nominal']; lo, hi = c['interval_95']
        text.append(f"| {arm} | {100*record['success_rate']:.2f}% | {100*c['difference']:+.2f} pp | [{100*lo:+.2f}, {100*hi:+.2f}] | {c['rescued_futures']:g} / {c['lost_futures']:g} |")
    primary = contrasts['P_minus_B']; lo, hi = primary['interval_95']
    text += ['', f"Primary P minus B: **{100*primary['difference']:+.2f} percentage points**, 95% source-cluster interval **[{100*lo:+.2f}, {100*hi:+.2f}]**.", '',
             'F is frozen; N is nominal-label adaptation with common branch-based checkpoint selection. The three adapted arms share architecture and initialization. Uniform outcomes and corresponding rescue/loss counts are expectations. Realized hindsight is optimistic; split-half simulator selection uses disjoint futures.', '',
             'Source-level details, per-member behavior, action-difference errors and concordance are in results.json and raw_predictions.json. These intervals do not include variation from retraining on a new adaptation cohort.']
    (output / 'RESULTS.md').write_text('\n'.join(text) + '\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names = ['nominal', 'F', 'N', 'B', 'P', 'uniform_expected', 'always_minus_full', 'development_constant', 'split_half_simulator', 'realized_hindsight']
    fig, ax = plt.subplots(figsize=(10, 5), constrained_layout=True)
    means = np.asarray([results[a]['success_rate'] for a in names]) * 100
    intervals = np.asarray([results[a]['success_interval_95'] for a in names]) * 100
    ax.errorbar(means, np.arange(len(names)), xerr=np.maximum(0, np.stack([means - intervals[:, 0], intervals[:, 1] - means])), fmt='o', capsize=3)
    ax.set_yticks(np.arange(len(names)), names); ax.invert_yaxis(); ax.set_xlabel('Success percentage; 95% source-cluster interval')
    ax.set_title('Paired supervision pilot: 64 allocated sources, eight futures each')
    fig.savefig(output / 'comparison.png', dpi=180); plt.close(fig)
    base.atomic_json(output / 'verification.json', {'passed': True, 'verified_unix': time.time(),
        'reporter_sha256': base.sha(__file__), 'cohort_complete_sha256': audit_hashes,
        'frozen_models_sha256': base.sha(run / 'frozen_models.json'),
        'checks': ['Complete fixed cohorts', 'Source and trajectory hashes', 'Scored and executed chunks',
                   'Exact reversed-order replay', 'Choices locked before futures', 'Frozen model/selection chain',
                   'Recomputed predictions and all paired source statistics'],
        'artifact_sha256': {p.name: base.sha(p) for p in output.iterdir() if p.is_file() and p.name != 'verification.json'}})
    return summary


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--run', type=Path, required=True)
    report(p.parse_args().run.resolve())
