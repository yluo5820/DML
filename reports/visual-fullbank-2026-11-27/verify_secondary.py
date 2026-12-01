"""Independently recompute frozen full-bank summaries; no simulator or fitting."""
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
REPORT = HERE / 'verified'
assert json.loads((REPORT / 'verification.json').read_text())['passed']
result = json.loads((REPORT / 'results.json').read_text())
raw = json.loads((REPORT / 'raw_predictions.json').read_text())['sources']
assert [r['source'] for r in raw] == list(range(67000, 67128))
y = np.array([r['outcomes'] for r in raw])
assert y.shape == (128, 32, 16) and np.isin(y, [0, 1]).all()
n = len(raw)
draws = np.random.default_rng(result['bootstrap_seed']).integers(n, size=(10000, n))
arms = {name: np.stack([y[i, r['frozen_choices'][name]] for i, r in enumerate(raw)])
        for name in raw[0]['frozen_choices']}
a_choice = [max(range(32), key=lambda c: y[i, c, :8].sum()) for i in range(n)]
b_choice = [max(range(32), key=lambda c: y[i, c, 8:].sum()) for i in range(n)]
assert a_choice == result['split_a_choices'] and b_choice == result['split_b_choices']
arms['cross_evaluated_selector'] = np.stack([
    np.r_[y[i, b_choice[i], :8], y[i, a_choice[i], 8:]] for i in range(n)])
arms['same_bank_hindsight'] = np.stack([
    y[i, max(range(32), key=lambda c: y[i, c].sum())] for i in range(n)])
arms['uniform_expected'] = y.mean(axis=1)
assert set(arms) == set(result['methods'])


def check_stats(values, expected):
    source_means = values.mean(axis=1)
    np.testing.assert_allclose(source_means.mean(), expected['mean'], atol=1e-14, rtol=0)
    interval = np.percentile(source_means[draws].mean(axis=1), [2.5, 97.5])
    np.testing.assert_allclose(interval, expected['interval_95'], atol=1e-14, rtol=0)


def check_difference(left, right, expected):
    check_stats(left - right, expected)
    diff = (left - right).sum(axis=1)
    for name, value in [('sources_improved', sum(diff > 0)),
                        ('sources_worsened', sum(diff < 0)),
                        ('sources_tied', sum(diff == 0))]:
        assert int(value) == expected[name]
    if 'rescues' in expected:
        assert int(((left == 1) & (right == 0)).sum()) == expected['rescues']
        assert int(((left == 0) & (right == 1)).sum()) == expected['lost_successes']


native = arms['mulligan_min_q32']
for name, data in arms.items():
    check_stats(data, result['methods'][name]['success'])
    check_difference(data, native, result['methods'][name]['versus_native'])
    check_stats(data - arms['uniform_expected'], result['methods'][name]['versus_uniform'])
for name, expected in result['outcome_selector_minus_learned'].items():
    check_difference(arms['cross_evaluated_selector'], arms[name], expected)
check_difference(arms['cross_evaluated_selector'], native, result['primary'])


def pair_metrics(scores, truth):
    correct = ties = unequal = outcome_ties = 0
    for j, k in itertools.combinations(range(32), 2):
        if truth[j] == truth[k]:
            outcome_ties += 1
            continue
        unequal += 1
        if scores[j] == scores[k]:
            ties += 1
        elif (scores[j] > scores[k]) == (truth[j] > truth[k]):
            correct += 1
    return dict(value=(correct + ties / 2) / unequal if unequal else None,
                unequal_outcome_pairs=unequal, outcome_ties=outcome_ties,
                score_ties_on_unequal_pairs=ties)


diagnostic_rows = {r['source']: r for r in result['diagnostics']['per_source']}
metrics = {name: [] for name in result['diagnostics']['summary']}
for i, row in enumerate(raw):
    if not row['eligible']:
        assert y[i].all()
        continue
    expected = diagnostic_rows[row['source']]
    truth = y[i].mean(axis=1)
    scores = {'native': row['native_min_q'],
              'foresight': -np.array(row['raw_failure_logits']['foresight']),
              'fierce_inspired': -np.array(row['raw_failure_logits']['fierce_inspired'])}
    for name, score in scores.items():
        m = pair_metrics(score, truth)
        assert m == expected['concordance'][name]
        metrics[name].append(m)
    for name, first, second in [('repeatability_a_predicts_b', slice(0, 8), slice(8, 16)),
                                ('repeatability_b_predicts_a', slice(8, 16), slice(0, 8))]:
        m = pair_metrics(y[i, :, first].mean(axis=1), y[i, :, second].mean(axis=1))
        assert m == expected[name]
        metrics[name].append(m)
    assert expected['action_mean_min'] == truth.min()
    assert expected['action_mean_max'] == truth.max()
    np.testing.assert_array_equal(expected['action_advantages_over_native'],
                                  truth - truth[row['frozen_choices']['mulligan_min_q32']])
    assert expected['all_candidate_futures_succeed'] == bool(y[i].all())
    assert expected['all_candidate_futures_fail'] == bool(not y[i].any())

for name, rows in metrics.items():
    expected = result['diagnostics']['summary'][name]
    values = np.array([r['value'] for r in rows if r['value'] is not None])
    assert len(values) == expected['informative_sources']
    np.testing.assert_allclose(values.mean(), expected['conditional_source_mean'], atol=1e-14, rtol=0)
    picks = np.random.default_rng(result['bootstrap_seed'] + 1).integers(len(values), size=(10000, len(values)))
    np.testing.assert_allclose(np.percentile(values[picks].mean(axis=1), [2.5, 97.5]),
                               expected['conditional_source_interval_95'], atol=1e-14, rtol=0)
    for key in ['unequal_outcome_pairs', 'outcome_ties', 'score_ties_on_unequal_pairs']:
        assert sum(r[key] for r in rows) == expected[key]

summary = {
    'passed': True, 'sources': n, 'eligible_sources': sum(r['eligible'] for r in raw),
    'all_method_means_intervals_rescues_losses_verified': True,
    'all_per_source_and_aggregate_concordance_repeatability_verified': True,
    'all_candidate_futures_succeed_sources': int(y.all(axis=(1, 2)).sum()),
    'all_candidate_futures_fail_sources': int((~y.any(axis=(1, 2))).sum()),
    'sources_with_unequal_candidate_means': int((np.ptp(y.mean(axis=2), axis=1) > 0).sum()),
    'sources_with_any_paired_candidate_outcome_difference': int((np.ptp(y, axis=1) > 0).any(axis=1).sum()),
    'diagnostic_scope': 'Observed finite outcome bank; not proof of true zero effects or a true oracle',
    'raw_sha256': hashlib.sha256((REPORT / 'raw_predictions.json').read_bytes()).hexdigest(),
    'results_sha256': hashlib.sha256((REPORT / 'results.json').read_bytes()).hexdigest(),
}
destination = HERE / 'secondary-verification.json'
assert not destination.exists(), 'Preserve previous receipt'
destination.write_text(json.dumps(summary, indent=2) + '\n')
print(json.dumps(summary, indent=2))
