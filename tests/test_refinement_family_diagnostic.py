import numpy as np
import pytest

from diagnose_refinement_families import analyze_cohort, best, cross_choices, evaluate_cross
from audit_refinement_family_diagnostic import reconstruct_source


def data(n=1, futures=4):
    d = dict(outcomes=np.zeros((n, 18, futures), dtype=bool),
             scores_native=np.zeros((n, 18)), scores_foresight=np.zeros((n, 18)),
             scores_fierce=np.zeros((n, 18)), source_ids=np.arange(n),
             allocated_source_ids=np.arange(n), early_success=np.zeros(n, bool),
             representatives=np.tile(np.arange(18), (n, 1)), future_ids=np.arange(100, 100+futures))
    return d


def choose(d, slot, value):
    d['scores_native'][:, slot] = value
    d['scores_foresight'][:, slot] = -value
    d['scores_fierce'][:, slot] = -value


def report(d):
    return analyze_cohort(d, draws=512, seed=42)['scorers']['native']


def test_wrong_family_gate_is_distinct_from_bad_shortlist():
    d = data(); choose(d, 2, 2); choose(d, 10, 1); d['outcomes'][:, 10] = True
    r = report(d)
    assert r['methods']['learned_union']['success'] == 0
    assert r['methods']['outcome_gate']['success'] == 1
    assert r['contrasts']['all_outcomes_minus_gate']['mean'] == 0
    # Both learned winners fail, but another endpoint candidate succeeds.
    d['outcomes'][:] = False; d['outcomes'][:, 3] = True
    r = report(d)
    assert r['methods']['outcome_gate']['success'] == 0
    assert r['methods']['outcome_union']['success'] == 1
    assert r['contrasts']['endpoint_outcomes_minus_learned']['mean'] == 1


def test_outcome_gate_never_selects_using_its_evaluation_half():
    y = np.zeros((18, 4), bool); y[2, :2] = True; y[10, 2:] = True
    choices = cross_choices(y, [2, 10])
    assert choices == [2, 10]
    assert not evaluate_cross(y, choices).any()
    changed = y.copy(); changed[:, 2:] = False; changed[2, 2:] = True
    assert cross_choices(changed, [2, 10])[0] == choices[0]


def test_global_slot_ties_do_not_prefer_first_family():
    signal = np.zeros(18); signal[[0, 4]] = 1
    assert best([4, 0], signal) == 0
    assert best([4, 10], np.zeros(18)) == 4


def test_early_successes_remain_in_utility_with_no_post_success_choice():
    d = data(2); d['early_success'][0] = True; d['outcomes'][0] = True
    choose(d, 2, 2); choose(d, 10, 1); d['outcomes'][1, 10] = True
    r = report(d)
    assert r['methods']['learned_union']['success'] == .5
    assert r['methods']['outcome_gate']['success'] == 1
    assert r['source_records'][0]['gate_choices_from_first_second_halves'] == [0, 0]
    assert r['contrasts']['gate_minus_learned_union']['paired_positions'] == 8


def test_duplicate_shortlist_and_nominal_control_are_retained():
    d = data(); d['representatives'][0] = 0; d['outcomes'][:] = True
    r = report(d)
    assert r['shortlist_same_executable_sources'] == 1
    assert r['source_records'][0]['shortlist'] == [0, 0]
    assert r['contrasts']['gate_minus_learned_union']['mean'] == 0
    d['outcomes'][0, 2] = False
    with pytest.raises(ValueError, match='duplicate'):
        report(d)


def test_bootstrap_samples_sources_not_nested_futures():
    d = data(3); choose(d, 2, 2); choose(d, 10, 1)
    d['outcomes'][:, 10] = [[1, 1, 1, 1], [1, 0, 1, 0], [0, 0, 0, 0]]
    a = report(d)['contrasts']['gate_minus_learned_union']
    d['outcomes'] = np.repeat(d['outcomes'], 2, axis=2); d['future_ids'] = np.arange(100, 108)
    b = report(d)['contrasts']['gate_minus_learned_union']
    assert a['mean'] == b['mean']
    assert a['interval_95'] == b['interval_95']
    assert a['source_values'] == b['source_values']


def test_rescues_and_losses_do_not_replace_source_counts():
    d = data(2); choose(d, 2, 2); choose(d, 10, 1)
    d['outcomes'][:, 2] = [[1, 0, 1, 0], [0, 0, 0, 0]]
    d['outcomes'][:, 10] = [[0, 1, 1, 1], [1, 1, 1, 1]]
    r = report(d)['contrasts']['gate_minus_learned_union']
    assert r['rescues'] == 5 and r['lost_successes'] == 1
    assert r['sources_tied'] == 1 and r['sources_improved'] == 1
    assert r['mean'] == .5


def test_scalar_auditor_matches_split_choices_without_evaluation_leakage():
    d = data(); choose(d, 2, 2); choose(d, 10, 1)
    d['outcomes'][0, 2, :2] = True; d['outcomes'][0, 10, 2:] = True
    observed = report(d)['source_records'][0]
    reconstructed = reconstruct_source(d['outcomes'][0], d['scores_native'][0],
                                        d['representatives'][0], False, 0, 'native')
    assert observed == reconstructed
    assert reconstructed['gate_choices_from_first_second_halves'] == [2, 10]
    assert reconstructed['evaluation_outcomes']['outcome_gate'] == [0, 0, 0, 0]


def test_missing_sources_and_nonfinite_signals_fail_closed():
    d = data(); d['allocated_source_ids'] = np.arange(2)
    with pytest.raises(ValueError): report(d)
    d = data(); d['scores_native'][0, 1] = np.nan
    with pytest.raises(ValueError): report(d)
