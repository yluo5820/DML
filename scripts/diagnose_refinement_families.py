"""Separate shortlist quality from family selection on a verified fixed bank.

This is an exploratory outcome-informed diagnostic, not a trained gate or a
replacement for the original pilot. Selection and evaluation futures are split.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np

import audit_policy_refinement
from audit_policy_refinement import validate_arrays


PARENT_AUDIT = '0c0669eb528c34ed69c7bde1fc11b6238e4ac15e6b66e24a9506ff8a35b21876'
BANKS = {'endpoint': [0, 1, *range(2, 10)],
         'path_bend': [0, 1, *range(10, 18)], 'union': list(range(18))}
SCORERS = ('native', 'foresight', 'fierce')
SEED, DRAWS = 2026120602, 10000
IDS = {'dev': list(range(69000, 69008)), 'fresh': list(range(69100, 69132))}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def best(slots, values):
    """Maximize a signal, breaking ties by global slot, not family order."""
    return min((int(i) for i in slots), key=lambda i: (-values[i], i))


def cross_choices(y, slots):
    """Return choices from first/second selection halves, without evaluation."""
    half = y.shape[1] // 2
    return [best(slots, y[:, :half].sum(1)), best(slots, y[:, half:].sum(1))]


def evaluate_cross(y, choices):
    half = y.shape[1] // 2
    # First evaluation half uses the choice made on the second half, and vice versa.
    return np.concatenate((y[choices[1], :half], y[choices[0], half:]))


def paired_summary(a, b, resamples):
    a, b = np.asarray(a, dtype=int), np.asarray(b, dtype=int)
    difference = (a - b).sum(1)
    values = difference / a.shape[1]
    interval = np.quantile(values[resamples].mean(1), [.025, .975])
    return {'mean': float(values.mean()), 'interval_95': interval.tolist(),
            'source_values': values.tolist(),
            'sources_improved': int((difference > 0).sum()),
            'sources_worsened': int((difference < 0).sum()),
            'sources_tied': int((difference == 0).sum()),
            'rescues': int(((a == 1) & (b == 0)).sum()),
            'lost_successes': int(((a == 0) & (b == 1)).sum()),
            'paired_positions': int(a.size)}


def analyze_cohort(data, draws=DRAWS, seed=SEED):
    y, scores, ids, _, early = validate_arrays(**data)
    n, _, futures = y.shape
    reps = np.asarray(data['representatives'])
    resamples = np.random.default_rng(seed).integers(0, n, (draws, n))
    output = {'source_ids': ids.tolist(), 'sources': n, 'futures': futures,
              'early_successes': int(early.sum()), 'bootstrap_unit': 'source',
              'bootstrap_seed': seed, 'bootstrap_draws': draws, 'scorers': {}}
    for name in SCORERS:
        signal = scores[name] * (1 if name == 'native' else -1)
        executions = {key: [] for key in (
            'nominal', 'learned_union', 'learned_endpoint', 'learned_path_bend',
            'outcome_gate', 'optimistic_shortlist', 'outcome_endpoint',
            'outcome_path_bend', 'outcome_union')}
        records = []
        for i, source in enumerate(ids):
            choices = {family: best(slots, signal[i]) for family, slots in BANKS.items()}
            if early[i]:
                choices = {family: 0 for family in BANKS}
            shortlist = [choices['endpoint'], choices['path_bend']]
            if best(shortlist, signal[i]) != choices['union']:
                raise ValueError('Two family winners must reproduce the original union choice')
            gate = [0, 0] if early[i] else cross_choices(y[i], shortlist)
            full = {family: ([0, 0] if early[i] else cross_choices(y[i], slots))
                    for family, slots in BANKS.items()}
            hindsight = 0 if early[i] else best(shortlist, y[i].sum(1))
            executions['nominal'].append(y[i, 0])
            for family in BANKS:
                executions['learned_' + family].append(y[i, choices[family]])
                executions['outcome_' + family].append(evaluate_cross(y[i], full[family]))
            executions['outcome_gate'].append(evaluate_cross(y[i], gate))
            executions['optimistic_shortlist'].append(y[i, hindsight])
            counts = y[i].sum(1)
            records.append({'source': int(source), 'early_success': bool(early[i]),
                'learned_choices': choices, 'shortlist': shortlist,
                'shortlist_representatives': reps[i, shortlist].tolist(),
                'shortlist_same_executable': bool(reps[i, shortlist[0]] == reps[i, shortlist[1]]),
                'shortlist_unequal_success_counts': bool(counts[shortlist[0]] != counts[shortlist[1]]),
                'gate_choices_from_first_second_halves': gate,
                'full_choices_from_first_second_halves': full,
                'optimistic_shortlist_choice': hindsight,
                'learned_union_family': ('control' if choices['union'] < 2 else
                                         'endpoint' if choices['union'] < 10 else 'path_bend'),
                'evaluation_outcomes': {k: np.asarray(v[-1], int).tolist() for k, v in executions.items()}})
        arrays = {key: np.asarray(value, dtype=int) for key, value in executions.items()}
        # The identical-outcome control is descriptive and may overfit these labels.
        if np.any(arrays['optimistic_shortlist'].sum(1) < arrays['learned_union'].sum(1)):
            raise ValueError('Optimistic shortlist cannot underperform its contained learned choice')
        methods = {}
        for key, value in arrays.items():
            values = value.mean(1)
            methods[key] = {'success': float(values.mean()), 'successes': int(value.sum()),
                'positions': int(value.size), 'source_values': values.tolist(),
                'interval_95': np.quantile(values[resamples].mean(1), [.025, .975]).tolist(),
                'privileged': key.startswith('outcome_') or key == 'optimistic_shortlist',
                'same_evaluation_labels_used_for_choice': key == 'optimistic_shortlist'}
        pairs = {
            'gate_minus_learned_union': ('outcome_gate', 'learned_union'),
            'optimistic_shortlist_minus_learned_union': ('optimistic_shortlist', 'learned_union'),
            'all_outcomes_minus_gate': ('outcome_union', 'outcome_gate'),
            'all_outcomes_minus_learned_union': ('outcome_union', 'learned_union'),
            'endpoint_outcomes_minus_learned': ('outcome_endpoint', 'learned_endpoint'),
            'bend_outcomes_minus_learned': ('outcome_path_bend', 'learned_path_bend'),
            'bend_learned_minus_union_learned': ('learned_path_bend', 'learned_union'),
            'gate_minus_nominal': ('outcome_gate', 'nominal'),
        }
        output['scorers'][name] = {'methods': methods,
            'contrasts': {key: paired_summary(arrays[a], arrays[b], resamples)
                          for key, (a, b) in pairs.items()},
            'shortlist_same_executable_sources': sum(r['shortlist_same_executable'] for r in records),
            'shortlist_unequal_success_count_sources': sum(r['shortlist_unequal_success_counts'] for r in records),
            'source_records': records}
    return output


def load_verified(run, audit_path, protocol_path):
    protocol, audit = read(protocol_path), read(audit_path)
    if sha(audit_path) != PARENT_AUDIT or protocol['parent_audit_sha256'] != PARENT_AUDIT:
        raise ValueError('Expected the original passed pilot audit')
    if not (audit['passed'] and audit['scientific_verification_complete']):
        raise ValueError('Full parent scientific verification is required')
    if protocol['source_ids'] != IDS or protocol['banks'] != BANKS:
        raise ValueError('Exploratory allocation/family protocol changed')
    if protocol['bootstrap'] != {'unit': 'source', 'draws': DRAWS, 'seed': SEED, 'interval': .95}:
        raise ValueError('Bootstrap protocol changed')
    datasets, hashes = {}, {}
    for role, ids in IDS.items():
        if sorted(int(p.name) for p in (run / role).iterdir()) != ids:
            raise ValueError('All original source IDs required, without additions or filtering')
        rows = {key: [] for key in ('outcomes', 'representatives', 'early_success',
                                   'scores_native', 'scores_foresight', 'scores_fierce')}
        for source in ids:
            folder = run / role / str(source)
            for name in ('outcomes.npz', 'scores.npz', 'executable-bank.npz', 'complete.json', 'choice-lock.json'):
                path = folder / name; key = path.relative_to(run).as_posix()
                digest = sha(path)
                if digest != audit['raw_inventory'][key]:
                    raise ValueError('Changed parent raw input: ' + key)
                hashes[key] = digest
            receipt = read(folder / 'complete.json')
            if not receipt['complete'] or receipt['source'] != source or receipt['role'] != role:
                raise ValueError('Source receipt identity')
            rows['early_success'].append(receipt['early_success'])
            with np.load(folder / 'outcomes.npz', allow_pickle=False) as z:
                rows['outcomes'].append(z['success'])
            with np.load(folder / 'executable-bank.npz', allow_pickle=False) as z:
                rows['representatives'].append(z['representatives'])
            with np.load(folder / 'scores.npz', allow_pickle=False) as z:
                for name in SCORERS:
                    rows['scores_' + name].append(z['scores_' + name])
        data = {key: np.asarray(value) for key, value in rows.items()}
        data.update(source_ids=np.asarray(ids), allocated_source_ids=np.asarray(ids),
                    future_ids=np.asarray(protocol['futures'][role]))
        datasets[role] = data
    return datasets, hashes, audit


def check_parent_results(cohort, parent):
    """Require unchanged baseline choices, utility and original split references."""
    for name in SCORERS:
        d = cohort['scorers'][name]
        for family in BANKS:
            old = parent['banks'][family]['methods']
            actual = d['methods']['learned_' + family]
            if actual['source_values'] != old[name]['success']['source_values']:
                raise ValueError('Original learned utility changed')
            picks = [r['learned_choices'][family] for r in d['source_records']]
            if picks != old[name]['logical_choices']:
                raise ValueError('Original learned choices changed')
            reference = d['methods']['outcome_' + family]['source_values']
            if reference != old['opposite_half_selector']['success']['source_values']:
                raise ValueError('Original opposite-half reference changed')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('run', 'audit', 'protocol', 'output'):
        p.add_argument('--' + name, type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError('Preserve previous analysis: ' + str(a.output))
    data, hashes, audit = load_verified(a.run, a.audit, a.protocol)
    cohorts = {role: analyze_cohort(value) for role, value in data.items()}
    for role, result in cohorts.items():
        check_parent_results(result, audit['statistics'][role])
    for name, digest in hashes.items():
        if sha(a.run / name) != digest:
            raise ValueError('Parent input changed during analysis')
    report = {'schema': 'dml-refinement-family-diagnostic-v1',
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'exploratory': True, 'prior_results_seen': True, 'new_simulator_trials': 0,
        'training_or_new_deployable_gate': False, 'original_primary_unchanged': True,
        'parent_audit_sha256': sha(a.audit), 'protocol_sha256': sha(a.protocol),
        'script_sha256': sha(__file__),
        'validation_dependency_sha256': sha(audit_policy_refinement.__file__),
        'input_hashes': hashes, 'cohorts': cohorts,
        'limitations': ['Outcome-informed selection is privileged, not deployable.',
            'All new comparisons are exploratory and not multiplicity adjusted.',
            'Four labels per selection half are noisy; a null or negative gain is not proof of no useful gate.',
            'These interventions locate performance losses, not their information/representation/training cause.',
            'The two score winners are a restricted shortlist; shared controls and identical commands are retained.',
            'Gaps between references are not additive causal attribution or bounds on true optimal utility.']}
    a.output.mkdir(parents=True)
    with (a.output / 'results.json').open('x') as f:
        json.dump(report, f, indent=2, allow_nan=False); f.write('\n')
    print(json.dumps({'passed_parent_reproduction': True, 'cohorts': {k: v['sources'] for k, v in cohorts.items()},
                      'output': str(a.output), 'exploratory': True}))


if __name__ == '__main__':
    main()
