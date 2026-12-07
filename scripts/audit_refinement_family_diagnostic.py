"""Independently reconstruct the exploratory family diagnostic from parent banks.

No analysis functions are imported. Choices use scalar loops over candidate and
future IDs; bootstrap intervals use source multiplicities rather than indexed
row means. The passed parent audit binds every consumed raw file.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np


PARENT = '0c0669eb528c34ed69c7bde1fc11b6238e4ac15e6b66e24a9506ff8a35b21876'
FAMILIES = {'endpoint': [0, 1] + list(range(2, 10)),
            'path_bend': [0, 1] + list(range(10, 18)), 'union': list(range(18))}
PAIRS = {
    'gate_minus_learned_union': ('outcome_gate', 'learned_union'),
    'optimistic_shortlist_minus_learned_union': ('optimistic_shortlist', 'learned_union'),
    'all_outcomes_minus_gate': ('outcome_union', 'outcome_gate'),
    'all_outcomes_minus_learned_union': ('outcome_union', 'learned_union'),
    'endpoint_outcomes_minus_learned': ('outcome_endpoint', 'learned_endpoint'),
    'bend_outcomes_minus_learned': ('outcome_path_bend', 'learned_path_bend'),
    'bend_learned_minus_union_learned': ('learned_path_bend', 'learned_union'),
    'gate_minus_nominal': ('outcome_gate', 'nominal'),
}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024**2), b''):
            h.update(block)
    return h.hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def winner(slots, values):
    ordered = sorted(set(int(x) for x in slots))
    selected = ordered[0]
    for slot in ordered[1:]:
        if values[slot] > values[selected]:
            selected = slot
    return selected


def reconstruct_source(y, scores, reps, early, source, scorer):
    f = len(y[0]); half = f // 2
    signal = [float(x) * (1 if scorer == 'native' else -1) for x in scores]
    picks = {bank: 0 if early else winner(slots, signal) for bank, slots in FAMILIES.items()}
    short = [picks['endpoint'], picks['path_bend']]
    assert winner(short, signal) == picks['union']
    counts = [[sum(int(y[c][j]) for j in range(h * half, (h+1) * half))
               for c in range(18)] for h in range(2)]
    gate = [0 if early else winner(short, counts[h]) for h in range(2)]
    full = {bank: [0 if early else winner(slots, counts[h]) for h in range(2)]
            for bank, slots in FAMILIES.items()}
    total = [counts[0][i] + counts[1][i] for i in range(18)]
    optimistic = 0 if early else winner(short, total)
    outcomes = {'nominal': [int(y[0][j]) for j in range(f)],
                'optimistic_shortlist': [int(y[optimistic][j]) for j in range(f)],
                'outcome_gate': [int(y[gate[1 - j // half]][j]) for j in range(f)]}
    for bank in FAMILIES:
        outcomes['learned_' + bank] = [int(y[picks[bank]][j]) for j in range(f)]
        outcomes['outcome_' + bank] = [int(y[full[bank][1 - j // half]][j]) for j in range(f)]
    return {'source': source, 'early_success': bool(early), 'learned_choices': picks,
            'shortlist': short, 'shortlist_representatives': [int(reps[i]) for i in short],
            'shortlist_same_executable': bool(reps[short[0]] == reps[short[1]]),
            'shortlist_unequal_success_counts': total[short[0]] != total[short[1]],
            'gate_choices_from_first_second_halves': gate,
            'full_choices_from_first_second_halves': full,
            'optimistic_shortlist_choice': optimistic,
            'learned_union_family': 'control' if picks['union'] < 2 else
                                   'endpoint' if picks['union'] < 10 else 'path_bend',
            'evaluation_outcomes': outcomes}


def audit(run, results_path, protocol_path, parent_path):
    result, protocol, parent = load(results_path), load(protocol_path), load(parent_path)
    checks = 0
    def check(condition, label):
        nonlocal checks
        if not condition:
            raise ValueError(label)
        checks += 1

    check(digest(parent_path) == PARENT == result['parent_audit_sha256'] ==
          protocol['parent_audit_sha256'], 'Parent audit identity')
    check(parent['passed'] and parent['scientific_verification_complete'], 'Parent audit passed')
    check(result['protocol_sha256'] == digest(protocol_path), 'Protocol identity')
    check(result['script_sha256'] == digest(Path(__file__).with_name('diagnose_refinement_families.py')),
          'Analysis implementation identity')
    check(result['validation_dependency_sha256'] == digest(Path(__file__).with_name('audit_policy_refinement.py')),
          'Validation dependency identity')
    check(result['exploratory'] and result['prior_results_seen'] and
          result['new_simulator_trials'] == 0 and not result['training_or_new_deployable_gate'] and
          result['original_primary_unchanged'], 'Scope unchanged')
    check(protocol['banks'] == FAMILIES, 'Original family slots')
    check(set(result['cohorts']) == {'dev', 'fresh'}, 'Separate cohorts')
    consumed = {}
    summary = {}
    for role, ids, futures in [('dev', list(range(69000, 69008)), 4),
                              ('fresh', list(range(69100, 69132)), 8)]:
        c = result['cohorts'][role]; n = len(ids)
        check(c['source_ids'] == protocol['source_ids'][role] == ids, 'All allocated IDs')
        check(c['sources'] == n and c['futures'] == futures, 'Nested denominators')
        check(protocol['futures'][role] == list(range(100, 100+futures)), 'Future IDs')
        check(sorted(int(p.name) for p in (run/role).iterdir()) == ids, 'No source filtering')
        check(c['bootstrap_seed'] == 2026120602 and c['bootstrap_draws'] == 10000 and
              c['bootstrap_unit'] == 'source', 'Bootstrap specification')
        rng = np.random.default_rng(2026120602)
        draws = rng.integers(0, n, size=(10000, n))
        weights = np.array([np.bincount(row, minlength=n) for row in draws])
        def interval(values):
            # Counts are integer-valued; preserve that arithmetic through the
            # source multiplicities and avoid platform float-BLAS behavior.
            counts = np.rint(np.asarray(values) * futures).astype(np.int64)
            if not np.array_equal(counts / futures, values):
                raise ValueError('Non-integral per-source success numerator')
            return np.quantile((weights @ counts) / (n * futures), [.025, .975])
        check(set(c['scorers']) == {'native', 'foresight', 'fierce'}, 'All frozen scorers')
        reconstructed = {name: [] for name in c['scorers']}
        early_count = 0
        for source in ids:
            folder = run/role/str(source)
            for filename in ['outcomes.npz', 'scores.npz', 'executable-bank.npz',
                             'complete.json', 'choice-lock.json']:
                key = (folder/filename).relative_to(run).as_posix()
                value = digest(folder/filename)
                check(value == result['input_hashes'][key] == parent['raw_inventory'][key], 'Raw SHA256 ' + key)
                consumed[key] = value
            receipt = load(folder/'complete.json')
            check(receipt['source'] == source and receipt['role'] == role and receipt['complete'], 'Receipt identity')
            check(receipt['futures'] == list(range(100, 100+futures)), 'Receipt futures')
            early = receipt['early_success']; early_count += int(early)
            with np.load(folder/'outcomes.npz', allow_pickle=False) as z:
                y = z['success']
            with np.load(folder/'executable-bank.npz', allow_pickle=False) as z:
                reps = z['representatives']
            check(y.shape == (18, futures) and np.isin(y, [0, 1]).all(), 'Complete binary bank')
            check(not early or y.all(), 'Early successes retained')
            check(np.array_equal(reps[reps], reps) and np.all(reps <= np.arange(18)), 'Canonical representatives')
            check(np.array_equal(y, y[reps]), 'Exact duplicate outcomes')
            with np.load(folder/'scores.npz', allow_pickle=False) as z:
                for name in reconstructed:
                    scores = z['scores_' + name]
                    check(scores.shape == (18,) and np.isfinite(scores).all(), 'Finite frozen scores')
                    check(np.array_equal(scores, scores[reps]), 'Exact duplicate scores')
                    reconstructed[name].append(reconstruct_source(y, scores, reps, early, source, name))
        check(c['early_successes'] == early_count, 'Early-success denominator')
        for name, records in reconstructed.items():
            observed = c['scorers'][name]
            check(records == observed['source_records'], 'Every choice, split, record and executed outcome ' + name)
            check(observed['shortlist_same_executable_sources'] == sum(r['shortlist_same_executable'] for r in records),
                  'Duplicate shortlists')
            check(observed['shortlist_unequal_success_count_sources'] == sum(r['shortlist_unequal_success_counts'] for r in records),
                  'Unequal shortlist source counts')
            arrays = {k: [r['evaluation_outcomes'][k] for r in records] for k in records[0]['evaluation_outcomes']}
            check(set(observed['methods']) == set(arrays), 'All analysis arms')
            for method, outcomes in arrays.items():
                recorded = observed['methods'][method]
                values = [sum(row)/futures for row in outcomes]
                check(recorded['source_values'] == values, 'Method source values ' + method)
                check(recorded['successes'] == sum(map(sum, outcomes)) and recorded['positions'] == n*futures and
                      recorded['success'] == sum(values)/n, 'Method totals ' + method)
                check(np.allclose(recorded['interval_95'], interval(values), atol=1e-14, rtol=0), 'Method source interval')
                check(recorded['privileged'] == (method.startswith('outcome_') or method == 'optimistic_shortlist') and
                      recorded['same_evaluation_labels_used_for_choice'] == (method == 'optimistic_shortlist'), 'Information labels')
            for bank in FAMILIES:
                old = parent['statistics'][role]['banks'][bank]['methods']
                check([r['learned_choices'][bank] for r in records] == old[name]['logical_choices'], 'Original frozen choices')
                check(observed['methods']['learned_'+bank]['source_values'] == old[name]['success']['source_values'],
                      'Original learned utility')
                check(observed['methods']['outcome_'+bank]['source_values'] == old['opposite_half_selector']['success']['source_values'],
                      'Original split reference')
            check(set(observed['contrasts']) == set(PAIRS), 'All exploratory contrasts retained')
            for contrast, (a, b) in PAIRS.items():
                differences = [(sum(x)-sum(y))/futures for x,y in zip(arrays[a], arrays[b])]
                rescues = sum(x == 1 and y == 0 for u,v in zip(arrays[a], arrays[b]) for x,y in zip(u,v))
                losses = sum(x == 0 and y == 1 for u,v in zip(arrays[a], arrays[b]) for x,y in zip(u,v))
                expected = {'mean': sum(differences)/n, 'source_values': differences,
                            'sources_improved': sum(x > 0 for x in differences),
                            'sources_worsened': sum(x < 0 for x in differences),
                            'sources_tied': sum(x == 0 for x in differences),
                            'rescues': rescues, 'lost_successes': losses, 'paired_positions': n*futures}
                actual = observed['contrasts'][contrast]
                check({k:actual[k] for k in expected} == expected, 'Paired counts ' + contrast)
                check(np.allclose(actual['interval_95'], interval(differences), atol=1e-14, rtol=0), 'Paired source interval')
        summary[role] = {'sources': n, 'futures_per_source': futures, 'scorers': len(reconstructed)}
    check(consumed == result['input_hashes'], 'Exact input inventory')
    return {'schema': 'dml-refinement-family-independent-audit-v1', 'passed': True,
            'created_utc': datetime.now(timezone.utc).isoformat(), 'checks': checks,
            'consumed_raw_files': len(consumed), 'cohorts': summary,
            'results_sha256': digest(results_path), 'protocol_sha256': digest(protocol_path),
            'parent_audit_sha256': digest(parent_path), 'auditor_sha256': digest(__file__),
            'scientific_scope': 'Exploratory existing-data diagnostic; no new simulator trials or fitted gate.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('run', 'results', 'protocol', 'parent-audit', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    verified = audit(args.run, args.results, args.protocol, args.parent_audit)
    with args.output.open('x') as f:
        json.dump(verified, f, indent=2); f.write('\n')
    print(json.dumps(verified))


if __name__ == '__main__':
    main()
