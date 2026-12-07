"""Independent audit of the prespecified fresh64 candidate-size replication.

Selection/statistical reconstruction reuses the unchanged independent scalar
implementation, never the result producer. Execution/model certification is
inherited only from a passed, explicitly hash-bound full parent audit.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re

import numpy as np
import audit_candidate_set_size as independent

PROTOCOL_SHA256 = '8ed38df41d3fb4b4f7a0021235ff160fc248ae051e24b3bf220c1d0460679028'
SOURCE_IDS = list(range(69200, 69264))
FUTURE_IDS = list(range(100, 108))
REVISION = '07adc9ba220dd510659316c40900e2f5b3a1aea5'
MODEL_MANIFEST = 'cb9265596e07b01c0072a87129cf3d4e14eb22e385e7dc2dd84380b0b392ae90'
EXCLUDED_IDS = list(range(69000, 69008)) + list(range(69100, 69132))
SCORERS = ('native', 'foresight', 'fierce')
require = independent.require
sha256 = independent.sha256
read_json = independent.read_json


def validate_protocol(path):
    require(sha256(path) == PROTOCOL_SHA256, 'Frozen fresh64 protocol SHA256 mismatch')
    protocol = read_json(path)
    independent.compare(protocol, {
        'schema': 'dml-refinement-candidate-size-fresh64-protocol-v1',
        'source_ids': SOURCE_IDS, 'future_ids': FUTURE_IDS,
        'parent_revision': REVISION, 'parent_audit_sha256': None,
        'parent_relative_model_manifest_sha256': MODEL_MANIFEST,
        'excluded_development_ids': EXCLUDED_IDS, 'prior_results_seen': False,
        'prior_pilot_results_seen': True, 'interim_analysis': False,
        'optional_stopping': False, 'fixed_cohort_required': True,
        'new_relative_absolute_heads_included': False,
        'methods': independent.METHODS, 'candidate_counts': independent.SIZES,
        'blocks': independent.BLOCKS,
        'bootstrap': {'unit': 'source_after_averaging_subset_orders_and_futures',
                      'draws': 10000, 'seed': 2026120701, 'interval': .95},
    })
    return protocol


def load_authenticated(run, parent_path, expected_parent_sha256, protocol):
    """Fail closed on source identity, completed science and every raw input."""
    require(isinstance(expected_parent_sha256, str) and re.fullmatch(r'[0-9a-f]{64}', expected_parent_sha256), 'Explicit parent audit SHA256 required')
    require(sha256(parent_path) == expected_parent_sha256, 'Parent audit SHA256 mismatch')
    parent = read_json(parent_path)
    require(parent.get('passed') is True and parent.get('scientific_verification_complete') is True, 'Parent scientific audit did not pass')
    require(parent['allocated_sources']['fresh'] == SOURCE_IDS and parent['allocated_sources'].get('dev') == [], 'Parent source denominator')
    require(parent['paired_futures']['fresh'] == FUTURE_IDS, 'Parent future denominator')
    run = Path(run)
    require(sorted(p.name for p in (run / 'fresh').iterdir()) == [str(x) for x in SOURCE_IDS], 'Complete fresh IDs, without additions or replacements')
    inventory = parent['raw_inventory']
    authenticated = {}

    def file(name):
        require(name in inventory, 'Raw file missing from parent inventory: ' + name)
        path = run / name
        value = sha256(path)
        require(value == inventory[name], 'Raw SHA256 mismatch: ' + name)
        authenticated[name] = value
        return path

    config = read_json(file('protocol.json'))
    require(config['schema'] == 'dml-relative-refinement-v1' and config['sources']['fresh'] == SOURCE_IDS and config['sources']['dev'] == [], 'Frozen fresh64 parent configuration')
    require(config['futures']['fresh'] == FUTURE_IDS and config['logical_slots'] == 18, 'Parent configured future/slot denominator')
    require(config['relative_model_manifest_sha256'] == MODEL_MANIFEST, 'Frozen relative-model identity')
    training = config['relative_scorer_training']
    require(training['development_source_ids'] == EXCLUDED_IDS and training['evaluation_source_ids'] == SOURCE_IDS, 'Training/evaluation source separation')
    require(config['primary'] == 'relative_minus_nominal', 'Parent primary unchanged')
    lock = read_json(file('run-lock.json'))
    require(lock['config_sha256'] == parent['config_sha256'] and lock['dml_revision'] == REVISION, 'Frozen parent revision/configuration identity')
    completed = read_json(file('collection-complete.json'))
    require(completed['collection_complete'] is True and completed['all_allocated_ids']['fresh'] == SOURCE_IDS and completed['all_allocated_ids'].get('dev') == [], 'Complete parent cohort receipt')
    source_evidence = parent['source_evidence']['fresh']
    evidence = {row['source']: row for row in source_evidence}
    require(len(source_evidence) == len(evidence) == 64 and sorted(evidence) == SOURCE_IDS, 'Complete unique parent evidence IDs')
    records = []
    for source in SOURCE_IDS:
        prefix = 'fresh/' + str(source) + '/'
        receipt = read_json(file(prefix + 'complete.json'))
        prefix_receipt = read_json(file(prefix + 'prefix/complete.json'))
        require(receipt['source'] == source and receipt['role'] == 'fresh' and receipt['complete'] is True and receipt['allocated'] is True, 'Source completion identity')
        require(receipt['futures'] == FUTURE_IDS and receipt['logical_slots'] == 18, 'Source future/slot denominator')
        require(receipt['config_sha256'] == parent['config_sha256'], 'Source configuration identity')
        early = receipt['early_success']
        require(type(early) is bool and early == evidence[source]['early_success'] == prefix_receipt['early_success'], 'Early-success identity')
        with np.load(file(prefix + 'outcomes.npz'), allow_pickle=False) as archive:
            outcomes = archive['success'].copy()
        if early:
            require(outcomes.shape == (18, 8) and outcomes.dtype == np.bool_ and outcomes.all(), 'Early sources retain utility one')
            records.append({'source': source, 'early_success': True, 'outcomes': outcomes.tolist(), 'scores': {name: [0.0] * 18 for name in SCORERS}, 'representatives': [0] * 18})
            continue
        with np.load(file(prefix + 'scores.npz'), allow_pickle=False) as archive:
            scores = {name: archive['scores_' + name].copy() for name in SCORERS}
            require(np.array_equal(scores['native'], np.min(archive['native_q_members'], axis=1)), 'Native score is minimum critic member')
        with np.load(file(prefix + 'executable-bank.npz'), allow_pickle=False) as archive:
            commands = archive['commands'].copy()
            reps = archive['representatives'].copy()
        recovered = independent.check_bank(outcomes, scores, commands, reps)
        choices = read_json(file(prefix + 'choice-lock.json'))
        require(choices['source'] == source and choices['role'] == 'fresh' and choices['futures'] == FUTURE_IDS, 'Choice-lock identity')
        require(choices['logical_slots'] == list(range(18)) and choices['representatives'] == recovered, 'Choice-lock slots/representatives')
        require(receipt['unique_executable_chunks'] == len(set(recovered)) == evidence[source]['unique_commands'], 'Distinct executable count')
        for name in SCORERS:
            selected = min(range(18), key=lambda i: ((-1 if name == 'native' else 1) * float(scores[name][i]), i))
            require(choices['choices'][name] == selected == evidence[source]['choices'][name], 'Parent full-bank choice: ' + name)
        require(choices['choices']['nominal'] == 0, 'Parent nominal choice')
        records.append({'source': source, 'early_success': False, 'outcomes': outcomes.tolist(), 'scores': {name: values.tolist() for name, values in scores.items()}, 'representatives': recovered})
    return records, authenticated, parent


def validate_metadata(result, protocol, parent_sha256, early_count):
    root = Path(__file__).resolve().parents[1]
    independent.compare(result, {
        'protocol_sha256': PROTOCOL_SHA256, 'parent_audit_sha256': parent_sha256,
        'bootstrap': protocol['bootstrap'], 'exploratory': False,
        'prior_results_seen': False, 'prior_pilot_results_seen': True,
        'analysis_role': 'prespecified_secondary_replication',
        'new_simulator_trials': 0, 'training': False, 'original_primary_unchanged': True,
        'full18_parent_reproduction_passed': True, 'early_successes': early_count,
        'script_sha256': sha256(root / 'scripts/analyze_candidate_set_size_fresh64.py'),
        'analysis_core_sha256': sha256(root / 'scripts/analyze_candidate_set_size.py'),
        'validation_dependency_sha256': sha256(root / 'scripts/audit_policy_refinement.py'),
    })


def audit(run, parent_audit, parent_audit_sha256, protocol_path, results_path, report=None):
    protocol = validate_protocol(protocol_path)
    records, input_hashes, parent = load_authenticated(run, parent_audit, parent_audit_sha256, protocol)
    result = read_json(results_path)
    validate_metadata(result, protocol, parent_audit_sha256, sum(row['early_success'] for row in records))
    draws = np.random.default_rng(2026120701).integers(0, 64, size=(10000, 64)).tolist()
    expected = independent.recompute(records, draws)
    independent.validate_result(result, expected, SOURCE_IDS)
    producer_inputs = {name: value for name, value in input_hashes.items() if name.startswith('fresh/') and '/prefix/' not in name}
    require(result['input_hashes'] == producer_inputs, 'Exact producer authenticated input inventory')
    require(result['parent_provenance_hashes'] == {name: value for name, value in input_hashes.items() if '/prefix/' not in name}, 'Exact producer parent provenance inventory')
    parent_methods = parent['statistics']['fresh']['banks']['union']['methods']
    for method in independent.METHODS:
        independent.compare(expected['sizes']['18']['methods'][method]['success']['source_values'], parent_methods[method]['success']['source_values'], 'Full-bank parent reproduction: ' + method)
    require(sha256(parent_audit) == parent_audit_sha256, 'Parent audit changed during verification')
    for name, value in input_hashes.items():
        require(sha256(Path(run) / name) == value, 'Raw input changed during audit: ' + name)
    receipt = {
        'schema': 'dml-candidate-set-size-fresh64-independent-audit-v1', 'passed': True,
        'verified_at_utc': datetime.now(timezone.utc).isoformat(),
        'protocol_sha256': PROTOCOL_SHA256, 'parent_audit_sha256': parent_audit_sha256,
        'results_sha256': sha256(results_path), 'verifier_sha256': sha256(__file__),
        'independent_core_sha256': sha256(independent.__file__),
        'authenticated_input_hashes': input_hashes, 'sources': 64,
        'source_ids': SOURCE_IDS, 'future_ids': FUTURE_IDS,
        'early_successes': sum(row['early_success'] for row in records),
        'analysis_role': 'prespecified_secondary_replication',
        'checks': {'all64_complete_and_disjoint_from_training': True, 'explicit_parent_hash_and_passed_audit': True,
                   'raw_identity_and_exact_deduplication': True, 'all24_paths_and_global_ties': True,
                   'opposite_half_selection': True, 'source_denominators_and_bootstrap': True,
                   'paired_contrasts_and_rescues_losses': True, 'full18_parent_reproduction': True},
        'new_simulator_trials': 0, 'training': False,
    }
    if report is not None:
        path = Path(report)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('x') as stream:
            json.dump(receipt, stream, indent=2, allow_nan=False)
            stream.write('\n')
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('run', 'parent-audit', 'protocol', 'results', 'report'):
        parser.add_argument('--' + key, type=Path, required=True)
    parser.add_argument('--parent-audit-sha256', required=True)
    args = parser.parse_args()
    result = audit(args.run, args.parent_audit, args.parent_audit_sha256, args.protocol, args.results, args.report)
    print(json.dumps({'passed': result['passed'], 'sources': result['sources'], 'report': str(args.report)}))


if __name__ == '__main__':
    main()
