"""Adversarial fresh64 provenance and independent-statistics checks."""
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest

import audit_candidate_set_size_fresh64 as audit

PROTOCOL = Path(__file__).resolve().parents[1] / 'reports/candidate-set-size-fresh64-2026-12-07/protocol.json'


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True))


@pytest.fixture
def raw64(tmp_path):
    """Complete fake bank with one eligible source and 63 retained early successes."""
    run = tmp_path / 'run'
    parent_path = tmp_path / 'parent.json'
    config_hash = 'a' * 64
    config = {
        'schema': 'dml-relative-refinement-v1', 'sources': {'fresh': audit.SOURCE_IDS, 'dev': []},
        'futures': {'fresh': audit.FUTURE_IDS}, 'logical_slots': 18,
        'relative_model_manifest_sha256': audit.MODEL_MANIFEST,
        'relative_scorer_training': {'development_source_ids': audit.EXCLUDED_IDS, 'evaluation_source_ids': audit.SOURCE_IDS},
        'primary': 'relative_minus_nominal',
    }
    write_json(run / 'protocol.json', config)
    write_json(run / 'run-lock.json', {'config_sha256': config_hash, 'dml_revision': audit.REVISION})
    write_json(run / 'collection-complete.json', {'collection_complete': True, 'all_allocated_ids': {'fresh': audit.SOURCE_IDS, 'dev': []}})
    evidence = []
    for source in audit.SOURCE_IDS:
        folder = run / 'fresh' / str(source)
        early = source != audit.SOURCE_IDS[0]
        complete = {'source': source, 'role': 'fresh', 'complete': True, 'allocated': True,
                    'futures': audit.FUTURE_IDS, 'logical_slots': 18,
                    'config_sha256': config_hash, 'early_success': early,
                    'unique_executable_chunks': 1 if early else 18}
        write_json(folder / 'complete.json', complete)
        write_json(folder / 'prefix/complete.json', {'early_success': early})
        outcomes = np.ones((18, 8), bool)
        if not early:
            outcomes[:] = False
            outcomes[17, :] = True
            commands = np.zeros((18, 6, 7), np.float32)
            commands[:, 0, 0] = np.arange(18)
            reps = np.arange(18)
            scores = np.arange(18, dtype=np.float32)
            np.savez(folder / 'executable-bank.npz', commands=commands, representatives=reps)
            np.savez(folder / 'scores.npz', scores_native=scores, scores_foresight=scores,
                     scores_fierce=-scores, native_q_members=np.column_stack([scores, scores + 1]))
            choice = {'nominal': 0, 'native': 17, 'foresight': 0, 'fierce': 17}
            write_json(folder / 'choice-lock.json', {'source': source, 'role': 'fresh', 'futures': audit.FUTURE_IDS,
                       'logical_slots': list(range(18)), 'representatives': reps.tolist(), 'choices': choice})
        else:
            choice = {name: 0 for name in ('nominal', *audit.SCORERS)}
        np.savez(folder / 'outcomes.npz', success=outcomes)
        evidence.append({'source': source, 'early_success': early, 'unique_commands': complete['unique_executable_chunks'], 'choices': choice})
    parent = {'passed': True, 'scientific_verification_complete': True,
              'allocated_sources': {'fresh': audit.SOURCE_IDS, 'dev': []},
              'paired_futures': {'fresh': audit.FUTURE_IDS}, 'config_sha256': config_hash,
              'source_evidence': {'fresh': evidence},
              'raw_inventory': {p.relative_to(run).as_posix(): audit.sha256(p) for p in run.rglob('*') if p.is_file()}}
    write_json(parent_path, parent)
    return run, parent_path, audit.sha256(parent_path), audit.validate_protocol(PROTOCOL)


def load(fixture):
    return audit.load_authenticated(*fixture)


def test_protocol_is_frozen_and_not_old_cohort(tmp_path):
    protocol = audit.validate_protocol(PROTOCOL)
    assert len(protocol['source_ids']) == 64
    assert set(protocol['source_ids']).isdisjoint(protocol['excluded_development_ids'])
    protocol['source_ids'] = protocol['source_ids'][:32]
    path = tmp_path / 'changed.json'
    write_json(path, protocol)
    with pytest.raises(ValueError, match='SHA256'):
        audit.validate_protocol(path)


def test_complete64_authentication_retains_early_successes(raw64):
    records, hashes, _ = load(raw64)
    assert len(records) == 64 and sum(r['early_success'] for r in records) == 63
    assert len(hashes) == 198  # 3 global + 64*(receipt,prefix,outcomes) +3 eligible extras.
    assert all(r['outcomes'] == [[True] * 8] * 18 for r in records[1:])
    assert all(r['representatives'] == [0] * 18 for r in records[1:])
    # Eligible neutral need not be the nominal command on a new cohort.
    assert records[0]['representatives'][1] == 1


@pytest.mark.parametrize('mutation', ['missing_source', 'extra_source', 'raw_bytes', 'parent_hash', 'parent_failed', 'training_overlap', 'duplicate_evidence', 'wrong_parent_revision', 'wrong_model'])
def test_authentication_rejects_corruptions(raw64, mutation):
    run, parent_path, digest, protocol = raw64
    parent = audit.read_json(parent_path)
    if mutation == 'missing_source':
        (run / 'fresh' / '69263').rename(run / 'removed-source')
    elif mutation == 'extra_source':
        (run / 'fresh' / '69999').mkdir()
    elif mutation == 'raw_bytes':
        path = run / 'fresh/69200/complete.json'
        path.write_text(path.read_text() + ' ')
    elif mutation == 'parent_hash':
        digest = '0' * 64
    elif mutation == 'parent_failed':
        parent['scientific_verification_complete'] = False
    elif mutation == 'duplicate_evidence':
        parent['source_evidence']['fresh'].append(parent['source_evidence']['fresh'][0])
    else:
        key = 'run-lock.json' if mutation == 'wrong_parent_revision' else 'protocol.json'
        path = run / key
        value = audit.read_json(path)
        if mutation == 'training_overlap':
            value['relative_scorer_training']['development_source_ids'][0] = 69200
        elif mutation == 'wrong_parent_revision':
            value['dml_revision'] = 'b' * 40
        else:
            value['relative_model_manifest_sha256'] = 'b' * 64
        write_json(path, value)
        parent['raw_inventory'][key] = audit.sha256(path)
    if mutation not in ('missing_source', 'extra_source', 'raw_bytes', 'parent_hash'):
        write_json(parent_path, parent)
        digest = audit.sha256(parent_path)
    with pytest.raises(ValueError):
        audit.load_authenticated(run, parent_path, digest, protocol)


@pytest.fixture
def numeric64(raw64):
    records, _, _ = load(raw64)
    draws = [list(range(64)), [0] * 64, [63] * 64]
    expected = audit.independent.recompute(records, draws)
    actual = {**deepcopy(expected), 'schema': 'dml-candidate-set-size-v1',
              'source_ids': audit.SOURCE_IDS, 'sources': 64, 'futures': 8}
    return actual, expected, records, draws


def test_actual64_denominator_and_independent_producer_agreement(numeric64):
    # The auditor itself never imports the producer. This cross-check only does.
    import analyze_candidate_set_size as producer
    actual, expected, records, draws = numeric64
    audit.independent.validate_result(actual, expected, audit.SOURCE_IDS)
    assert actual['sizes']['18']['methods']['nominal']['success']['mean'] == 63 / 64
    assert actual['sizes']['18']['methods']['native']['success']['mean'] == 1
    rows = [{'source': r['source'], 'early': r['early_success'], 'y': np.array(r['outcomes'], bool),
             'scores': {name: np.array(values) for name, values in r['scores'].items()},
             'reps': np.array(r['representatives'])} for r in records]
    produced = producer.analyze(rows, draws=17)
    independent_draws = np.random.default_rng(producer.SEED).integers(0, 64, (17, 64)).tolist()
    independently = audit.independent.recompute(records, independent_draws)
    audit.independent.compare(produced, independently)


@pytest.mark.parametrize('mutation', ['32denominator', '512states', 'numeric_mean', 'uniform_denominator', 'subset', 'early_exclusion'])
def test_numeric_and_sampling_unit_corruption_rejected(numeric64, mutation):
    actual, expected, _, _ = numeric64
    if mutation == '32denominator':
        actual['sources'] = 32
    elif mutation == '512states':
        actual['sources'] = 512
    elif mutation == 'numeric_mean':
        actual['sizes']['18']['methods']['native']['success']['mean'] -= .01
    elif mutation == 'uniform_denominator':
        actual['sizes']['6']['methods']['uniform_expected']['success']['source_denominator'] //= 6
    elif mutation == 'subset':
        actual['source_records'][0]['sizes']['6']['subsets'][0]['slots'][2] = 4
    else:
        actual['source_records'].pop()
    with pytest.raises(ValueError):
        audit.independent.validate_result(actual, expected, audit.SOURCE_IDS)


def test_complete_producer_to_independent_audit_roundtrip(raw64, tmp_path):
    import os
    import subprocess
    import sys
    run, parent_path, _, protocol = raw64
    records, _, parent = load(raw64)
    methods = {name: {'success': {'source_values': []}} for name in audit.independent.METHODS}
    for row in records:
        values = audit.independent.evaluate_source(row, list(range(18)))['success']
        for name in methods:
            methods[name]['success']['source_values'].append(values[name])
    parent['statistics'] = {'fresh': {'banks': {'union': {'methods': methods}}}}
    write_json(parent_path, parent)
    digest = audit.sha256(parent_path)
    root = Path(__file__).resolve().parents[1]
    output = tmp_path / 'produced'
    command = [sys.executable, str(root / 'scripts/analyze_candidate_set_size_fresh64.py'),
               '--run', str(run), '--audit', str(parent_path), '--parent-audit-sha256', digest,
               '--protocol', str(PROTOCOL), '--output', str(output)]
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', PYTHONPATH=str(root / 'src') + ':' + str(root / 'scripts'))
    process = subprocess.run(command, cwd=root, env=env, capture_output=True, text=True)
    assert process.returncode == 0, process.stderr
    report = tmp_path / 'verified.json'
    receipt = audit.audit(run, parent_path, digest, PROTOCOL, output / 'results.json', report)
    assert receipt['passed'] and receipt['sources'] == 64 and receipt['early_successes'] == 63
    assert receipt['parent_audit_sha256'] == digest
    result = audit.read_json(output / 'results.json')
    assert result['sizes']['18']['methods']['nominal']['success']['mean'] == 63 / 64
    assert result['sizes']['18']['methods']['native']['success']['mean'] == 1
    assert not list(output.glob('*.png')), 'Unverified producer must not publish a figure'
