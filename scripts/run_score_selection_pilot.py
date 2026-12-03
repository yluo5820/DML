#!/usr/bin/env python3
"""Prospective frozen-score selection on the unchanged geometric correction map."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

import numpy as np

import run_mechanism_pilot as base
from dml_pilot.mechanism_actions import audit_correction, geometric_probe


def validate_protocol(config):
    assert config['schema'] == 'dml-score-selection-pilot-v1'
    assert config['source_step'] == 40 and config['deadline'] == 400
    assert config['preflight_seeds'] == [27100, 27101]
    assert config['pilot_seeds'] == list(range(27110, 27118))
    assert config['candidate_order'] == ['nominal', 'minus_full', 'minus_half', 'plus_half', 'plus_full']
    assert config['probe_axis'] == 0 and config['correction_limits_m'] == [.01, .01, .01]
    assert config['evaluation_streams'] == list(range(100, 108))
    assert config['preflight_future_streams'] == [200, 201]
    assert config['discovery_streams'] == []
    assert config['rng_root'] == 2026102902
    assert config['max_terminal_executions'] == {'preflight': 8, 'pilot': 192}


def uniform_schedule(config, source):
    rows = []
    ids = config['candidate_order']
    for stream in config['evaluation_streams']:
        seed = base.seed_for(config, 'selector-uniform', source, stream, config['source_step'])
        index = random.Random(seed).randrange(len(ids))
        rows.append({'stream': stream, 'selector_seed': seed, 'index': index, 'candidate_id': ids[index]})
    return rows


def make_choice(config, source, values, hashes):
    values = np.asarray(values, dtype=float)
    assert values.shape == (len(config['candidate_order']),) and np.isfinite(values).all()
    index = int(np.argmax(values))
    return {'schema': 'dml-score-selection-choice-v1', 'seed': source,
            'candidate_order': config['candidate_order'], 'selected_index': index,
            'selected_id': config['candidate_order'][index],
            'negative_mean_failure_logit': values.tolist(),
            'uniform_schedule': uniform_schedule(config, source),
            'nominal_first_ties': True, 'locked_before_evaluation': True,
            'input_sha256': hashes}


def execution_plan(choice):
    """One saved continuation for each unique candidate/stream, reused by arms."""
    for row in choice['uniform_schedule']:
        yield row['stream'], sorted({0, choice['selected_index'], row['index']})


def read_events(folder):
    path = folder / 'events.jsonl'
    if not path.exists():
        return []
    raw = path.read_text()
    assert not raw or raw.endswith('\n'), 'Incomplete event record; preserve it for explicit recovery'
    rows = [json.loads(line) for line in raw.splitlines()]
    assert [r['sequence'] for r in rows] == list(range(len(rows))), 'Event sequence changed'
    return rows


def append_event(folder, event, **fields):
    rows = read_events(folder)
    record = {'sequence': len(rows), 'event': event, 'created_unix': time.time(), **fields}
    with (folder / 'events.jsonl').open('a') as handle:
        handle.write(json.dumps(record, sort_keys=True, allow_nan=False) + '\n')
        handle.flush()
        os.fsync(handle.fileno())
    return record


def freeze_choice(folder, choice):
    path = folder / 'choice.json'
    if path.exists():
        assert base.read(path) == choice, 'Frozen prospective choice changed'
    else:
        assert not list(folder.glob('attempt-*.json')) and not list(folder.glob('evaluation-*')), 'Executions predate choice'
        assert not read_events(folder), 'Events predate missing choice'
        base.atomic_json(path, choice)
    digest = base.sha(path)
    events = read_events(folder)
    if not events:
        assert not list(folder.glob('attempt-*.json')) and not list(folder.glob('evaluation-*')), 'Executions predate selection event'
        append_event(folder, 'selection_locked', choice_sha256=digest)
    else:
        assert events[0]['event'] == 'selection_locked' and events[0]['choice_sha256'] == digest
        assert all(e['choice_sha256'] == digest for e in events)
        assert all(e['event'] == 'evaluation_complete' for e in events[1:])
        names = [e['name'] for e in events[1:]]
        assert len(names) == len(set(names)), 'Duplicate execution event'
        for event in events[1:]:
            assert base.sha(folder / (event['name'] + '.json')) == event['metadata_sha256']
            assert base.sha(folder / (event['name'] + '.npz')) == event['trace_sha256']
    return digest


def record_evaluation(folder, name, choice_hash, record):
    assert base.sha(folder / 'choice.json') == choice_hash, 'Choice changed during evaluation'
    matches = [e for e in read_events(folder) if e.get('name') == name]
    fields = {'choice_sha256': choice_hash, 'name': name,
              'metadata_sha256': base.sha(folder / (name + '.json')),
              'trace_sha256': record['trace_sha256']}
    if matches:
        assert len(matches) == 1 and all(matches[0][k] == v for k, v in fields.items())
    else:
        append_event(folder, 'evaluation_complete', **fields)


@contextmanager
def bounded_executions(folder, cap):
    """Keep retries inside each source's share of the execution ceiling."""
    original = base.execute_and_save

    def limited(*args, **kwargs):
        assert len(list(folder.glob('attempt-*.json'))) < cap, 'Source execution-attempt ceiling reached'
        return original(*args, **kwargs)

    base.execute_and_save = limited
    try:
        yield
    finally:
        base.execute_and_save = original


def verify_complete(folder, config):
    result, source = base.read(folder / 'complete.json'), base.read(folder / 'source.json')
    assert result['seed'] == source['seed'] and result['eligible'] == source['eligible']
    assert result['phase'] == 'pilot'
    if not result['eligible']:
        assert not list(folder.glob('attempt-*.json'))
        return
    for name, digest in source['files'].items():
        assert base.sha(folder / name) == digest
    manifest = base.read(folder / 'candidate_manifest.json')
    assert manifest['ids'] == config['candidate_order']
    assert manifest['sha256'] == base.sha(folder / 'candidate_inputs.npz')
    hashes = {name: base.sha(folder / name) for name in ['source.json', 'candidate_inputs.npz', 'candidate_manifest.json']}
    expected_choice = make_choice(config, source['seed'], manifest['scores']['negative_mean_failure_logit'], hashes)
    assert result['choice'] == expected_choice and result['score_diagnostic'] == manifest['scores']
    choice_hash = freeze_choice(folder, expected_choice)
    evaluations, expected_names = [], []
    for schedule in expected_choice['uniform_schedule']:
        stream = schedule['stream']
        arms = {'nominal': 0, 'score': expected_choice['selected_index'], 'uniform': schedule['index']}
        row = {'stream': stream}
        for index in sorted(set(arms.values())):
            name = f'evaluation-{stream}-{config["candidate_order"][index]}'
            expected_names.append(name)
            record = base.existing_run(folder, name)
            assert record is not None and record['stream'] == stream
            events = [e for e in read_events(folder) if e.get('name') == name]
            assert len(events) == 1 and events[0]['choice_sha256'] == choice_hash
        for arm, index in arms.items():
            cid = config['candidate_order'][index]
            row[arm] = {'candidate_id': cid, 'success': base.read(folder / f'evaluation-{stream}-{cid}.json')['success']}
        evaluations.append(row)
    assert result['evaluation'] == evaluations
    assert {p.stem for p in folder.glob('evaluation-*.json')} == set(expected_names)
    assert {e['name'] for e in read_events(folder)[1:]} == set(expected_names)
    assert len(list(folder.glob('attempt-*.json'))) <= 24


def worker(output, phase, source):
    base.verify_inputs(output)
    config = base.read(output / 'protocol.json')
    validate_protocol(config)
    assert source in config[phase + '_seeds']
    folder = output / phase / f'episode-{source}'
    folder.mkdir(parents=True, exist_ok=True)
    if phase == 'preflight':
        with bounded_executions(folder, 4):
            base.worker(output, phase, source)
        return
    assert (output / 'preflight_passed.json').exists(), 'Execution-check gate not passed'
    if (folder / 'complete.json').exists():
        verify_complete(folder, config)
        return
    backend = base.make_backend(config)
    try:
        snapshot, data = base.source_state(backend, config, source, folder)
        if snapshot is None:
            base.atomic_json(folder / 'complete.json', {'eligible': False, 'seed': source, 'phase': phase})
            return
        with np.load(folder / 'source_inputs.npz', allow_pickle=False) as arrays:
            full, nominal, features = arrays['full'], arrays['nominal'], arrays['x']
        bank = geometric_probe(full, config['probe_axis'], config['correction_limits_m'])
        assert [r['candidate_id'] for r in bank] == config['candidate_order']
        from dml_pilot.diffusion_backend import to_sim_actions
        assert np.array_equal(to_sim_actions(bank[0]['full_prediction'][1:9]), nominal)
        scores = base.score_probe(config, features, bank)
        manifest_path = folder / 'candidate_manifest.json'
        audits = [audit_correction(full, r['full_prediction'], r['z'], config['correction_limits_m']) for r in bank]
        if not manifest_path.exists():
            assert not (folder / 'choice.json').exists() and not list(folder.glob('attempt-*.json'))
            np.savez_compressed(folder / 'candidate_inputs.npz', full=np.asarray([r['full_prediction'] for r in bank]), z=np.asarray([r['z'] for r in bank]))
            base.atomic_json(manifest_path, {'ids': config['candidate_order'], 'sha256': base.sha(folder / 'candidate_inputs.npz'),
                                           'scores': scores, 'audits': audits, 'score_role': 'prospective_selection'})
        manifest = base.read(manifest_path)
        assert manifest['scores'] == scores and manifest['ids'] == config['candidate_order']
        assert manifest['sha256'] == base.sha(folder / 'candidate_inputs.npz')
        with np.load(folder / 'candidate_inputs.npz', allow_pickle=False) as arrays:
            assert np.array_equal(arrays['full'], np.asarray([r['full_prediction'] for r in bank]))
            assert np.array_equal(arrays['z'], np.asarray([r['z'] for r in bank]))
        hashes = {name: base.sha(folder / name) for name in ['source.json', 'candidate_inputs.npz', 'candidate_manifest.json']}
        choice = make_choice(config, source, scores['negative_mean_failure_logit'], hashes)
        choice_hash = freeze_choice(folder, choice)
        evaluated = []
        with bounded_executions(folder, 24):
            for schedule in choice['uniform_schedule']:
                stream = schedule['stream']
                arms = {'nominal': 0, 'score': choice['selected_index'], 'uniform': schedule['index']}
                records = {}
                for index in sorted(set(arms.values())):
                    assert base.sha(folder / 'choice.json') == choice_hash
                    row = bank[index]
                    name = f'evaluation-{stream}-{row["candidate_id"]}'
                    rec = base.run_once(backend, snapshot, config, source, to_sim_actions(row['full_prediction'][1:9]), folder, name, stream)
                    record_evaluation(folder, name, choice_hash, rec)
                    records[index] = rec
                evaluated.append({'stream': stream, **{arm: {'candidate_id': bank[index]['candidate_id'], 'success': records[index]['success']} for arm, index in arms.items()}})
                base.atomic_json(folder / 'status.json', {'phase': 'evaluation', 'completed_stream': stream})
        base.verify_inputs(output)
        base.atomic_json(folder / 'complete.json', {'eligible': True, 'seed': source, 'phase': phase,
                                                  'choice': choice, 'score_diagnostic': scores, 'evaluation': evaluated})
        verify_complete(folder, config)
    finally:
        backend.close()


def run_subprocess(output, phase, seed):
    log = output / 'logs' / f'{phase}-{seed}.log'
    with log.open('a') as handle:
        run = subprocess.run([sys.executable, __file__, '--output', str(output), '--phase', phase, '--seed', str(seed)],
                             stdout=handle, stderr=subprocess.STDOUT)
    if run.returncode:
        raise RuntimeError(f'{phase} {seed} failed ({run.returncode}); see {log}')


def workflow(output, protocol, workers):
    assert workers >= 1
    output.mkdir(parents=True, exist_ok=True)
    (output / 'logs').mkdir(exist_ok=True)
    config = base.read(protocol)
    validate_protocol(config)
    if (output / 'inputs.json').exists():
        assert base.read(output / 'protocol.json') == config
        base.verify_inputs(output)
    else:
        base.atomic_json(output / 'protocol.json', config)
        files = [str(protocol), config['collection']['checkpoint'], config['collection']['env_metadata'], *config['score_models']]
        files += [str(p) for pattern in ['src/dml_pilot/*.py', 'scripts/*.py', 'requirements/*.txt'] for p in Path('.').glob(pattern)]
        base.atomic_json(output / 'inputs.json', {'files': {str(Path(p).resolve()): base.sha(p) for p in sorted(set(files))},
                                                'protocol_sha256': base.sha(output / 'protocol.json'), 'created_unix': time.time(),
                                                'git_revision': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()})
    try:
        for phase, ids in [('preflight', config['preflight_seeds']), ('pilot', config['pilot_seeds'])]:
            base.atomic_json(output / 'workflow_status.json', {'state': 'running', 'phase': phase, 'updated_unix': time.time()})
            with ThreadPoolExecutor(max_workers=min(workers, len(ids))) as pool:
                list(pool.map(lambda seed: run_subprocess(output, phase, seed), ids))
            rows = [base.read(output / phase / f'episode-{seed}' / 'complete.json') for seed in ids]
            assert sum(len(list((output / phase / f'episode-{seed}').glob('attempt-*.json'))) for seed in ids) <= config['max_terminal_executions'][phase]
            if phase == 'preflight':
                assert all(r['eligible'] and r['replay']['passed'] for r in rows)
                base.atomic_json(output / 'preflight_passed.json', {'passed': True, 'sources': ids, 'completed_unix': time.time()})
        base.verify_inputs(output)
        base.atomic_json(output / 'workflow_status.json', {'state': 'complete', 'phase': 'pilot', 'updated_unix': time.time()})
    except BaseException as error:
        base.atomic_json(output / 'workflow_status.json', {'state': 'failed', 'error': repr(error), 'updated_unix': time.time()})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', type=Path, default=Path('configs/score_selection_pilot_2026-10-29.json'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--phase', choices=['preflight', 'pilot'])
    parser.add_argument('--seed', type=int)
    args = parser.parse_args()
    if args.phase:
        assert args.seed is not None
        worker(args.output.resolve(), args.phase, args.seed)
    else:
        workflow(args.output.resolve(), args.protocol.resolve(), args.workers)


if __name__ == '__main__':
    main()
