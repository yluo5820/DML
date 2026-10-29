#!/usr/bin/env python3
"""Resumable, bounded collection -> fit -> freeze -> fresh-test workflow."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import numpy as np

from combine_can_shards import combine
from dml_pilot.engine import atomic_json, source_hash


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def expanded(ranges):
    return [seed for start, end in ranges for seed in range(start, end + 1)]


def shard_configs(protocol, role, bounds, gate_hash=None):
    if role not in ('train', 'validation', 'fresh_test'):
        raise ValueError('Unknown collection role')
    if (role == 'fresh_test') != (gate_hash is not None):
        raise ValueError('Only fresh test requires a frozen gate receipt')
    begin, end = bounds
    count, shards = end - begin + 1, protocol['execution']['shards']
    if count <= 0 or count % shards:
        raise ValueError('Episode count must divide evenly into fixed shards')
    configs = []
    for i in range(shards):
        n = count // shards
        config = {**protocol['collection'], 'seed': begin + i * n, 'max_episodes': n,
                  'target_states': n, 'split': f'constructive_critic_{role}'}
        if gate_hash is not None:
            config['selection_receipt_sha256'] = gate_hash
        configs.append(config)
    return configs


def freeze_method(models, data_path, protocol_path, protocol):
    models = Path(models)
    summary, selection = read(models / 'fit_summary.json'), read(models / 'selection.json')
    if summary['status'] != 'complete' or selection['status'] != 'locked':
        raise ValueError('Models and gate must be complete before final collection')
    if sha(models / 'selection.json') != summary['selection_sha256']:
        raise ValueError('Gate receipt changed')
    if summary['input_hashes'] != selection['input_hashes']:
        raise ValueError('Model and gate inputs differ')
    if (summary['input_hashes']['data_npz'] != sha(data_path)
            or summary['input_hashes']['protocol'] != sha(protocol_path)):
        raise ValueError('Training inputs differ from the frozen protocol')
    for role, key in (('train', 'train_ranges'), ('validation', 'validation_ranges')):
        expected = expanded(protocol['data'][key])
        if summary[f'{role}_seeds'] != expected:
            raise ValueError('Training seed roles differ from the protocol')
        with np.load(data_path, allow_pickle=False) as data:
            if data[f'{role}_seeds'].tolist() != expected:
                raise ValueError('Training NPZ seed roles differ')
    files = {name: sha(models / name) for name in ('fit_summary.json', 'selection.json', 'run_identity.json')}
    for row in summary['methods'].values():
        for checkpoint in row['checkpoints']:
            name = checkpoint['path']
            if sha(models / name) != checkpoint['sha256']:
                raise ValueError('Checkpoint changed')
            files[name] = checkpoint['sha256']
    return {'protocol_sha256': sha(protocol_path), 'data_sha256': sha(data_path),
            'model_files_sha256': files, 'selection_sha256': summary['selection_sha256']}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--protocol', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--cached-scores', required=True)
    parser.add_argument('--cached-contexts', required=True)
    parser.add_argument('--workers', type=int, default=None)
    parser.add_argument('--budget-seconds', type=int, default=28800)
    args = parser.parse_args()
    started = time.time()
    protocol_path = Path(args.protocol).resolve()
    protocol = read(protocol_path)
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    lock = (output / 'workflow.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    workers = protocol['execution']['workers'] if args.workers is None else args.workers
    if (workers < 1 or args.budget_seconds <= protocol['execution']['reserve_scoring_seconds']
            or args.budget_seconds > protocol['execution']['wall_budget_seconds']):
        raise ValueError('Invalid worker count or excessive wall budget')
    deadline = started + args.budget_seconds
    collection_deadline = deadline - protocol['execution']['reserve_scoring_seconds']
    for name in ('configs', 'logs', 'receipts'):
        (output / name).mkdir(exist_ok=True)
    sources = [Path('src/dml_pilot') / p.name for p in Path('src/dml_pilot').glob('*.py')]
    sources += [Path('scripts') / name for name in (
        'run_constructive_overnight.py', 'prepare_constructive_data.py', 'evaluate_constructive_critic.py',
        'advantage_critic.py', 'train_advantage_critic.py', 'run_branch_supervision_pilot.py',
        'combine_can_shards.py', 'preflight_simulator.py')]
    identity = {'protocol_sha256': sha(protocol_path), 'source_hash': source_hash(),
                'scripts_and_sources': {str(p): sha(p) for p in sorted(sources)},
                'cached_contexts_sha256': sha(args.cached_contexts),
                'cached_scores_sha256': {role: sha(Path(args.cached_scores) / f'{role}-scores-600/raw_scores.json')
                                         for role in ('validation', 'test')}}
    frozen_path = output / 'workflow_identity.json'
    if frozen_path.exists() and read(frozen_path) != identity:
        raise ValueError('Cannot resume changed code, protocol or cached inputs')
    atomic_json(frozen_path, identity)
    atomic_json(output / 'protocol.json', protocol)
    active = []
    phase = 'setup'

    def status(state, **extra):
        atomic_json(output / 'workflow_status.json', {'status': state, 'phase': phase,
            'started_epoch': started, 'deadline_epoch': deadline, 'elapsed_seconds': time.time() - started,
            'workers': workers, **extra})

    def unchanged():
        if sha(protocol_path) != identity['protocol_sha256']:
            raise ValueError('Protocol changed while running')
        if any(sha(path) != expected for path, expected in identity['scripts_and_sources'].items()):
            raise ValueError('Source changed while running')

    def run(command, name, until):
        unchanged()
        remaining = until - time.time()
        if remaining <= 0:
            raise TimeoutError('Time budget exhausted before ' + name)
        status('running', operation=name)
        with (output / 'logs' / f'{name}.log').open('a') as log:
            process = subprocess.Popen([sys.executable, *map(str, command)], stdout=log, stderr=subprocess.STDOUT)
            active.append(process)
            try:
                code = process.wait(timeout=remaining)
                if code:
                    raise RuntimeError(f'{name} exited {code}; inspect its log')
            finally:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill(); process.wait()
                active.remove(process)

    def collect(role, bounds, gate_hash=None):
        unchanged()
        configs = shard_configs(protocol, role, bounds, gate_hash)
        shard_count = len(configs)
        jobs, paths = [], []
        for i, config in enumerate(configs):
            shard = output / f'{role}-shard-{i:02d}'
            path = output / 'configs' / f'{role}-{i:02d}.json'
            if path.exists() and read(path) != config:
                raise ValueError('Collection configuration changed')
            atomic_json(path, config)
            paths.append(shard)
            jobs.append((path, shard, i))
        pending = list(jobs)
        running = []
        try:
            while pending or running:
                if time.time() >= collection_deadline:
                    raise TimeoutError('Collection time budget exhausted; completed episodes retained')
                while pending and len(running) < workers:
                    cp, shard, i = pending.pop(0)
                    log = (output / 'logs' / f'collect-{role}-{i:02d}.log').open('a')
                    process = subprocess.Popen([sys.executable, '-m', 'dml_pilot', 'collect',
                        '--config', str(cp), '--output', str(shard), '--resume'], stdout=log, stderr=subprocess.STDOUT)
                    active.append(process)
                    running.append((process, log, i))
                for process, log, i in list(running):
                    code = process.poll()
                    if code is not None:
                        log.close(); active.remove(process); running.remove((process, log, i))
                        if code:
                            raise RuntimeError(f'Collector {role}-{i} exited {code}')
                status('running', role=role, queued_shards=len(pending), active_shards=len(running),
                       completed_shards=shard_count - len(pending) - len(running))
                if running:
                    time.sleep(5)
        finally:
            for process, log, _ in running:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill(); process.wait()
                if process in active:
                    active.remove(process)
                log.close()
        cohort = output / role
        if not cohort.exists():
            combine(paths, cohort)
        else:
            composition = read(cohort / 'manifest.json')['composition']
            if [r['manifest_sha256'] for r in composition] != [sha(p / 'manifest.json') for p in paths]:
                raise ValueError('Completed cohort sources changed')
        return cohort

    def interrupted(signum, _frame):
        raise InterruptedError(f'Received signal {signum}')

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    try:
        phase = 'engineering_preflight'
        run(['scripts/preflight_simulator.py', '--output', output / 'receipts/preflight.json'], 'preflight', collection_deadline)
        phase = 'collect_training'
        train_cohort = collect('train', protocol['data']['new_train_range'])
        phase = 'collect_validation'
        validation_cohort = collect('validation', protocol['data']['new_validation_range'])
        phase = 'prepare_and_train'
        data_path = output / 'development.npz'
        run(['scripts/prepare_constructive_data.py', '--protocol', protocol_path,
             '--cached-scores', args.cached_scores, '--cached-contexts', args.cached_contexts,
             '--new-train', train_cohort, '--new-validation', validation_cohort,
             '--output', data_path], 'prepare', collection_deadline)
        models = output / 'models'
        if not (models / 'fit_summary.json').exists():
            if models.exists() and any(models.iterdir()):
                raise RuntimeError('Incomplete critic fitting: preserve files and explicitly choose a new fit output')
            run(['scripts/train_advantage_critic.py', '--data', data_path, '--protocol', protocol_path,
                 '--output', models], 'train', collection_deadline)
        method = freeze_method(models, data_path, protocol_path, protocol)
        frozen_method = output / 'frozen_method.json'
        if frozen_method.exists() and read(frozen_method) != method:
            raise ValueError('Frozen method changed')
        atomic_json(frozen_method, method)
        phase = 'collect_fresh_test'
        cohort = collect('fresh_test', protocol['data']['test_range'], method['selection_sha256'])
        if freeze_method(models, data_path, protocol_path, protocol) != method:
            raise ValueError('Method changed during final collection')
        phase = 'score_and_report'
        run(['scripts/evaluate_constructive_critic.py', '--protocol', protocol_path,
             '--cohort', cohort, '--models', models, '--output', output / 'evaluation'],
            'evaluate', min(deadline - 30, time.time() + protocol['execution']['maximum_scoring_seconds']))
        phase = 'complete'
        status('complete', result=str(output / 'evaluation/result.json'))
    except BaseException as error:
        status('incomplete' if isinstance(error, (TimeoutError, InterruptedError, subprocess.TimeoutExpired)) else 'failed',
               error=f'{type(error).__name__}: {error}')
        raise
    finally:
        for process in active:
            if process.poll() is None:
                process.terminate()


if __name__ == '__main__':
    main()
