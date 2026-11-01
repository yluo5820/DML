"""Bounded, resumable collection and matched adaptation for the paired pilot."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

import run_mechanism_pilot as base
from run_score_selection_pilot import bounded_executions
import paired_supervision as learning
from dml_pilot.engine import compare_replays
from dml_pilot.mechanism_actions import geometric_probe, audit_correction


def validate(config):
    assert config['schema'] == 'dml-paired-supervision-v1'
    assert config['source_step'] == 40 and config['deadline'] == 400
    assert config['candidate_order'] == ['nominal', 'minus_full', 'minus_half', 'plus_half', 'plus_full']
    assert config['probe_axis'] == 0 and config['correction_limits_m'] == [.01, .01, .01]
    assert config['evaluation_streams'] == list(range(100, 108))
    allocations = [config[p + '_seeds'] for p in ('preflight', 'train', 'selection', 'test')]
    flat = sum(allocations, [])
    assert len(set(flat)) == len(flat) and list(map(len, allocations)) == [2, 128, 32, 64]
    assert config['training']['seeds'] == [11, 22, 33] and len(config['score_models']) == 3
    assert config['max_attempts_per_source'] == 48
    assert 224 * 48 + 8 + config['local_engineering_executions'] <= config['max_terminal_executions'] == 11000
    assert config['training']['difference_weight'] == 1


def initialize(output, protocol):
    config = base.read(protocol); validate(config)
    output.mkdir(parents=True, exist_ok=True); (output / 'logs').mkdir(exist_ok=True)
    if (output / 'inputs.json').exists():
        assert base.read(output / 'protocol.json') == config
        base.verify_inputs(output)
        return config
    assert not any((output / p).exists() for p in ('preflight', 'train', 'selection', 'test'))
    base.atomic_json(output / 'protocol.json', config)
    files = [str(protocol), config['collection']['checkpoint'], config['collection']['env_metadata'], *config['score_models']]
    files += [str(p) for pattern in ['src/dml_pilot/*.py', 'scripts/*.py', 'requirements/*.txt', 'cluster/*.sh']
              for p in Path('.').glob(pattern)]
    base.atomic_json(output / 'inputs.json', {'files': {str(Path(p).resolve()): base.sha(p) for p in sorted(set(files))},
                                            'protocol_sha256': base.sha(output / 'protocol.json'),
                                            'created_unix': time.time(),
                                            'git_revision': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()})
    return config


def freeze(path, payload):
    if path.exists():
        record = base.read(path)
        assert record['payload'] == payload, 'Pre-action choice or inputs changed'
    else:
        assert not list(path.parent.glob('attempt-*.json')), 'An execution predates missing choices'
        record = {'locked_unix': time.time(), 'payload': payload}
        base.atomic_json(path, record)
    return base.sha(path)


def trace(folder, name):
    with np.load(folder / f'{name}.npz', allow_pickle=False) as arrays:
        return {**base.read(folder / f'{name}.json'), **{k: arrays[k] for k in arrays.files}}


@contextmanager
def compact_trajectories(keep_full):
    """Retain every observation/action; full simulator traces on order-check sources."""
    original = base.save_run
    def save(folder, name, result, stream):
        if keep_full:
            return original(folder, name, result, stream)
        target = folder / f'{name}.npz'; temporary = target.with_suffix('.npz.tmp')
        with temporary.open('wb') as handle:
            np.savez_compressed(handle, observations=result['observations'], actions=result['actions'])
        temporary.replace(target)
        metadata = {k: v for k, v in result.items() if k not in ('observations', 'actions', 'trace')}
        metadata.update(stream=stream, trace_file=target.name, trace_sha256=base.sha(target),
                        retention='all observations and actions; simulator state trace digest only',
                        simulator_trace_shape=list(result['trace'].shape),
                        simulator_trace_sha256=hashlib.sha256(result['trace'].tobytes()).hexdigest())
        base.atomic_json(folder / f'{name}.json', metadata)
        return metadata
    base.save_run = save
    try: yield
    finally: base.save_run = original


@contextmanager
def execution_journal(folder, choice_hash):
    original = base.execute_and_save
    def execute(backend, config, source, action, destination, name, stream):
        assert base.sha(folder / 'choices.json') == choice_hash
        record = {'name': name, 'stream': stream, 'started_unix': time.time(), 'choices_sha256': choice_hash}
        with (folder / 'execution-events.jsonl').open('a') as handle:
            handle.write(json.dumps(record, sort_keys=True) + '\n'); handle.flush(); os.fsync(handle.fileno())
        return original(backend, config, source, action, destination, name, stream)
    base.execute_and_save = execute
    try: yield
    finally: base.execute_and_save = original


def verify_complete(folder, config):
    row = base.read(folder / 'complete.json')
    assert row['seed'] in config[row['phase'] + '_seeds']
    for name, digest in row['files'].items():
        assert base.sha(folder / name) == digest, f'Changed source output: {folder / name}'
    if not row['eligible']:
        assert row['terminal_success'] is True
        assert not list(folder.glob('attempt-*.json'))
        return
    choice = base.read(folder / 'choices.json')
    events = [json.loads(line) for line in (folder / 'execution-events.jsonl').read_text().splitlines()]
    assert len(events) == len(list(folder.glob('attempt-*.json')))
    assert all(e['started_unix'] >= choice['locked_unix'] and
               e['choices_sha256'] == base.sha(folder / 'choices.json') for e in events)
    for path in folder.glob('attempt-*.json'):
        attempt = base.read(path)
        timestamp = attempt.get('started_unix', attempt.get('completed_unix'))
        assert timestamp >= choice['locked_unix'], 'Execution before choice freeze'
    assert len(list(folder.glob('attempt-*.json'))) <= config['max_attempts_per_source']
    with np.load(folder / 'source_inputs.npz', allow_pickle=False) as data:
        features, full, nominal = data['x'], data['full'], data['nominal']
    bank = geometric_probe(full, config['probe_axis'], config['correction_limits_m'])
    from dml_pilot.diffusion_backend import to_sim_actions
    with np.load(folder / 'bank_inputs.npz', allow_pickle=False) as data:
        assert np.array_equal(data['x'], learning.bank_features(features, np.asarray([r['full_prediction'] for r in bank])))
        assert np.array_equal(data['full'], np.asarray([r['full_prediction'] for r in bank]))
    assert np.array_equal(nominal, to_sim_actions(bank[0]['full_prediction'][1:9]))
    expected, ys = set(), []
    for candidate in bank:
        cid = candidate['candidate_id']; actions = to_sim_actions(candidate['full_prediction'][1:9]); values = []
        for stream in config['evaluation_streams']:
            name = f'branch-{stream}-{cid}'; expected.add(name)
            rec = base.existing_run(folder, name)
            assert rec is not None and rec['stream'] == stream and rec['maximum_controller_position_error'] <= 1e-12
            assert rec['elapsed_steps'] <= config['deadline'] - config['source_step']
            with np.load(folder / rec['trace_file'], allow_pickle=False) as data:
                length = min(8, len(data['actions']))
                assert np.array_equal(data['actions'][:length], actions[:length])
            for query in rec['queries']:
                assert query['seed'] == base.seed_for(config, 'policy-torch', row['seed'], stream, query['step'])
            values.append(float(rec['success']))
        ys.append(values)
    assert {p.stem for p in folder.glob('branch-*.json')} == expected
    assert ys == row['outcomes']
    if row['seed'] in config['order_check_seeds']:
        for cid in reversed(config['candidate_order']):
            check = compare_replays(trace(folder, f'branch-100-{cid}'), trace(folder, f'reversed-100-{cid}'), 0.)
            assert check['passed'], check


def worker(output, phase, seed, *, validator=None, scorer=None):
    torch.set_num_threads(1)
    config = base.read(output / 'protocol.json'); (validator or validate)(config); base.verify_inputs(output)
    assert seed in config[phase + '_seeds']
    folder = output / phase / f'episode-{seed}'; folder.mkdir(parents=True, exist_ok=True)
    if phase == 'preflight':
        with bounded_executions(folder, 4): base.worker(output, phase, seed)
        return
    assert (output / 'preflight_passed.json').exists()
    if phase == 'test': learning.verify_frozen(output)
    if (folder / 'complete.json').exists():
        verify_complete(folder, config); return
    backend = base.make_backend(config)
    try:
        snapshot, source = base.source_state(backend, config, seed, folder)
        if snapshot is None:
            # Reconstruct the early terminal state if resuming after source.json.
            backend.reset(seed)
            _, _, early = base.advance_source(backend, config)
            assert early and bool(backend._raw._check_success()), 'Unhandled non-success early terminal'
            base.atomic_json(folder / 'complete.json', {'eligible': False, 'seed': seed, 'phase': phase,
                                                       'terminal_success': True, 'files': {'source.json': base.sha(folder / 'source.json')}})
            return
        backend.restore(snapshot); base.assert_same_tree(snapshot, backend.snapshot())
        with np.load(folder / 'source_inputs.npz', allow_pickle=False) as data:
            full, features = data['full'], data['x']
        bank = geometric_probe(full, config['probe_axis'], config['correction_limits_m'])
        prediction = np.asarray([r['full_prediction'] for r in bank])
        x = learning.bank_features(features, prediction)
        path = folder / 'bank_inputs.npz'
        if path.exists():
            with np.load(path, allow_pickle=False) as data:
                assert np.array_equal(data['x'], x) and np.array_equal(data['full'], prediction)
        else:
            assert not list(folder.glob('attempt-*.json'))
            np.savez_compressed(path, x=x, full=prediction)
        paths = {'F': config['score_models']}
        selection_hash = None
        if phase == 'test':
            selected = base.read(output / 'selection.json'); paths = selected['paths']
            selection_hash = base.sha(output / 'selection.json')
        payload = {'seed': seed, 'phase': phase, 'source_sha256': base.sha(folder / 'source.json'),
                   'bank_sha256': base.sha(path), 'selection_sha256': selection_hash,
                   'candidate_order': config['candidate_order'], 'scores': (scorer or learning.scores)(paths, x),
                   'model_sha256': {p: base.sha(p) for members in paths.values() for p in members},
                   'correction_audits': [audit_correction(full, c['full_prediction'], c['z'], config['correction_limits_m']) for c in bank]}
        choice_hash = freeze(folder / 'choices.json', payload)
        from dml_pilot.diffusion_backend import to_sim_actions
        with bounded_executions(folder, config['max_attempts_per_source']), compact_trajectories(seed in config['order_check_seeds']), execution_journal(folder, choice_hash):
            for stream in config['evaluation_streams']:
                for candidate in bank:
                    assert base.sha(folder / 'choices.json') == choice_hash
                    cid = candidate['candidate_id']
                    base.run_once(backend, snapshot, config, seed, to_sim_actions(candidate['full_prediction'][1:9]),
                                  folder, f'branch-{stream}-{cid}', stream)
                base.atomic_json(folder / 'status.json', {'phase': 'collecting', 'completed_stream': stream, 'updated_unix': time.time()})
            if seed in config['order_check_seeds']:
                for candidate in reversed(bank):
                    base.run_once(backend, snapshot, config, seed, to_sim_actions(candidate['full_prediction'][1:9]),
                                  folder, f'reversed-100-{candidate["candidate_id"]}', 100)
        files = {p.name: base.sha(p) for p in folder.iterdir() if p.suffix in ('.json', '.jsonl', '.npz', '.pkl', '.txt')
                 and p.name not in ('complete.json', 'status.json')}
        outcomes = [[float(base.read(folder / f'branch-{s}-{cid}.json')['success']) for s in config['evaluation_streams']]
                    for cid in config['candidate_order']]
        base.atomic_json(folder / 'complete.json', {'eligible': True, 'seed': seed, 'phase': phase,
                                                   'outcomes': outcomes, 'files': files})
        verify_complete(folder, config)
    finally:
        backend.close()


def subprocess_worker(output, role, seed):
    with (output / 'logs' / f'{role}-{seed}.log').open('a') as stream:
        result = subprocess.run([sys.executable, __file__, '--output', str(output), '--phase', role, '--seed', str(seed)],
                                stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f'{role}/{seed} failed: see logs/{role}-{seed}.log')


def reliability(run, config):
    data = learning.dataset(run, 'train', config)
    y = data['y']; d = y[:, 1:] - y[:, :1]
    a, b = d[:, :, :4].mean(-1), d[:, :, 4:].mean(-1)
    covariances = [np.cov(y[i, c], y[i, 0], ddof=1)[0, 1] for i in range(len(y)) for c in range(1, 5)]
    base.atomic_json(run / 'development_reliability.json', {'training_sources': len(y),
        'split_half_delta_mse': float(np.mean((a - b) ** 2)),
        'split_half_strict_sign_reversals': int((a * b < 0).sum()), 'source_action_contrasts': int(a.size),
        'empirical_all_action_mean_ties': int((np.ptp(y.mean(-1), axis=1) == 0).sum()),
        'mean_paired_outcome_variance': float(d.var(-1, ddof=1).mean()),
        'mean_nominal_alternative_covariance': float(np.mean(covariances)),
        'interpretation': 'Descriptive reliability check, not an outcome-based inclusion gate. All allocated sources retained.'})


def workflow(output, protocol, workers, budget):
    config = initialize(output, protocol)
    start = time.time(); cutoff = start + budget
    def status(phase, **extra):
        base.atomic_json(output / 'workflow_status.json', {'state': 'running', 'phase': phase, 'updated_unix': time.time(), **extra})
    def collect(role, ids):
        status(role)
        with ThreadPoolExecutor(max_workers=min(workers, len(ids))) as pool:
            list(pool.map(lambda seed: subprocess_worker(output, role, seed), ids))
    try:
        collect('preflight', config['preflight_seeds'])
        for seed in config['preflight_seeds']:
            row = base.read(output / 'preflight' / f'episode-{seed}' / 'complete.json')
            assert row['eligible'] and row['replay']['passed']
        base.atomic_json(output / 'preflight_passed.json', {'passed': True, 'created_unix': time.time()})
        # First allocated training source benchmarks the actual platform, without changing its role.
        benchmark = config['train_seeds'][0]
        if not (output / 'throughput.json').exists():
            collect('train', [benchmark])
            records = [base.read(p) for p in (output / 'train' / f'episode-{benchmark}').glob('branch-*.json')]
            assert records, 'Benchmark source completed early; explicit resource decision needed'
            mean_seconds = float(np.mean([r['seconds'] for r in records]))
            estimate = 8960 * mean_seconds / workers * 1.8 + 1800
            base.atomic_json(output / 'throughput.json', {'mean_branch_seconds': mean_seconds, 'workers': workers,
                'conservative_remaining_seconds': estimate, 'remaining_budget_seconds': cutoff - time.time(),
                'fits_budget': estimate <= cutoff - time.time(), 'created_unix': time.time()})
            assert estimate <= cutoff - time.time(), 'Measured throughput cannot fit; preserve benchmark and revise resources'
        collect('train', config['train_seeds'])
        collect('selection', config['selection_seeds'])
        reliability(output, config)
        status('training'); learning.train_models(output, config)
        collect('test', config['test_seeds'])
        status('evaluation')
        import report_paired_supervision
        report_paired_supervision.report(output)
        base.verify_inputs(output)
        attempts = len(list(output.glob('*/episode-*/attempt-*.json')))
        assert attempts + config['local_engineering_executions'] <= config['max_terminal_executions']
        base.atomic_json(output / 'workflow_status.json', {'state': 'complete', 'phase': 'audited',
            'attempts': attempts, 'local_engineering_executions': config['local_engineering_executions'],
            'elapsed_seconds': time.time() - start, 'updated_unix': time.time()})
    except BaseException as error:
        base.atomic_json(output / 'workflow_status.json', {'state': 'failed', 'error': repr(error), 'updated_unix': time.time()})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--protocol', type=Path, default=Path('configs/paired_supervision_2026-10-29.json'))
    parser.add_argument('--workers', type=int, default=16)
    parser.add_argument('--budget-seconds', type=int, default=13800)
    parser.add_argument('--phase', choices=['preflight', 'train', 'selection', 'test'])
    parser.add_argument('--seed', type=int)
    parser.add_argument('--initialize-only', action='store_true')
    args = parser.parse_args()
    if args.initialize_only: initialize(args.output.resolve(), args.protocol.resolve())
    elif args.phase:
        assert args.seed is not None
        worker(args.output.resolve(), args.phase, args.seed)
    else: workflow(args.output.resolve(), args.protocol.resolve(), args.workers, args.budget_seconds)


if __name__ == '__main__':
    main()
