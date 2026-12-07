"""Paired Square-Narrow timing pilot with an excluded replay and throughput gate."""

import argparse
import hashlib
import json
import pickle
import shutil
import time
from pathlib import Path

import numpy as np

from mulligan_runtime import Farm, ReferencePolicy, atomic_json, digest, seed_for, trace_arrays
from preflight_mulligan import compare, prefix, rollout, save_rollout


STEPS = (36, 60)
DEADLINE = 400
SOURCES = tuple(range(70200, 70224))
REPLICATION_SOURCES = tuple(range(70400, 70448))
EXTENSION_SOURCES = tuple(range(70448, 70504))
ENGINEERING = (70198, 70199)
FUTURES = tuple(range(200, 208))
CANDIDATES = 16


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def candidate_slots(native, source):
    # Share the permuted proposal indices across times. Slot zero always
    # contains the unmodified N32 policy choice, even when ties are present.
    order = np.random.default_rng(seed_for('timing-slot-order', source)).permutation(32)
    return np.r_[native, order[order != native][:CANDIDATES - 1]]


def selector_values(outcomes):
    """Return per-state utilities. Last axes are candidate and future."""
    midpoint = len(FUTURES) // 2
    left = outcomes[..., :midpoint].mean(axis=-1)
    right = outcomes[..., midpoint:].mean(axis=-1)
    best_left = left.argmax(axis=-1)[..., None]
    best_right = right.argmax(axis=-1)[..., None]
    split = (np.take_along_axis(right, best_left, axis=-1)[..., 0]
             + np.take_along_axis(left, best_right, axis=-1)[..., 0]) / 2
    return {'native': outcomes[..., 0, :].mean(axis=-1),
            'uniform': outcomes.mean(axis=(-2, -1)), 'split_half': split}


def summarize(outcomes):
    values = selector_values(outcomes)
    lift = values['split_half'] - values['native']
    delta = lift[:, 0] - lift[:, 1]
    draws = np.random.default_rng(20261206).integers(0, len(delta), (10000, len(delta)))
    return {
        'decision_steps': STEPS,
        'n_sources': len(delta),
        'mean_success': {name: value.mean(axis=0).tolist() for name, value in values.items()},
        'split_half_minus_native': lift.mean(axis=0).tolist(),
        'primary_earlier_minus_later_lift': float(delta.mean()),
        'primary_paired_95_interval': np.quantile(delta[draws].mean(axis=1), [.025, .975]).tolist(),
        'source_primary_differences': delta.tolist(),
        'variable_sources': (np.ptp(outcomes.mean(axis=-1), axis=-1) > 0).sum(axis=0).tolist(),
    }


def collect(policy, farm, source, step, folder, stop_at, engineering=False):
    folder.mkdir(parents=True, exist_ok=False)
    snapshot, observation = prefix(policy, farm, source, decision_step=step)
    with (folder / 'snapshot.pkl').open('wb') as stream:
        pickle.dump(snapshot, stream)
    if bool(snapshot['env']['objects_on_pegs'][0]):
        if engineering:
            raise RuntimeError('Excluded engineering episode ended before intervention')
        values = np.ones((CANDIDATES, len(FUTURES)), dtype=bool)
        atomic_json(folder / 'outcomes.json', {'early': True, 'success': values.tolist()})
        return values, []
    if snapshot['env']['timestep'] != step:
        raise RuntimeError('Prefix missed its declared intervention boundary')

    sampled = policy.bank([observation], [seed_for('timing-proposals', source)])
    native = int(sampled['choices'][0])
    slots = candidate_slots(native, source)
    commands = sampled['commands'][0, slots]
    check = policy.check_native(observation) if engineering else None
    bank_path = folder / 'bank.npz'
    # Keep the full bank and ordered subset so the N32 anchor can be recomputed.
    np.savez_compressed(bank_path, slots=slots, observation=observation, native=native,
                        commands=sampled['commands'][0], min_q=sampled['scores'][0])
    lock_path = folder / 'choice-lock.json'
    atomic_json(lock_path, {'source': source, 'step': step, 'bank_sha256': sha(bank_path),
                            'snapshot_sha256': sha(folder / 'snapshot.pkl'),
                            'proposal_noise_sha256': sampled['noise_sha256'][0],
                            'native_api_parity': check})
    lock_sha = sha(lock_path)

    def run(slot):
        if time.time() >= stop_at:
            raise TimeoutError('Reached the experiment time limit')
        return rollout(policy, farm, snapshot, commands[slot], FUTURES, DEADLINE,
                       full=engineering, absolute_seeds=True)

    if engineering:
        live = farm.call('commands', [(commands[0], True)] * len(FUTURES))
        farm.call('restore', [(snapshot,)] * len(FUTURES))
        restored = farm.call('commands', [(commands[0], True)] * len(FUTURES))
        for before, after in zip(live, restored):
            assert before['final_state_sha256'] == after['final_state_sha256']
            np.testing.assert_array_equal(before['integration'], after['integration'])
            for name, values in trace_arrays(before['trace']).items():
                np.testing.assert_array_equal(values, trace_arrays(after['trace'])[name])
        first, second = run(0), run(1)
        compare(second, run(1))
        compare(first, run(0))
        for slot, result in enumerate((first, second)):
            save_rollout(folder / f'engineering-{slot:02}.npz', result)
        timings = [result['elapsed'] / (result['queries'] + 1) for result in (first, second)
                   if result['queries'] >= 4]
        return None, timings

    outcomes = []
    representatives = {}
    for slot, command in enumerate(commands):
        key = digest(command)
        if key not in representatives:
            result = run(slot)
            success = [row['success'] for row in result['rows']]
            trace = folder / f'candidate-{slot:02}.npz'
            save_rollout(trace, result)
            receipt = {'slot': slot, 'trace': trace.name, 'trace_sha256': sha(trace),
                       'success': success, 'terminal_steps': [row['step'] for row in result['rows']]}
            atomic_json(folder / f'candidate-{slot:02}.json', receipt)
            representatives[key] = receipt
        outcomes.append(representatives[key])
    values = np.asarray([receipt['success'] for receipt in outcomes], dtype=bool)
    atomic_json(folder / 'outcomes.json', {'early': False, 'success': values.tolist(),
                                         'choice_lock_sha256': lock_sha,
                                         'representatives': [receipt['slot'] for receipt in outcomes]})
    return values, []


def verify_source(folder, expected):
    """Rebuild the outcome matrix from the recorded terminal traces."""
    record = json.loads((folder / 'outcomes.json').read_text())
    np.testing.assert_array_equal(record['success'], expected)
    if record['early']:
        assert np.all(expected)
        return
    lock = folder / 'choice-lock.json'
    assert sha(lock) == record['choice_lock_sha256']
    identity = json.loads(lock.read_text())
    assert sha(folder / 'bank.npz') == identity['bank_sha256']
    assert sha(folder / 'snapshot.pkl') == identity['snapshot_sha256']
    with np.load(folder / 'bank.npz', allow_pickle=False) as bank:
        assert int(bank['native']) == np.argmax(bank['min_q'])
        np.testing.assert_array_equal(bank['slots'], candidate_slots(int(bank['native']), identity['source']))
        commands = bank['commands'][bank['slots']]
    for slot, rep in enumerate(record['representatives']):
        np.testing.assert_array_equal(commands[slot], commands[rep])
        receipt = json.loads((folder / f'candidate-{rep:02}.json').read_text())
        trace_path = folder / receipt['trace']
        assert sha(trace_path) == receipt['trace_sha256']
        with np.load(trace_path, allow_pickle=False) as trace:
            for lane in range(len(FUTURES)):
                success = trace[f'lane{lane}_success']
                steps = trace[f'lane{lane}_steps']
                np.testing.assert_array_equal(trace[f'lane{lane}_actions'][:6], commands[slot][:len(steps[:6])])
                assert steps[0] == identity['step'] + 1
                assert bool(success[-1]) or steps[-1] == DEADLINE
                assert bool(success[-1]) == bool(expected[slot, lane])


def resume_progress(previous, protocol, total):
    if json.loads((previous / 'protocol.json').read_text()) != json.loads(json.dumps(protocol)):
        raise ValueError('The previous results directory has a different scientific protocol')
    if (previous / 'results.json').exists():
        raise ValueError('The previous run already has its final result')
    path = previous / 'progress.json'
    if not path.exists():
        return 0
    progress = json.loads(path.read_text())
    completed = progress['verified_sources']
    if progress['total'] != total or type(completed) is not int or not 0 <= completed <= total:
        raise ValueError('Invalid saved progress')
    return completed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--deadline-unix', type=float, required=True)
    parser.add_argument('--engineering-only', action='store_true')
    cohort = parser.add_mutually_exclusive_group()
    cohort.add_argument('--replication', action='store_true',
                        help='Use the disjoint 48-episode replication cohort')
    cohort.add_argument('--extension', action='store_true',
                        help='Use the disjoint 56-episode extension cohort')
    parser.add_argument('--resume-from', type=Path,
                        help='Reuse verified pairs from a stopped, matching run')
    args = parser.parse_args()
    if args.resume_from and (not args.extension or args.engineering_only):
        parser.error('--resume-from requires --extension and a scientific run')
    if args.resume_from and args.resume_from.resolve() in (args.output.resolve(), *args.output.resolve().parents):
        parser.error('The resumed output must be separate from the stopped run')
    args.output.mkdir(parents=True, exist_ok=True)
    sources, cohort_name = SOURCES, 'initial_timing'
    if args.replication:
        sources, cohort_name = REPLICATION_SOURCES, 'fresh_replication'
    if args.extension:
        sources, cohort_name = EXTENSION_SOURCES, 'fresh_extension'
    protocol = {'decision_steps': STEPS, 'deadline': DEADLINE, 'sources': sources,
                'excluded_engineering_sources': ENGINEERING, 'futures': FUTURES,
                'candidates_including_native': CANDIDATES,
                'primary': 'early minus late difference in split-half selector improvement over N32'}
    completed = resume_progress(args.resume_from, protocol, len(sources)) if args.resume_from else 0
    atomic_json(args.output / 'protocol.json', protocol)
    if args.resume_from:
        atomic_json(args.output / 'resume.json', {'source': str(args.resume_from.resolve()),
                    'verified_pairs_to_reuse': completed})
    policy = ReferencePolicy(args.inputs / 'divl/seed-1', 'cuda')
    farm = Farm(len(FUTURES))
    try:
        timings = []
        for source in ENGINEERING:
            for step in STEPS:
                _, measured = collect(policy, farm, source, step, args.output / f'engineering/{source}-{step}',
                                      args.deadline_unix, engineering=True)
                timings.extend(measured)
        if not timings:
            raise RuntimeError('Excluded episodes did not provide a full-horizon timing estimate')
        remaining = args.deadline_unix - time.time()
        worst_chunks = (DEADLINE - min(STEPS) + 5) // 6
        main_batches = (len(sources) - completed) * len(STEPS) * CANDIDATES
        projection = max(timings) * worst_chunks * main_batches * 1.25 + 1200
        required_bytes = main_batches * len(FUTURES) * (DEADLINE - min(STEPS)) * 159 + 256 * 1024**2
        available = shutil.disk_usage(args.output).free
        atomic_json(args.output / 'engineering.json', {'exact_replay_passed': True,
                    'conservative_seconds': projection, 'remaining_seconds': remaining,
                    'conservative_output_bytes': required_bytes, 'filesystem_free_bytes': available})
        if args.engineering_only:
            return
        if projection >= remaining or required_bytes >= available:
            raise RuntimeError('Frozen scientific cohort exceeds the measured allocation or filesystem budget')
        rows = []
        for index, source in enumerate(sources):
            # Counterbalance condition order while retaining fixed analysis order.
            order = STEPS if source % 2 == 0 else STEPS[::-1]
            per_step = {}
            for step in order:
                folder = args.output / f'test/{source}-{step}'
                if index < completed:
                    saved = args.resume_from / f'test/{source}-{step}'
                    record = json.loads((saved / 'outcomes.json').read_text())
                    outcome = np.asarray(record['success'], dtype=bool)
                    if outcome.shape != (CANDIDATES, len(FUTURES)):
                        raise ValueError(f'Unexpected archived outcome dimensions in {saved}')
                    shutil.copytree(saved, folder)
                else:
                    outcome, _ = collect(policy, farm, source, step, folder, args.deadline_unix)
                verify_source(folder, outcome)
                per_step[step] = outcome
            rows.append([per_step[step] for step in STEPS])
            atomic_json(args.output / 'progress.json', {'verified_sources': len(rows), 'total': len(sources)})
        results = summarize(np.asarray(rows))
        if args.replication or args.extension:
            results['source_ids'] = sources
            results['cohort'] = cohort_name
        atomic_json(args.output / 'results.json', results)
    finally:
        farm.close()


if __name__ == '__main__':
    main()
