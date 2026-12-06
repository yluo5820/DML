"""Excluded-source end-to-end engineering check for the refinement workflow.

This does not collect a scientific cohort or certify the allocation throughput
gate. It exercises the production prefix, construction, scoring and continuation
APIs without changing their configuration. Separate build-score and rollout
processes allow the large visual encoder to leave memory before continuations.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import pickle
import time

import numpy as np

from run_policy_refinement_pilot import (
    RuntimeServices, _compare_rollouts, _save_rollout, canonical, exact,
    files_under, read, sha, validate_protocol, write_new,
)


ENGINEERING = (66990, 66991)
FIXED_SLOTS = (0, 2, 10)


def validate_scope(config, source, slots):
    validate_protocol(config)
    if source not in ENGINEERING or source not in config['sources']['engineering']:
        raise ValueError('Only the excluded engineering sources may run here')
    if tuple(slots) != FIXED_SLOTS:
        raise ValueError('Fixed engineering chunks are nominal, endpoint slot2 and bend slot10')


def emitted_bank(proposals, nominal):
    if len(proposals) != 18:
        raise ValueError('All18 construction proposals required')
    commands, rows = [], []
    for slot, proposal in enumerate(proposals):
        accepted = bool(proposal['accepted'])
        command = proposal['commands'] if accepted else nominal.copy()
        if not accepted:
            raise ValueError(f'Engineering construction rejected slot{slot}: {proposal["rejection_reason"]}')
        if (not isinstance(command, np.ndarray) or command.shape != (6, 7)
                or command.dtype != np.dtype('float32') or not np.isfinite(command).all()
                or np.any(np.abs(command) > 1)):
            raise ValueError('Invalid emitted command bank')
        if not exact(command[:, 3:], nominal[:, 3:]):
            raise ValueError('Rotation/gripper bytes changed')
        if slot == 0 and not exact(command, nominal):
            raise ValueError('Nominal bypass changed')
        commands.append(command.copy())
        rows.append({'slot': slot, 'construction_passed': accepted,
                     'nominal_fallback': False, 'rejection_reason': proposal['rejection_reason'],
                     'receipt': proposal['receipt']})
    return np.stack(commands), rows


def source_identity():
    root = Path(__file__).resolve().parent
    names = ['check_policy_refinement_workflow.py', 'run_policy_refinement_pilot.py',
             'collect_policy_refinement.py', 'policy_refinement_scoring.py',
             'audit_policy_refinement_pilot.py', 'policy_refinement_platform.py']
    return {name: sha(root / name) for name in names}


def phase(directory, name, **extra):
    print(json.dumps({'phase': name, 'time_unix': time.time(), **extra}), flush=True)


def build_score(config, bundle, output, source, device):
    from collect_policy_refinement import collect_prefix
    from dml_pilot.policy_refinement import command_representatives
    from audit_policy_refinement_pilot import IndependentHeads, load, verify_construction

    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    lock = {'schema': 'excluded-refinement-integration-v1', 'source': source,
            'scientific_data': False, 'scientific_throughput_gate_passed': False,
            'config_sha256': canonical(config), 'source_files': source_identity(),
            'fixed_replay_slots': list(FIXED_SLOTS), 'device': device,
            'futures': {'dev': config['futures']['dev'], 'fresh': config['futures']['fresh']},
            'started_unix': time.time()}
    write_new(output / 'preflight-lock.json', lock)
    services = RuntimeServices(config, bundle, device)
    try:
        phase(output, 'fresh_native_prefix', source=source)
        prefix = collect_prefix(source, 'fresh', output / 'prefix', config,
                                config['mulligan_policy_sha256'], services.env, services.policy)
        if prefix['early_success']:
            raise ValueError('Excluded engineering prefix succeeded early; no replacement permitted')
        snapshot = pickle.loads((output / 'prefix/snapshot.pkl').read_bytes())
        prefix_arrays = load(output / 'prefix/prefix.npz')
        observation = prefix_arrays['policy_inputs'][-1].copy()
        nominal = load(output / 'prefix/nominal.npz')['commands']
        phase(output, 'constructing_all18', source=source)
        proposals = services.build(snapshot, nominal, output / 'construction')
        commands, rows = emitted_bank(proposals, nominal)
        reps = command_representatives(commands)
        write_new(output / 'construction-receipts.json', rows)
        np.savez_compressed(output / 'executable-bank.npz', commands=commands,
                            representatives=np.asarray(reps))
        independent = verify_construction(output, snapshot, nominal, commands, rows, config, bundle)
        write_new(output / 'construction-independent.json', independent)
        phase(output, 'scoring_all18', source=source)
        scored = services.scorer.score(output / 'prefix/prefix.npz', observation, commands)
        arrays = {key: value for key, value in scored.items() if isinstance(value, np.ndarray)}
        np.savez_compressed(output / 'scores.npz', **arrays)
        write_new(output / 'score-receipt.json', scored['receipt'])
        heads = IndependentHeads(services.path('frozen_bundle'))
        errors = heads.verify(arrays, scored['receipt'], prefix_arrays, commands,
                              output / 'prefix/prefix.npz', sha(Path(__file__).parent / 'policy_refinement_scoring.py'))
        write_new(output / 'head-independent.json', {'passed': True, 'max_abs_errors': errors})
        parities = {}
        for role in ('dev', 'fresh'):
            lanes = len(config['futures'][role])
            error = services.policy.check_native_batch([observation] * lanes, n=32)
            if any(float(value) != 0 for value in error.values()):
                raise ValueError(f'Native{lanes}lane parity failed: {error}')
            parities[role] = {'lanes': lanes, 'errors': error}
        write_new(output / 'native-batch-parity.json', {'passed': True, 'roles': parities})
        write_new(output / 'choice-lock.json', {'source': source, 'choices': scored['choices'],
            'fixed_engineering_replay_slots': list(FIXED_SLOTS), 'post_decision_outcomes_started': False,
            'created_unix': time.time(), 'pre_execution_hashes': files_under(output)})
        record = {'passed': True, 'source': source, 'logical_slots': 18,
                  'construction_independent_passed': True, 'head_independent_passed': True,
                  'native4_and8_lane_parity_passed': True, 'elapsed_seconds': time.monotonic()-started,
                  'files': files_under(output)}
        write_new(output / 'build-score-complete.json', record)
        phase(output, 'build_score_passed', elapsed_seconds=record['elapsed_seconds'])
        return record
    finally:
        services.close()


def verify_build_inputs(output, config, source):
    lock = read(output / 'preflight-lock.json')
    if lock['source'] != source or lock['config_sha256'] != canonical(config):
        raise ValueError('Engineering identity/configuration changed')
    if lock['source_files'] != source_identity():
        raise ValueError('Code changed between construction/scoring and continuation')
    complete = read(output / 'build-score-complete.json')
    if complete['passed'] is not True:
        raise ValueError('Build/score has not passed')
    for name, digest in complete['files'].items():
        if sha(output / name) != digest:
            raise ValueError('Pre-action artifact changed: '+name)
    return lock


def rollout(config, bundle, output, source, device):
    from audit_policy_refinement_pilot import load

    verify_build_inputs(output, config, source)
    destination = output / 'continuations'
    destination.mkdir(exist_ok=False)
    snapshot = pickle.loads((output / 'prefix/snapshot.pkl').read_bytes())
    commands = load(output / 'executable-bank.npz')['commands']
    started = time.monotonic()
    services = RuntimeServices(config, bundle, device)
    profiles = []
    try:
        for role in ('dev', 'fresh'):
            futures = config['futures'][role]
            farm = services.farm(len(futures))
            farm.call('reset', [(source,)] * len(futures))
            originals = {}
            for slot in FIXED_SLOTS:
                phase(output, 'full_horizon_forward', source=source, role=role, slot=slot)
                result = services.rollout(farm, snapshot, commands[slot], futures)
                record = _save_rollout(destination, f'{role}-forward-{slot:02d}', result, futures)
                originals[slot] = result
                profiles.append({'role': role, 'slot': slot, 'direction': 'forward', **record})
            for slot in reversed(FIXED_SLOTS):
                phase(output, 'full_horizon_reverse', source=source, role=role, slot=slot)
                result = services.rollout(farm, snapshot, commands[slot], futures)
                record = _save_rollout(destination, f'{role}-reverse-{slot:02d}', result, futures)
                _compare_rollouts(originals[slot], result)
                profiles.append({'role': role, 'slot': slot, 'direction': 'reverse', **record})
        record = {'passed': True, 'source': source, 'scientific_data': False,
                  'scientific_throughput_gate_passed': False, 'horizon': config['horizon'],
                  'fixed_slots': list(FIXED_SLOTS), 'exact_full_horizon_replay_and_order': True,
                  'native_future_counts': [4, 8], 'profiles': profiles,
                  'elapsed_seconds': time.monotonic()-started, 'files': files_under(destination)}
        write_new(output / 'integration-complete.json', record)
        phase(output, 'integration_passed', elapsed_seconds=record['elapsed_seconds'])
        return record
    finally:
        services.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('configs/policy_refinement_pilot_2026-12-01.json'))
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--source', type=int, choices=ENGINEERING, required=True)
    parser.add_argument('--stage', choices=('build-score', 'rollout'), required=True)
    parser.add_argument('--device', choices=('cpu', 'mps', 'cuda'), default='mps')
    args = parser.parse_args()
    config = read(args.config)
    validate_scope(config, args.source, FIXED_SLOTS)
    try:
        method = build_score if args.stage == 'build-score' else rollout
        method(config, args.bundle.resolve(), args.output.resolve(), args.source, args.device)
    except BaseException as exc:
        args.output.mkdir(parents=True, exist_ok=True)
        path = args.output / f'{args.stage}-failure-{time.time_ns()}.json'
        write_new(path, {'passed': False, 'stage': args.stage, 'error': repr(exc), 'time_unix': time.time()})
        raise


if __name__ == '__main__':
    main()
