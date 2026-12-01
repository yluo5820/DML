"""Collect causal visual prefixes for the frozen policy-refinement pilot.

Both ``dev`` and ``fresh`` stop at step 60. This adapter cannot collect a
post-decision continuation, fit a detector, or choose a refinement. It accepts
an existing VisualSquare-compatible environment and frozen ReferencePolicy;
it neither constructs a policy nor allocates source IDs.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import pickle
import time

import numpy as np

from collect_visual_local import natural_seed
from mulligan_runtime import atomic_json, digest


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _exact(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def _validate(source, role, config, identity):
    if isinstance(source, (bool, np.bool_)) or not isinstance(source, (int, np.integer)) or source < 0:
        raise ValueError('source must be an explicitly allocated nonnegative integer')
    if role not in ('dev', 'fresh'):
        raise ValueError('role must be dev or fresh; both are prefix-only')
    expected = {'decision_step': 60, 'rgb_first_step': 40, 'rgb_last_step': 60,
                'candidates': 32, 'horizon': 400}
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError(f'Frozen prefix contract requires {key}={value}')
    if config.get('logical_slots', 18) != 18:
        raise ValueError('The refinement pilot has exactly 18 logical slots')
    if not isinstance(identity, str) or len(identity) != 64 or any(c not in '0123456789abcdef' for c in identity):
        raise ValueError('identity must be the frozen policy SHA256')
    if config.get('mulligan_policy_sha256', identity) != identity:
        raise ValueError('Frozen policy identity does not match config')
    return hashlib.sha256(json.dumps(config, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def _native_bank(policy, observation, source, step):
    """Query exactly the existing native N32 schedule and validate its choice."""
    seed = natural_seed(source, step)
    effective_input = np.asarray(observation, dtype=np.float32)
    if effective_input.shape != (23,) or not np.isfinite(effective_input).all():
        raise ValueError('Native policy requires one finite 23-dimensional observation')
    # ReferencePolicy.normalized_obs uses float32; archive/hash the actual
    # inference input rather than unrecorded extra precision from the simulator.
    bank = policy.bank(effective_input[None], [seed], n=32)
    shapes = {'commands': (1, 32, 6, 7), 'normalized': (1, 32, 6, 7),
              'q_members': (1, 32, 2), 'scores': (1, 32)}
    for key, shape in shapes.items():
        value = np.asarray(bank[key])
        if value.shape != shape or value.dtype != np.dtype('float32') or not np.isfinite(value).all():
            raise ValueError(f'Unexpected native bank {key} shape/dtype/values')
    choice_array = np.asarray(bank['choices'])
    if choice_array.shape != (1,) or choice_array.dtype.kind not in 'iu':
        raise ValueError('Unexpected native choice shape/dtype')
    selected = int(choice_array[0])
    if not _exact(bank['scores'], np.min(bank['q_members'], axis=-1)):
        raise ValueError('Native aggregate differs from min-Q over both frozen heads')
    if selected != int(np.argmax(bank['scores'][0])):
        raise ValueError('Native choice is not the earlier-slot min-Q maximum')
    noise = bank['noise_sha256']
    if not isinstance(noise, list) or len(noise) != 1 or not isinstance(noise[0], str) or len(noise[0]) != 64 or any(c not in '0123456789abcdef' for c in noise[0]):
        raise ValueError('Native actor noise identity is missing')
    return bank, selected, {'step': step, 'seed': seed, 'native_choice': selected,
                           'actor_noise_sha256': noise[0],
                           'commands_sha256': digest(bank['commands']),
                           'policy_input_sha256': digest(effective_input)}


def collect_prefix(source, role, output, config, identity, env, policy):
    """Save one allocated source prefix and lock inputs before intervention.

    Expected config uses the existing visual-collection keys: decision_step=60,
    rgb_first_step=40, rgb_last_step=60, candidates=32, horizon=400. The horizon
    is checked for protocol identity but never used as an execution bound:
    this function always stops at 60 for either role. Early successes remain
    allocated and receive a hashed terminal prefix/snapshot without a bank.
    """
    config_hash = _validate(source, role, config, identity)
    source, output = int(source), Path(output)
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    collector_hash = _sha(__file__)
    states, observations, commands, successes = [], [], [], []
    frames, frame_steps, queries = [], [], []
    query_bank = None
    selected = None

    def capture():
        step = int(env.raw.timestep)
        if 40 <= step <= 60:
            before = env.integration().copy()
            frame = np.asarray(env.rgb())
            if frame.shape != (256, 256, 3) or frame.dtype != np.dtype('uint8'):
                raise ValueError('VisualSquare camera must return 256x256 uint8 RGB')
            if not _exact(before, env.integration()):
                raise ValueError('Visual capture changed simulator integration state')
            frames.append(frame.copy()); frame_steps.append(step)

    try:
        observation = env.reset(source)
        if int(env.raw.timestep) != 0:
            raise ValueError('Source reset did not start at step zero')
        states.append(env.integration().copy()); observations.append(observation.copy())
        successes.append(bool(env.raw._check_success()))
        while int(env.raw.timestep) < 60 and not env.raw._check_success():
            step = int(env.raw.timestep)
            bank, native, query = _native_bank(policy, observation, source, step)
            queries.append(query)
            for action in bank['commands'][0, native]:
                # This guard applies inside every chunk, independently of its
                # length, config horizon, or source role.
                if int(env.raw.timestep) >= 60 or env.raw._check_success():
                    break
                before_step = int(env.raw.timestep)
                result = env.commands(action[None])
                if len(result['trace']) != 1 or int(result['step']) != before_step + 1:
                    raise ValueError('Native prefix must execute exactly one command per step')
                if int(env.raw.timestep) != int(result['step']) or int(result['step']) > 60:
                    raise ValueError('Environment violated the step-60 prefix boundary')
                recorded = np.asarray(result['trace'][0][1])
                if not _exact(recorded, action):
                    raise ValueError('Recorded native command differs from the selected policy command')
                commands.append(recorded.copy()); observation = result['obs']
                states.append(env.integration().copy()); observations.append(observation.copy())
                successes.append(bool(result['success']))
                capture()
                if bool(result['success']):
                    if not env.raw._check_success():
                        raise ValueError('Inconsistent native early-success receipt')
                    break
        step = int(env.raw.timestep)
        early = bool(env.raw._check_success())
        if step > 60 or (not early and step != 60):
            raise ValueError('Prefix ended without reaching the decision or early success')
        if not early:
            query_bank, selected, query = _native_bank(policy, observation, source, 60)
            queries.append(query)
            if frame_steps != list(range(40, 61)):
                raise ValueError('Eligible prefix lacks the full fixed visual history')
        arrays = {
            'rgb': np.asarray(frames, dtype=np.uint8).reshape(-1, 256, 256, 3),
            'rgb_steps': np.asarray(frame_steps, dtype=np.int64),
            'commands': np.asarray(commands, dtype=np.float32).reshape(-1, 7),
            'policy_inputs': np.asarray(observations, dtype=np.float32),
            'integration': np.asarray(states, dtype=np.float64),
            'success': np.asarray(successes, dtype=bool),
        }
        np.savez_compressed(output / 'prefix.npz', **arrays)
        with (output / 'snapshot.pkl').open('xb') as stream:
            pickle.dump(env.snapshot(), stream)
        atomic_json(output / 'policy_queries.json', queries)
        if query_bank is not None:
            np.savez_compressed(output / 'bank.npz', **{key: value for key, value in query_bank.items() if key != 'noise_sha256'})
            np.savez_compressed(output / 'nominal.npz',
                commands=query_bank['commands'][0, selected], normalized=query_bank['normalized'][0, selected])
        files = {path.name: _sha(path) for path in sorted(output.iterdir()) if path.is_file()}
        lock = {'schema': 'dml-refinement-prefix-lock-v1', 'source': source, 'role': role,
                'step': step, 'allocated': True, 'eligible': not early, 'early_success': early,
                'native_choice': selected, 'native_candidates': 32,
                'nominal_command_shape': [6, 7] if not early else None,
                'config_sha256': config_hash, 'collector_sha256': collector_hash,
                'model_sha256': identity, 'model_xml_sha256': env.model_hash,
                'prefix_sha256': files['prefix.npz'], 'snapshot_sha256': files['snapshot.pkl'],
                'bank_sha256': files.get('bank.npz'), 'nominal_sha256': files.get('nominal.npz'),
                'actor_noise_sha256': queries[-1]['actor_noise_sha256'] if not early else None,
                'input_files': files, 'outcomes_started': False,
                'post_decision_commands_executed': 0, 'created_unix': time.time()}
        atomic_json(output / 'pre_action_lock.json', lock)
        summary = {'source': source, 'role': role, 'complete': True, 'phase': 'prefix_only',
                   'allocated': True, 'eligible': not early, 'early_success': early,
                   'step': step, 'executed_prefix_commands': len(commands),
                   'native_choice': selected, 'post_decision_outcomes_collected': False,
                   'post_decision_commands_executed': 0,
                   'elapsed_seconds': time.monotonic() - started,
                   'model_sha256': identity, 'model_xml_sha256': env.model_hash,
                   'config_sha256': config_hash, 'collector_sha256': collector_hash,
                   'final_integration_sha256': digest(env.integration()),
                   'files': {path.name: _sha(path) for path in sorted(output.iterdir()) if path.is_file()}}
        atomic_json(output / 'complete.json', summary)
        return summary
    except BaseException as error:
        atomic_json(output / 'failure.json', {'source': source, 'role': role,
            'phase': 'prefix_only', 'complete': False, 'error_type': type(error).__name__,
            'error': str(error), 'executed_prefix_commands': len(commands),
            'post_decision_outcomes_collected': False})
        raise
