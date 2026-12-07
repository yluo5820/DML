"""Staged runner for the frozen 18-slot policy-refinement pilot.

Every learned choice is locked before continuations. The full scientific bank
keeps rejected constructions as explicit nominal fallbacks. Engineering cannot
pass with rejected constructions. This module allocates no source identities.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import pickle
import subprocess
import sys
import time
import traceback

import numpy as np

from collect_policy_refinement import collect_prefix
from dml_pilot.policy_refinement import command_representatives, refinement_specs


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            value.update(block)
    return value.hexdigest()


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False,
        default=lambda x: x.tolist() if isinstance(x, np.ndarray) else x.item()).encode()).hexdigest()


def write_new(path, value):
    def encode(x):
        if isinstance(x, np.ndarray): return x.tolist()
        if isinstance(x, np.generic): return x.item()
        raise TypeError(type(x).__name__)
    with Path(path).open('x') as stream:
        stream.write(json.dumps(value, indent=2, allow_nan=False, default=encode) + '\n')


def status(run, phase, **fields):
    """Mutable operational status lives outside immutable scientific manifests."""
    path = Path(run) / 'workflow_status.json'
    record = read(path) if path.exists() else {}
    record.update(state='running', passed=False, phase=phase, updated_unix=time.time())
    record.update(fields)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(record, indent=2, allow_nan=False) + '\n')
    temp.replace(path)
    print(json.dumps({'phase': phase, **fields}, allow_nan=False), flush=True)


def exact(a, b):
    return a.shape == b.shape and a.dtype.str == b.dtype.str and a.tobytes() == b.tobytes()


def files_under(directory):
    directory = Path(directory)
    return {str(p.relative_to(directory)): sha(p) for p in sorted(directory.rglob('*')) if p.is_file() and p != directory / 'complete.json'}


def bytes_under(directory):
    return sum(p.stat().st_size for p in Path(directory).rglob('*') if p.is_file())


def validate_protocol(config):
    expected = {'decision_step': 60, 'rgb_first_step': 40, 'rgb_last_step': 60,
                'horizon': 400, 'candidates': 32, 'logical_slots': 18}
    for key, value in expected.items():
        if config.get(key) != value: raise ValueError(f'Frozen protocol requires {key}={value}')
    if config.get('invalid_construction_policy') != 'nominal_keep_logical_slot':
        raise ValueError('Scientific fallback policy must be explicitly frozen')
    allocations = config['sources']
    if config.get('schema') == 'dml-relative-refinement-v1':
        if allocations != {'engineering': [66990, 66991], 'dev': [], 'fresh': list(range(69200, 69264))}:
            raise ValueError('Relative scorer requires the complete fresh64 allocation and no new development cohort')
        if (config.get('primary') != 'relative_minus_nominal' or config.get('bootstrap_seed') != 2026120604
                or config.get('bootstrap_draws') != 10000 or config.get('order_check_sources') != [69200, 69232]):
            raise ValueError('Frozen relative-scorer estimand/bootstrap/order checks changed')
        digest = config.get('relative_model_manifest_sha256', '')
        if len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
            raise ValueError('Freeze the trained model manifest before preparing fresh evaluation')
        if config.get('visual_transformer_backend') != 'torch_2_11_cuda_tanh_ffn':
            raise ValueError('Explicit verified CUDA Transformer backend required')
        from relative_refinement_scorer import validate_training_protocol
        validate_training_protocol(config)
        training = config.get('relative_scorer_training', {})
        if (training.get('development_source_ids') != list(range(69000, 69008)) + list(range(69100, 69132))
                or training.get('evaluation_source_ids') != allocations['fresh']):
            raise ValueError('Old pilot development and new evaluation identities must stay disjoint')
    elif len(allocations['dev']) != 8 or len(allocations['fresh']) != 32 or len(allocations['engineering']) < 2:
        raise ValueError('Require all8dev/all32fresh and at least2excluded engineering IDs')
    ids = [source for role in ('engineering', 'dev', 'fresh') for source in allocations[role]]
    if any(type(source) is not int or source < 0 for source in ids) or len(set(ids)) != len(ids):
        raise ValueError('Explicit source allocations must be disjoint nonnegative integers')
    if config['futures'] != {'dev': list(range(100, 104)), 'fresh': list(range(100, 108))}:
        raise ValueError('Keep four/eight fixed paired future streams')
    for key in ('runtime_budget_seconds', 'verification_reserve_seconds', 'storage_budget_bytes', 'storage_reserve_bytes', 'storage_budget_inodes', 'storage_reserve_inodes'):
        if config[key] <= 0: raise ValueError(f'{key} must be positive')
    if config['conservative_runtime_factor'] < 1.5: raise ValueError('Runtime factor must be at least1.5')
    if config.get('construction_workers') != 4: raise ValueError('Keep four isolated CPU construction workers')
    checks = config.get('order_check_sources', [])
    if len(set(checks)) != len(checks) or not set(checks) <= set(allocations['dev'] + allocations['fresh']):
        raise ValueError('Order checks must name unique allocated scientific sources')
    return canonical(config)


def verified_source(directory, config, source, role, futures):
    """Resume only a complete, hash-bound source. Partial attempts are immutable."""
    directory = Path(directory)
    result = read(directory / 'complete.json')
    expected = {'source': source, 'role': role, 'futures': list(futures), 'config_sha256': canonical(config)}
    if not result.get('complete') or any(result.get(k) != v for k, v in expected.items()):
        raise ValueError('Completed source identity/protocol mismatch')
    if result['files'] != files_under(directory): raise ValueError('Completed source artifact hashes changed')
    lock = read(directory / 'choice-lock.json')
    if lock['source'] != source or lock['post_decision_outcomes_started']:
        raise ValueError('Invalid pre-action choice lock')
    for name, digest in lock['pre_execution_hashes'].items():
        if sha(directory / name) != digest: raise ValueError(f'Locked artifact changed: {name}')
    outcomes = np.load(directory / 'outcomes.npz', allow_pickle=False)['success']
    if outcomes.shape != (18, len(futures)): raise ValueError('Incomplete logical outcome bank')
    return result


def planner_valid(receipt, config):
    return (not receipt['iteration_cap_reached']
            and receipt['max_joint_limit_violation_rad'] <= config['thresholds']['joint_limit_tolerance_rad']
            and max(receipt['position_error_m']) <= config['planner_position_error_max_m']
            and max(receipt['orientation_error_rad']) <= config['thresholds']['orientation_change_from_nominal_max_rad']
            and receipt['q0_exact'])


def _construction_cpu_only():
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    if 'torch' in sys.modules and sys.modules['torch'].cuda.is_initialized():
        raise RuntimeError('Construction worker must not initialize CUDA')


def _inverse_worker(task):
    from policy_refinement_controller_model import ControllerResponseModel, ControllerInverseFailure
    from policy_refinement_constrained_inverse import commands_from_constrained_model
    robot, workspace, nominal, offset, spec, config = task
    try:
        return commands_from_constrained_model(nominal, offset, ControllerResponseModel(robot, workspace), spec, config)
    except ControllerInverseFailure as error:
        return None, error.receipt


def ordered_conversions(tasks, workers, *, worker=None):
    """Return logical order regardless of task completion order; spawn only."""
    worker = _inverse_worker if worker is None else worker
    if workers == 1:
        yield from map(worker, tasks)
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn'),
                                 initializer=_construction_cpu_only) as pool:
            yield from pool.map(worker, tasks)


def _construction_worker(pipe, robot, workspace, parity, nominal, offsets, config, output):
    """MuJoCo model compilation is isolated from the live simulator process."""
    try:
        _construction_cpu_only()
        from policy_refinement_controller_model import ControllerResponseModel
        model = ControllerResponseModel(robot, workspace)
        output = Path(output)
        (output / 'controller-model.xml').write_text(model.xml)
        check = model.verify_current_parity(parity)
        write_new(output / 'current-parity.json', check)
        if not check['passed']: raise ValueError('Current robot-model parity failed')
        result = []
        tasks = [(robot, workspace, nominal, offset, spec, config) for spec, offset in zip(refinement_specs(), offsets)]
        with (output / 'conversions.jsonl').open('x') as stream:
            for spec, (commands, receipt) in zip(refinement_specs(), ordered_conversions(tasks, config['construction_workers'])):
                slot = spec['slot']
                stream.write(json.dumps({'slot': slot, 'receipt': receipt}, allow_nan=False) + '\n'); stream.flush()
                result.append((commands, receipt))
        np.savez_compressed(output / 'proposed-bank.npz',
            commands=np.stack([c if c is not None else np.zeros_like(nominal) for c, _ in result]),
            has_commands=np.asarray([c is not None for c, _ in result]))
        pipe.send(('ok', result))
    except BaseException:
        pipe.send(('error', traceback.format_exc()))
    finally:
        pipe.close()


class RelativeScoringExtension:
    """Append frozen paired and absolute heads before any outcome execution."""
    def __init__(self, original, relative):
        self.original, self.relative = original, relative

    def score(self, prefix_path, observation, commands, **kwargs):
        scored = self.original.score(prefix_path, observation, commands, **kwargs)
        extra = self.relative.score(scored)
        representatives = command_representatives(commands)
        for name in ('relative', 'absolute'):
            values = np.asarray(extra['scores_' + name])
            if values.shape != (18,) or not np.isfinite(values).all():
                raise ValueError('All finite relative-comparison score slots required')
            for slot, rep in enumerate(representatives):
                if values[slot].tobytes() != values[rep].tobytes():
                    raise ValueError('Identical commands changed relative-comparison score')
            scored['scores_' + name] = values.copy()
            scored['choices'][name] = int(np.argmax(values))
        if scored['scores_relative'][0] != 0:
            raise ValueError('Nominal improvement must be exactly zero')
        scored['receipt']['relative_scorer'] = extra['receipt']
        return scored


class RuntimeServices:
    """Native dependencies are lazy so orchestration tests use only doubles."""
    def __init__(self, config, bundle, device):
        from preflight_visual_baselines import VisualSquare
        from policy_refinement_scoring import FrozenRefinementScorer
        from policy_refinement_platform import load_platform_static
        self.config, self.bundle = config, Path(bundle)
        self.path = lambda key: Path(config['paths'][key]) if Path(config['paths'][key]).is_absolute() else self.bundle / config['paths'][key]
        self.platform = load_platform_static(self.bundle)
        self.scorer = FrozenRefinementScorer(self.path('encoder_source'), self.path('encoder_checkpoint'), self.path('frozen_bundle'), device)
        self.policy = self.scorer.native_policy
        if config.get('schema') == 'dml-relative-refinement-v1':
            from relative_refinement_scorer import FrozenRelativeScorer
            relative = FrozenRelativeScorer(self.path('relative_model_bundle'),
                                             config['relative_model_manifest_sha256'])
            self.scorer = RelativeScoringExtension(self.scorer, relative)
        self.env = VisualSquare()
        self.farms = {}

    def farm(self, lanes):
        from mulligan_runtime import Farm
        if lanes not in self.farms: self.farms[lanes] = Farm(lanes)
        return self.farms[lanes]

    def build(self, snapshot, nominal, output):
        from diagnose_refinement_controller import causal_robot_metadata, static_workspace_metadata, current_controller_parity_metadata, static_passive_metadata
        from gtdynamics_refinement_backend import geometry_from_mujoco_receipt, causal_refinement_bank, DEFAULT_WEIGHTS
        from policy_refinement_constrained_inverse import CONSTRAINED_BUDGET
        from policy_refinement_platform import verify_live_static
        cfg = self.config
        if (cfg['bridge'] != 'causal_constrained_native_dynamics_inverse'
                or DEFAULT_WEIGHTS != cfg['planner_weights'] or CONSTRAINED_BUDGET != cfg['controller_model']['inverse_budget']):
            raise ValueError('Frozen numerical settings changed')
        self.env.restore(snapshot)
        ctrl = self.env.raw.robots[0].part_controllers['right']
        if (ctrl.input_type, ctrl.input_ref_frame, ctrl._goal_update_mode) != (
                cfg['controller_input_type'], cfg['controller_reference_frame'], cfg['controller_goal_update_mode']):
            raise ValueError('Native controller contract changed')
        np.testing.assert_array_equal(ctrl.output_max[:3], cfg['translation_scale_m'])
        np.testing.assert_array_equal(ctrl.output_min[:3], -np.asarray(cfg['translation_scale_m']))
        geometry_receipt = read(self.path('geometry_receipt'))
        np.testing.assert_array_equal(ctrl.origin_pos, geometry_receipt['controller']['origin_pos'])
        np.testing.assert_array_equal(ctrl.origin_ori, geometry_receipt['controller']['origin_ori'])
        robot = causal_robot_metadata(self.env, snapshot['source'])
        workspace = static_workspace_metadata(self.env)
        passive = static_passive_metadata(self.env)
        parity = current_controller_parity_metadata(self.env)
        output.mkdir()
        write_new(output / 'robot.json', robot); write_new(output / 'workspace.json', workspace)
        write_new(output / 'parity-input.json', parity)
        write_new(output / 'static-passive.json', passive)
        # Preserve the live inputs even if identity fails, before any planner runs.
        (output / 'native-model.xml').write_text(self.env.raw.sim.model.get_xml())
        identity = verify_live_static(self.env, self.platform, workspace=workspace, passive=passive)
        write_new(output / 'platform-identity.json', identity)
        write_new(output / 'snapshot-layout.json', {
            'nq': self.env.raw.sim.model.nq, 'nv': self.env.raw.sim.model.nv,
            'integration_spec': int(self.env.spec),
            'current_qpos': np.asarray(self.env.raw.sim.data.qpos).copy(),
            'current_qvel': np.asarray(self.env.raw.sim.data.qvel).copy(),
            'audit_only_not_converter_input': True})
        robot, workspace, parity = (read(output / filename) for filename in ('robot.json', 'workspace.json', 'parity-input.json'))
        geometry = geometry_from_mujoco_receipt(geometry_receipt)
        q0 = np.asarray([joint['q'] for joint in robot['joints'] if joint['name'].startswith('robot0_')])
        plans = causal_refinement_bank(geometry, q0, nominal, binary=self.path('gtdynamics_binary'))
        write_new(output / 'planner.json', plans)
        offsets = [np.zeros((7, 3))] + [np.asarray(p['optimized_offsets']) for p in plans['proposals']]
        np.savez_compressed(output / 'planned-offsets.npz', offsets=np.asarray(offsets))
        context = mp.get_context('spawn'); parent, child = context.Pipe()
        process = context.Process(target=_construction_worker, args=(child, robot, workspace, parity, nominal, offsets, cfg, output))
        process.start(); child.close()
        try:
            timeout = float(cfg['construction_worker_timeout_seconds'])
            if not parent.poll(timeout): raise TimeoutError('Isolated construction worker exceeded frozen wall budget')
            status, result = parent.recv()
            if status != 'ok': raise RuntimeError(result)
        finally:
            parent.close(); process.join(5)
            if process.is_alive(): process.terminate(); process.join()
        # Root nominal bypass must remain the exact original executable chunk.
        if not exact(result[0][0], nominal): raise ValueError('Raw nominal bypass changed')
        proposals = []
        for slot, (commands, receipt) in enumerate(result):
            good_plan = slot == 0 or planner_valid(plans['proposals'][slot - 1]['receipt'], cfg)
            proposals.append({'commands': commands, 'receipt': receipt,
                              'accepted': bool(receipt['passed'] and good_plan),
                              'rejection_reason': None if receipt['passed'] and good_plan else
                                  ('planner_gate' if not good_plan else receipt.get('rejection_reason', 'controller_conversion'))})
        return proposals

    def rollout(self, farm, snapshot, commands, futures):
        from preflight_mulligan import rollout
        recorder = RecordingPolicy(self.policy)
        result = rollout(recorder, farm, snapshot, commands, futures, end_step=400, full=True)
        result['bank_queries'] = recorder.arrays(len(futures))
        return result

    def close(self):
        for farm in self.farms.values(): farm.close()
        self.env.renderer.close(); self.env.close()


class RecordingPolicy:
    """Retain native continuation queries without extra model evaluations."""
    def __init__(self, policy):
        self.policy, self.queries = policy, []

    def bank(self, observations, seeds, n=32):
        if n != 32: raise ValueError('Continuation policy must remain N32')
        bank = self.policy.bank(observations, seeds, n=n)
        self.queries.append({'inputs': np.asarray(observations, dtype=np.float32),
            'seeds': np.asarray(seeds, dtype=np.int64), 'choices': bank['choices'].copy(),
            'scores': bank['scores'].copy(), 'q_members': bank['q_members'].copy(),
            'selected_commands': bank['commands'][np.arange(len(seeds)), bank['choices']].copy(),
            'actor_noise_sha256': np.stack([np.frombuffer(bytes.fromhex(x), dtype=np.uint8) for x in bank['noise_sha256']])})
        return bank

    def arrays(self, lanes):
        shapes = {'inputs': (lanes, 23), 'seeds': (lanes,), 'choices': (lanes,),
                  'scores': (lanes, 32), 'q_members': (lanes, 32, 2),
                  'selected_commands': (lanes, 6, 7), 'actor_noise_sha256': (lanes, 32)}
        return {key: np.stack([q[key] for q in self.queries]) if self.queries else np.empty((0, *shape), dtype=
            np.int64 if key in ('seeds', 'choices') else np.uint8 if key == 'actor_noise_sha256' else np.float32)
            for key, shape in shapes.items()}


def _save_rollout(directory, label, result, futures):
    path = directory / f'{label}.npz'
    arrays = {}
    for lane, trace in enumerate(result['traces']):
        arrays.update({f'lane{lane}_{key}': value for key, value in trace.items()})
        arrays[f'lane{lane}_integration'] = result['integration'][lane]
    arrays.update({'query_' + key: value for key, value in result.get('bank_queries', {}).items()})
    rows = [{key: row[key] for key in ('success', 'step', 'final_state_sha256')} for row in result['rows']]
    record = {'futures': list(futures), 'rows': rows,
              **{key: result[key] for key in ('elapsed', 'inference_seconds', 'physics_seconds', 'queries')}}
    record.update(result.get('execution', {}))
    arrays['receipt_json'] = np.frombuffer(json.dumps(record, allow_nan=False).encode(), dtype=np.uint8)
    np.savez_compressed(path, **arrays)
    return record


def _compare_rollouts(a, b):
    if len(a['traces']) != len(b['traces']): raise ValueError('Replay lane count changed')
    for at, bt, ai, bi in zip(a['traces'], b['traces'], a['integration'], b['integration']):
        if at.keys() != bt.keys() or not all(exact(v, bt[k]) for k, v in at.items()) or not exact(ai, bi):
            raise ValueError('Full continuation replay/order differs')
    for ar, br in zip(a['rows'], b['rows']):
        if any(ar[k] != br[k] for k in ('success', 'step', 'final_state_sha256')):
            raise ValueError('Continuation replay outcomes differ')
    if a.get('bank_queries', {}).keys() != b.get('bank_queries', {}).keys() or not all(
            exact(value, b['bank_queries'][key]) for key, value in a.get('bank_queries', {}).items()):
        raise ValueError('Native continuation query replay differs')


def run_source(source, role, directory, config, identity, services, *, first_outcome=None, check_order=False):
    """Collect one complete bank with immutable decisions and exact deduplication."""
    engineering = role.startswith('engineering_')
    base_role = role.removeprefix('engineering_')
    if base_role not in ('dev', 'fresh'): raise ValueError('Unknown source role')
    if source not in config['sources']['engineering' if engineering else base_role]:
        raise ValueError('Source is outside its explicit frozen allocation')
    futures = config['futures'][base_role]
    directory = Path(directory)
    if directory.exists():
        if not (directory / 'complete.json').is_file(): raise RuntimeError('Incomplete source preserved; refusing overwrite')
        return verified_source(directory, config, source, role, futures)
    directory.mkdir(parents=True)
    started = time.monotonic()
    prefix = collect_prefix(source, base_role, directory / 'prefix', config, identity, services.env, services.policy)
    prefix_seconds = time.monotonic() - started
    if prefix['early_success']:
        if engineering: raise RuntimeError('Excluded engineering source succeeded early; cannot replace or profile it')
        write_new(directory / 'choice-lock.json', {'source': source, 'early_success': True,
            'post_decision_outcomes_started': False, 'pre_execution_hashes': files_under(directory)})
        np.savez_compressed(directory / 'outcomes.npz', success=np.ones((18, len(futures)), dtype=bool))
        construction_failures, unique = 0, 0
        times = {'prefix_seconds': prefix_seconds, 'construction_scoring_seconds': 0., 'outcome_seconds': 0.}
    else:
        snapshot = pickle.loads((directory / 'prefix/snapshot.pkl').read_bytes())
        with np.load(directory / 'prefix/prefix.npz') as p: observation = p['policy_inputs'][-1].copy()
        nominal = np.load(directory / 'prefix/nominal.npz')['commands'].copy()
        before = time.monotonic()
        proposals = services.build(snapshot, nominal, directory / 'construction')
        if len(proposals) != 18: raise ValueError('Missing logical construction slots')
        commands, rejection = [], []
        for slot, proposal in enumerate(proposals):
            accepted = proposal['accepted']
            command = proposal['commands'] if accepted else nominal.copy()
            if slot == 0 and (not accepted or not exact(command, nominal)): raise ValueError('Nominal construction must pass unchanged')
            if command is None or command.shape != (6, 7) or command.dtype != np.float32 or not np.isfinite(command).all() or np.any(np.abs(command) > 1):
                raise ValueError('Invalid emitted command bank')
            if not exact(command[:, 3:], nominal[:, 3:]): raise ValueError('Refinement changed rotation/gripper bytes')
            commands.append(command.copy())
            rejection.append({'slot': slot, 'construction_passed': accepted,
                'nominal_fallback': not accepted, 'rejection_reason': proposal['rejection_reason'], 'receipt': proposal['receipt']})
        bank = np.stack(commands)
        representatives = command_representatives(bank)
        write_new(directory / 'construction-receipts.json', rejection)
        np.savez_compressed(directory / 'executable-bank.npz', commands=bank, representatives=np.asarray(representatives))
        scored = services.scorer.score(directory / 'prefix/prefix.npz', observation, bank)
        arrays = {k: v for k, v in scored.items() if isinstance(v, np.ndarray)}
        np.savez_compressed(directory / 'scores.npz', **arrays)
        write_new(directory / 'score-receipt.json', scored['receipt'])
        choices = dict(scored['choices'])
        methods = ('native', 'foresight', 'fierce')
        if config.get('schema') == 'dml-relative-refinement-v1':
            methods += ('relative', 'absolute')
        for family, slots in {'endpoint': [0, 1, *range(2, 10)], 'bend': [0, 1, *range(10, 18)]}.items():
            for method in methods:
                values = np.asarray(scored['scores_' + method])[slots]
                choices[family + '_' + method] = slots[int(values.argmax() if method in ('native', 'relative', 'absolute') else values.argmin())]
        batch = services.policy.check_native_batch([observation] * len(futures), n=32)
        if not all(float(error) == 0 for error in batch.values()): raise ValueError('Native continuation batch parity failed')
        write_new(directory / 'native-batch-parity.json', {'lanes': len(futures), 'errors': batch, 'passed': True})
        lock = {'source': source, 'role': role, 'choices': choices, 'logical_slots': list(range(18)),
                'representatives': representatives, 'futures': list(futures),
                'fallback_policy': config['invalid_construction_policy'],
                'post_decision_outcomes_started': False, 'created_unix': time.time(),
                'pre_execution_hashes': files_under(directory)}
        write_new(directory / 'choice-lock.json', lock)
        construction_failures = sum(not item['construction_passed'] for item in rejection)
        if engineering and construction_failures:
            raise RuntimeError('Engineering requires every proposal to construct; no fallback execution permitted')
        farm = services.farm(len(futures))
        farm.call('reset', [(source,)] * len(futures))
        construction_seconds = time.monotonic() - before
        results, success, profiles = {}, np.zeros((18, len(futures)), dtype=bool), []
        before = time.monotonic()
        fixed_bytes = bytes_under(directory)
        def execute(command):
            execution = {'source': source, 'started_unix': time.time(),
                         'choice_lock_sha256': sha(directory / 'choice-lock.json')}
            result = services.rollout(farm, snapshot, command, futures)
            result['execution'] = {**execution, 'finished_unix': time.time()}
            return result
        for rep in sorted(set(representatives)):
            result = execute(bank[rep])
            _save_rollout(directory, f'outcome-{rep:02d}', result, futures)
            results[rep] = result
            profile = {'prefix_seconds': prefix_seconds, 'construction_scoring_seconds': construction_seconds,
                'outcome_seconds': result['elapsed'], 'outcome_executed_steps': sum(len(t['steps']) for t in result['traces']),
                'lanes': len(futures), 'prefix_construction_bytes': fixed_bytes,
                'outcome_bytes': (directory / f'outcome-{rep:02d}.npz').stat().st_size}
            profiles.append(profile)
            if first_outcome is not None:
                first_outcome(profile)
                first_outcome = None
        for slot, rep in enumerate(representatives): success[slot] = [row['success'] for row in results[rep]['rows']]
        if check_order:
            for rep in sorted(results, reverse=True):
                reverse = execute(bank[rep])
                _save_rollout(directory, f'reverse-{rep:02d}', reverse, futures)
                _compare_rollouts(results[rep], reverse)
            repeat = execute(bank[0])
            _save_rollout(directory, 'nominal-repeat', repeat, futures)
            _compare_rollouts(results[0], repeat)
        np.savez_compressed(directory / 'outcomes.npz', success=success)
        unique = len(results)
        times = {'prefix_seconds': prefix_seconds, 'construction_scoring_seconds': construction_seconds,
                 'outcome_seconds': time.monotonic() - before}
        write_new(directory / 'throughput.json', {'profiles': profiles, 'retained_bytes': bytes_under(directory)})
    result = {'complete': True, 'source': source, 'role': role, 'futures': list(futures),
              'config_sha256': canonical(config), 'early_success': prefix['early_success'], 'allocated': True,
              'construction_failures': construction_failures, 'unique_executable_chunks': unique,
              'logical_slots': 18, 'exact_replay_and_order': bool(check_order and not prefix['early_success']),
              'replay_status': ('not_applicable_early_success' if prefix['early_success'] else
                                'passed' if check_order else 'not_scheduled'), 'timings': times,
              'elapsed_seconds': time.monotonic() - started, 'files': files_under(directory)}
    write_new(directory / 'complete.json', result)
    return result


def quota_available(config):
    """Read this user's Lustre quota; never substitute global filesystem free."""
    query = subprocess.run(['lfs', 'quota', '-u', config['quota_user'], config['quota_mount']],
                           capture_output=True, text=True, timeout=30, check=True)
    tokens = query.stdout.replace('*', '').split()
    try:
        start = tokens.index(config['quota_mount']) + 1
        values = tokens[start:start + 8]
        used_bytes = int(values[0]) * 1024
        byte_limits = [int(value) * 1024 for value in values[1:3] if int(value) > 0]
        used_files = int(values[4]); file_limits = [int(value) for value in values[5:7] if int(value) > 0]
        if not byte_limits or not file_limits: raise ValueError('Missing finite quota limits')
    except (ValueError, IndexError) as error:
        raise ValueError('Cannot parse user byte/inode quotas; refusing resource assumption') from error
    return {'available_bytes': min(byte_limits) - used_bytes, 'available_inodes': min(file_limits) - used_files,
            'used_bytes': used_bytes, 'used_inodes': used_files, 'raw_lfs_quota': query.stdout,
            'checked_unix': time.time()}


def quota_for_run(config, run):
    value = quota_available(config)
    paths = list(Path(run).rglob('*'))
    value['run_used_bytes'] = sum(p.stat().st_size for p in paths if p.is_file())
    value['run_used_inodes'] = 1 + len(paths)
    return value


def project_resources(measurement, config, remaining_seconds, quota, *, engineering_banks=None, remaining_sources=None):
    """Worst logical banks, scaled from measured full pipeline and executed steps."""
    factor = float(config['conservative_runtime_factor'])
    if engineering_banks is None: engineering_banks = 2 * len(config['sources']['engineering'])
    sources = config['sources']['dev'] + config['sources']['fresh'] if remaining_sources is None else list(remaining_sources)
    replay_sources = len(set(sources) & set(config.get('order_check_sources', [])))
    horizon_scale = max(1., 340 * measurement['lanes'] / max(1, measurement['outcome_executed_steps']))
    one_outcome = measurement['outcome_seconds'] * horizon_scale
    one_source = measurement['prefix_seconds'] + measurement['construction_scoring_seconds'] + 18 * one_outcome
    science = len(sources) * one_source + replay_sources * 19 * one_outcome
    engineering = engineering_banks * (measurement['prefix_seconds'] + measurement['construction_scoring_seconds'] + 37 * one_outcome)
    seconds = factor * (science + engineering) + config['verification_reserve_seconds']
    source_bytes = measurement['prefix_construction_bytes'] + 18 * measurement['outcome_bytes'] * horizon_scale
    total_bytes = int(factor * (len(sources) * source_bytes + replay_sources * 19 * measurement['outcome_bytes'] * horizon_scale + engineering_banks *
        (measurement['prefix_construction_bytes'] + 37 * measurement['outcome_bytes'] * horizon_scale)))
    # Packed receipts/outcomes keep this conservative per-source file ceiling.
    inodes = len(sources) * 64 + replay_sources * 19 + engineering_banks * 84 + 128
    usable_bytes = min(quota['available_bytes'], config['storage_budget_bytes'] - quota.get('run_used_bytes', 0)) - config['storage_reserve_bytes']
    usable_inodes = min(quota['available_inodes'], config['storage_budget_inodes'] - quota.get('run_used_inodes', 0)) - config['storage_reserve_inodes']
    return {'passed': seconds <= remaining_seconds and total_bytes <= usable_bytes and inodes <= usable_inodes,
            'projected_seconds_including_reserve': seconds, 'remaining_seconds': remaining_seconds,
            'projected_retained_bytes': total_bytes, 'usable_quota_bytes': usable_bytes,
            'projected_inodes': inodes, 'usable_quota_inodes': usable_inodes,
            'full_horizon_scaling': horizon_scale, 'conservative_factor': factor,
            'science_sources': len(sources), 'fixed_cohort_sources': len(config['sources']['dev']) + len(config['sources']['fresh']),
            'development_sources': len(config['sources']['dev']), 'fresh_sources': len(config['sources']['fresh']),
            'scientific_order_check_sources': replay_sources,
            'logical_chunks_per_source': 18, 'engineering_banks_in_projection': engineering_banks,
            'includes_prefix_construction_scoring_outcomes': True, 'quota': quota, 'measurement': measurement}


def _path(config, bundle, key):
    path = Path(config['paths'][key]); return path if path.is_absolute() else Path(bundle) / path


def _passed(path):
    receipt = read(path)
    if 'frozen_controller_screen_passed' in receipt or 'independent_record_consistency_verified' in receipt:
        passed = (receipt.get('frozen_controller_screen_passed') is True
                  and receipt.get('independent_record_consistency_verified') is True)
    elif 'screen_passed' in receipt:
        passed = (receipt['screen_passed'] is True and receipt.get('nonzero_passed') == 32
                  and receipt.get('nonzero_required') == 32)
    else:
        passed = False
    if not passed:
        raise ValueError(f'Required verification did not pass: {path}')
    return sha(path)


def allocation_budget(config, allocation_start, allocation_end=None, prior_seconds=0):
    """Execution ceiling across attempts; the scientific protocol stays frozen."""
    total = config['runtime_budget_seconds']
    if not np.isfinite(prior_seconds) or not 0 <= prior_seconds < total:
        raise ValueError('Invalid prior allocation usage')
    end = allocation_start + total - prior_seconds if allocation_end is None else allocation_end
    if not np.isfinite([allocation_start, end]).all() or not 0 < end - allocation_start <= total - prior_seconds:
        raise ValueError('Allocation exceeds remaining original budget')
    return {'allocation_start_unix': allocation_start, 'allocation_deadline_unix': end,
            'prior_allocation_seconds': prior_seconds}


def prepare(run, config, bundle, allocation_start, allocation_end=None, prior_seconds=0):
    validate_protocol(config)
    budget = allocation_budget(config, allocation_start, allocation_end, prior_seconds)
    run = Path(run); run.mkdir(parents=True, exist_ok=True)
    if (run / 'run-lock.json').exists():
        lock = read(run / 'run-lock.json')
        if lock['config_sha256'] != canonical(config) or lock['allocation_start_unix'] != allocation_start:
            raise ValueError('Run lock/config/allocation identity changed')
        if any(lock.get(key, 0) != value for key, value in budget.items()):
            raise ValueError('Recorded allocation budget changed')
        for path, digest in lock['source_hashes'].items():
            if sha(path) != digest: raise ValueError(f'Frozen runner dependency changed: {path}')
        for path, digest in lock['staging_asset_hashes'].items():
            if sha(Path(bundle) / path) != digest: raise ValueError(f'Frozen staging asset changed: {path}')
        return lock
    if any((run / name).exists() for name in ('dev', 'fresh', 'engineering', 'protocol.json', 'collection-complete.json', 'completion.json')):
        raise ValueError('Scientific artifacts exist without a verified run lock; refusing overwrite')
    gates = {key: _passed(_path(config, bundle, key)) for key in ('local_gate_receipt', 'local_audit_receipt')}
    node_gates = {key: _passed(_path(config, bundle, key)) for key in ('node_gate_receipt', 'node_audit_receipt')}
    staging = Path(bundle).resolve()
    assets = {}
    def bind(path, expected=None):
        path = Path(path).resolve()
        if not path.is_relative_to(staging): raise ValueError('Runtime input is outside immutable staging root')
        actual = sha(path)
        if expected is not None and actual != expected: raise ValueError(f'Frozen asset changed: {path}')
        assets[str(path.relative_to(staging))] = actual
    submission = staging / 'submission-manifest.json'; bind(submission)
    submission_manifest = read(submission)
    frozen_path = _path(config, bundle, 'frozen_bundle') / 'manifest.json'
    bind(frozen_path, submission_manifest['frozen_model_bundle_manifest_sha256'])
    for manifest in (staging / 'pilot-inputs/manifest.json', frozen_path):
        bind(manifest)
        for relative, digest in read(manifest)['files'].items(): bind(manifest.parent / relative, digest)
    for key in ('geometry_receipt', 'workspace_receipt', 'passive_receipt', 'local_gate_receipt', 'local_audit_receipt', 'node_gate_receipt', 'node_audit_receipt', 'gtdynamics_binary', 'encoder_checkpoint'):
        bind(_path(config, bundle, key))
    bind(staging / 'pilot-inputs/platform-static.json')
    if config.get('schema') == 'dml-relative-refinement-v1':
        model_root = _path(config, bundle, 'relative_model_bundle')
        manifest = model_root / 'manifest.json'
        bind(manifest, config['relative_model_manifest_sha256'])
        model = read(manifest)
        if model.get('training_protocol') != config['relative_scorer_training']:
            raise ValueError('Execution protocol misdescribes the frozen training recipe')
        if (not model.get('training_complete') or model.get('development_source_ids') !=
                config['relative_scorer_training']['development_source_ids'] or
                model.get('evaluation_source_ids') != config['sources']['fresh']):
            raise ValueError('Trained scorer identities/freeze do not match fresh protocol')
        for relative, digest in model['files'].items():
            asset = (model_root / relative).resolve()
            if not asset.is_relative_to(model_root.resolve()):
                raise ValueError('Relative model artifact escapes its frozen bundle')
            bind(asset, digest)
    ignored_parts = {'.git', '.venv', '__pycache__', '.pytest_cache'}
    for tree in (staging / 'reference', _path(config, bundle, 'encoder_source')):
        if not tree.is_dir(): raise ValueError(f'Pinned executable source tree missing: {tree}')
        for path in sorted(tree.rglob('*')):
            parts = path.relative_to(tree).parts
            generated = (ignored_parts.intersection(parts) or parts[0] in {'build', 'dist', '.eggs'}
                         or any(part.endswith(('.egg-info', '.dist-info')) for part in parts))
            if path.is_file() and not generated: bind(path)
    files = ['scripts/run_policy_refinement_pilot.py', 'scripts/collect_policy_refinement.py',
             'scripts/policy_refinement_scoring.py', 'scripts/policy_refinement_controller_model.py',
             'scripts/policy_refinement_constrained_inverse.py', 'scripts/check_policy_refinement_controller.py',
             'scripts/gtdynamics_refinement_backend.py', 'scripts/diagnose_refinement_controller.py',
             'scripts/mulligan_runtime.py', 'scripts/preflight_mulligan.py',
             'scripts/preflight_visual_baselines.py', 'src/dml_pilot/policy_refinement.py']
    files += ['scripts/audit_policy_refinement_pilot.py', 'scripts/audit_policy_refinement.py',
              'scripts/audit_refinement_controller_model.py', 'scripts/audit_policy_refinement_engineering.py',
              'scripts/audit_mulligan_pilot.py', 'src/dml_pilot/paper_baselines/numpy_visual_heads.py',
              'src/dml_pilot/paper_baselines/visual_features.py', 'src/dml_pilot/paper_baselines/visual_world_model.py',
              'src/dml_pilot/paper_baselines/foresight.py', 'src/dml_pilot/paper_baselines/fierce_adaptation.py',
              'scripts/collect_visual_local.py', 'scripts/visual_fullbank_runtime.py',
              'scripts/policy_refinement_platform.py']
    if config.get('schema') == 'dml-relative-refinement-v1':
        files += ['scripts/relative_refinement_scorer.py', 'scripts/audit_relative_refinement.py']
    lock = {'schema': 'dml-refinement-run-v1', 'config_sha256': canonical(config),
            **budget,
            'source_hashes': {path: sha(path) for path in files}, 'local_gates': gates,
            'node_gates': node_gates, 'staging_asset_hashes': assets,
            'submission_manifest_sha256': sha(submission), 'dml_revision': submission_manifest['dml_revision'],
            'created_unix': time.time(), 'scientific_sources_started': False}
    write_new(run / 'protocol.json', config); write_new(run / 'run-lock.json', lock)
    return lock


def engineering(run, config, bundle, services, run_lock):
    output = Path(run) / 'engineering'; output.mkdir(exist_ok=True)
    gate_path = output / 'verification.json'
    if gate_path.exists():
        gate = read(gate_path)
        if gate['config_sha256'] != canonical(config) or not gate['passed']: raise ValueError('Invalid engineering receipt')
        for row in gate['sources']:
            verified_source(run / row['relative_path'], config, row['source'], row['role'], row['futures'])
        return gate
    node_gates = {key: _passed(_path(config, bundle, key)) for key in ('node_gate_receipt', 'node_audit_receipt')}
    measurements, records = [], []
    initial_gate = output / 'initial-runtime-gate.json'

    def preliminary(measurement):
        measurements.append(measurement)
        gate = project_resources(measurement, config, run_lock['allocation_deadline_unix'] - time.time(), quota_for_run(config, run))
        write_new(initial_gate, gate)
        if not gate['passed']: raise RuntimeError('Measured entire cohort cannot fit remaining allocation/user quota')

    for source in config['sources']['engineering']:
        for base in ('fresh', 'dev'):
            role = 'engineering_' + base
            directory = output / f'{source}-{base}'
            status(run, 'engineering', source=source, role=role, completed_engineering_banks=len(records))
            result = run_source(source, role, directory, config, config['mulligan_policy_sha256'], services,
                                first_outcome=preliminary if not initial_gate.exists() else None, check_order=True)
            records.append({**result, 'relative_path': str(directory.relative_to(run))})
    if not measurements:
        measurements = [read(initial_gate)['measurement']]
    gate = {'passed': True, 'config_sha256': canonical(config), 'sources': records,
            'node_controller_gate_hashes': node_gates, 'native_batch_layouts': [4, 8],
            'exact_full_horizon_replay_order': True, 'whole_bank_profile': measurements,
            'source_identity_note': 'Runtime prefixes generated natively on this node; saved-state controller validation is the separate node gate.',
            'scientific_sources_collected': 0}
    write_new(gate_path, gate)
    return gate


def runtime_gate(run, config, run_lock):
    run = Path(run); engineering_receipt = read(run / 'engineering/verification.json')
    if not engineering_receipt['passed']: raise ValueError('Engineering gate must pass first')
    profiles = [profile for row in engineering_receipt['sources']
                for profile in read(run / row['relative_path'] / 'throughput.json')['profiles']]
    # Maxima cover every measured excluded bank, padded to eight full lanes.
    # Combining maxima is conservative even when they arose from different slots.
    measured = {'prefix_seconds': max(p['prefix_seconds'] for p in profiles),
        'construction_scoring_seconds': max(p['construction_scoring_seconds'] for p in profiles),
        'outcome_seconds': max(p['outcome_seconds'] * 340 * 8 / max(1, p['outcome_executed_steps']) for p in profiles),
        'outcome_executed_steps': 340 * 8, 'lanes': 8,
        'prefix_construction_bytes': max(p['prefix_construction_bytes'] for p in profiles),
        'outcome_bytes': max(p['outcome_bytes'] * 340 * 8 / max(1, p['outcome_executed_steps']) for p in profiles)}
    gate = project_resources(measured, config, run_lock['allocation_deadline_unix'] - time.time(), quota_for_run(config, run), engineering_banks=0)
    gate['engineering_receipt_sha256'] = sha(run / 'engineering/verification.json')
    gate['config_sha256'] = canonical(config)
    path = run / 'runtime-gate.json'
    if path.exists():
        old = read(path)
        if old['config_sha256'] != canonical(config) or not old['passed']: raise ValueError('Invalid existing runtime gate')
        if not gate['passed']: raise RuntimeError('Remaining allocation/quota no longer fits the fixed cohort')
        return old
    write_new(path, gate)
    if not gate['passed']: raise RuntimeError('Fixed scientific cohort does not fit measured runtime/quota')
    return gate


def freeze_development(run, config):
    run = Path(run); files = {}
    (run / 'dev').mkdir(exist_ok=True)
    for source in config['sources']['dev']:
        path = run / 'dev' / str(source)
        verified_source(path, config, source, 'dev', config['futures']['dev'])
        files[str(source)] = sha(path / 'complete.json')
    lock = {'config_sha256': canonical(config), 'sources': list(config['sources']['dev']),
            'completed_source_sha256': files, 'settings_changed': False, 'added_methods': False,
            'constant_selector_fitted': False, 'created_unix': time.time()}
    path = run / 'development-lock.json'
    if path.exists():
        old = read(path)
        if old['config_sha256'] != lock['config_sha256'] or old['completed_source_sha256'] != files:
            raise ValueError('Development freeze changed')
        return old
    write_new(path, lock); return lock


def collect_role(run, role, config, services, run_lock):
    gate = read(run / 'runtime-gate.json')
    if not gate['passed'] or gate['config_sha256'] != canonical(config): raise ValueError('Runtime gate must pass before new IDs')
    if role == 'fresh': freeze_development(run, config)
    results, completed, verified = [], [], {}
    for check_role in ('dev', 'fresh'):
        for allocated in config['sources'][check_role]:
            path = run / check_role / str(allocated)
            if (path / 'complete.json').exists():
                verified[allocated] = verified_source(path, config, allocated, check_role, config['futures'][check_role])
                completed.append(allocated)
    for source in config['sources'][role]:
        if source in completed:
            results.append(verified[source])
            continue
        if time.time() >= run_lock['allocation_deadline_unix'] - config['verification_reserve_seconds']:
            raise TimeoutError('Allocation verification reserve reached; no new source may start')
        quota = quota_for_run(config, run)
        if quota['available_bytes'] <= config['storage_reserve_bytes'] or quota['available_inodes'] <= config['storage_reserve_inodes']:
            raise RuntimeError('User quota reserve reached; no new source may start')
        remaining = [s for r in ('dev', 'fresh') for s in config['sources'][r] if s not in completed]
        current_gate = project_resources(gate['measurement'], config,
            run_lock['allocation_deadline_unix'] - time.time(), quota, engineering_banks=0, remaining_sources=remaining)
        if not current_gate['passed']:
            raise RuntimeError('Remaining full cohort no longer fits measured allocation/user quota')
        status(run, 'collection', role=role, source=source, completed_scientific_sources=len(completed))
        results.append(run_source(source, role, run / role / str(source), config,
            config['mulligan_policy_sha256'], services, check_order=source in config.get('order_check_sources', [])))
        completed.append(source)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True); parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--bundle', type=Path, required=True); parser.add_argument('--device', choices=['cpu', 'cuda', 'mps'], default='cuda')
    parser.add_argument('--allocation-start-unix', type=float, required=True)
    parser.add_argument('--allocation-end-unix', type=float)
    parser.add_argument('--prior-allocation-seconds', type=float, default=0)
    parser.add_argument('--stage', choices=['prepare', 'engineering', 'runtime-gate', 'dev', 'freeze-dev', 'fresh', 'all'], default='all')
    args = parser.parse_args(); config = read(args.config)
    lock = prepare(args.run, config, args.bundle, args.allocation_start_unix,
                   args.allocation_end_unix, args.prior_allocation_seconds)
    status(args.run, 'prepared', config_sha256=canonical(config))
    if args.stage == 'prepare': return
    if args.stage == 'freeze-dev': freeze_development(args.run, config); return
    if args.stage == 'runtime-gate': runtime_gate(args.run, config, lock); return
    services = RuntimeServices(config, args.bundle, args.device)
    try:
        if args.stage in ('engineering', 'all'): engineering(args.run, config, args.bundle, services, lock)
        if args.stage == 'all': runtime_gate(args.run, config, lock)
        if args.stage in ('dev', 'all'): collect_role(args.run, 'dev', config, services, lock)
        if args.stage == 'all': freeze_development(args.run, config)
        if args.stage in ('fresh', 'all'):
            collect_role(args.run, 'fresh', config, services, lock)
            receipt = {'collection_complete': True, 'all_allocated_ids': config['sources'],
                       'config_sha256': canonical(config), 'scientific_verification_complete': False,
                       'independent_audit_required': True, 'created_unix': time.time()}
            if not (args.run / 'collection-complete.json').exists(): write_new(args.run / 'collection-complete.json', receipt)
    finally:
        services.close()
    if args.stage in ('fresh', 'all'):
        status(args.run, 'independent_audit', completed_scientific_sources=len(config['sources']['dev']) + len(config['sources']['fresh']))
        report = args.run / 'independent-audit.json'
        if report.exists():
            raise RuntimeError('Prior independent audit preserved; do not overwrite its report')
        subprocess.run([sys.executable, 'scripts/audit_policy_refinement_pilot.py', '--run', str(args.run),
                        '--bundle', str(args.bundle), '--report', str(report)], check=True)
        audit = read(report)
        if audit.get('passed') is not True or audit.get('scientific_verification_complete') is not True:
            raise RuntimeError('Independent scientific audit did not pass')
        write_new(args.run / 'completion.json', {'complete': True, 'workflow_state': 'complete',
            'scientific_verification_complete': True, 'independent_audit_sha256': sha(report),
            'config_sha256': canonical(config), 'all_allocated_ids': config['sources'], 'created_unix': time.time()})
        status(args.run, 'complete', state='complete', passed=True, scientific_verification_complete=True,
               independent_audit_sha256=sha(report), completed_scientific_sources=len(config['sources']['dev']) + len(config['sources']['fresh']))


if __name__ == '__main__':
    main()
