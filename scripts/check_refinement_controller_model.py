"""Full excluded-state check of a causal, model-based command conversion.

All bank construction precedes actual execution. A rejected construction is
retained as a failed slot, never silently replaced or executed as a valid bank.
The physical evaluator and thresholds are the original frozen engineering gate.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing
from pathlib import Path
import pickle
import shutil
import time

import numpy as np

from dml_pilot.policy_refinement import refinement_specs, requested_offsets
from check_policy_refinement_controller import physical_rollout, evaluate
from diagnose_refinement_controller import (
    causal_robot_metadata, static_workspace_metadata, current_controller_parity_metadata, static_passive_metadata,
)
from policy_refinement_controller_model import ControllerResponseModel, ControllerInverseFailure, INVERSE_BUDGET
from policy_refinement_constrained_inverse import commands_from_constrained_model, CONSTRAINED_BUDGET
from gtdynamics_refinement_backend import geometry_from_mujoco_receipt, causal_refinement_bank, DEFAULT_WEIGHTS


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def exact(a, b):
    return a.shape == b.shape and a.dtype.str == b.dtype.str and a.tobytes() == b.tobytes()


def write(path, value):
    def convert(x):
        if isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, np.generic):
            return x.item()
        raise TypeError(type(x).__name__)
    Path(path).write_text(json.dumps(value, indent=2, default=convert, allow_nan=False) + '\n')


def construct(model, nominal, offset, spec, config):
    try:
        if config['bridge'] == 'causal_constrained_native_dynamics_inverse':
            return commands_from_constrained_model(nominal, offset, model, spec, config)
        return model.convert(nominal, offset)
    except ControllerInverseFailure as error:
        return None, error.receipt


def construction_worker(task):
    robot, workspace, nominal, offset, spec, config = task
    return construct(ControllerResponseModel(robot, workspace), nominal, offset, spec, config)


def model_receipt_worker(task):
    robot, workspace, parity = task
    model = ControllerResponseModel(robot, workspace)
    return model.xml, model.verify_current_parity(parity)


def archive_sources(archive, config_path, original_path, config, binary):
    """Lock the controller and planner implementation before any execution."""
    files = [Path(__file__), Path('scripts/policy_refinement_controller_model.py'),
             Path('scripts/policy_refinement_constrained_inverse.py'),
             Path('scripts/check_policy_refinement_controller.py'), Path('scripts/diagnose_refinement_controller.py'),
             Path('scripts/gtdynamics_refinement_backend.py'), Path('src/dml_pilot/policy_refinement.py'),
             Path('scripts/mulligan_runtime.py'), Path('scripts/visual_fullbank_runtime.py'),
             Path('cpp/gtdynamics_refinement/main.cpp'), Path('cpp/gtdynamics_refinement/CMakeLists.txt'),
             Path(config_path), Path(original_path), Path(config['geometry_receipt']),
             Path(config['parent_run']) / 'protocol.json', Path(binary)]
    assert len({p.name for p in files}) == len(files), 'Archive name collision'
    hashes = {str(p): sha(p) for p in files}
    for p in files:
        shutil.copy2(p, Path(archive) / p.name)
    return hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    cfg = read(args.config)
    assert 1 <= args.workers <= 8
    original_path = Path('configs/policy_refinement_engineering_gtdynamics_2026-12-01.json')
    original = read(original_path)
    # Allow only the explicitly identified engineering bridge and its receipts to change.
    changed = {'bridge', 'response_model', 'prior_attempt', 'controller_model'}
    assert {k: v for k, v in cfg.items() if k not in changed} == {
        k: v for k, v in original.items() if k not in changed}
    inverse_budget = CONSTRAINED_BUDGET if cfg['bridge'] == 'causal_constrained_native_dynamics_inverse' else INVERSE_BUDGET
    assert cfg['controller_model']['inverse_budget'] == inverse_budget
    args.output.mkdir(parents=True, exist_ok=False)
    archive = args.output / 'source'; archive.mkdir()
    parent = Path(cfg['parent_run'])
    protocol = read(parent / 'protocol.json')
    specs = refinement_specs()
    geometry_receipt = read(cfg['geometry_receipt'])
    geometry = geometry_from_mujoco_receipt(geometry_receipt)
    assert DEFAULT_WEIGHTS == cfg['planner_weights']
    binary = Path('runs/policy-refinement-2026-12-01-engineering/dependencies/install/bin/gtdynamics_refinement')
    hashes = archive_sources(archive, args.config, original_path, cfg, binary)
    inputs = {str(s): {n: sha(parent / 'inputs' / str(s) / n)
                      for n in ['snapshot.pkl', 'bank.npz', 'choice.json']} for s in cfg['sources']}
    write(args.output / 'lock.json', {
        'schema': 'dml-controller-model-screen-v1', 'created_unix': time.time(),
        'config': cfg, 'specs': specs, 'source_hashes': hashes, 'input_hashes': inputs,
        'physical_criteria_unchanged': True, 'scientific_submission_authorized_by_this_screen': False,
        'runtime': {'numpy': np.__version__, 'construction_workers': args.workers, 'fresh_model_per_candidate': True},
    })
    from visual_fullbank_runtime import PortableSquare
    env = PortableSquare(protocol['model_portability'])
    source_results = []
    static_identity = None
    passive_identity = None
    try:
        for source in cfg['sources']:
            sd = args.output / str(source); sd.mkdir()
            inp = parent / 'inputs' / str(source)
            snapshot = pickle.loads((inp / 'snapshot.pkl').read_bytes())
            native = np.load(inp / 'bank.npz', allow_pickle=False)
            choice = read(inp / 'choice.json')
            selected = int(np.argmax(native['q_members'][0].min(axis=1)))
            assert selected == choice['choices']['mulligan_min_q32'] == int(native['choices'][0])
            nominal = native['commands'][0, selected].copy()
            env.reset(source); env.restore(snapshot)
            controller = env.raw.robots[0].part_controllers['right']
            assert controller.input_type == cfg['controller_input_type'] == 'delta'
            assert controller.input_ref_frame == cfg['controller_reference_frame'] == 'base'
            assert controller._goal_update_mode == cfg['controller_goal_update_mode'] == 'achieved'
            np.testing.assert_array_equal(controller.output_max[:3], cfg['translation_scale_m'])
            np.testing.assert_array_equal(controller.output_min[:3], -np.asarray(cfg['translation_scale_m']))
            np.testing.assert_array_equal(controller.origin_pos, geometry_receipt['controller']['origin_pos'])
            np.testing.assert_array_equal(controller.origin_ori, geometry_receipt['controller']['origin_ori'])
            robot = causal_robot_metadata(env, source)
            workspace = static_workspace_metadata(env)
            parity = current_controller_parity_metadata(env)
            write(sd / 'static-robot-passive.json', static_passive_metadata(env))
            passive_hash = sha(sd / 'static-robot-passive.json')
            if passive_identity is None:
                passive_identity = passive_hash
            assert passive_identity == passive_hash, 'Native passive mechanics cannot vary by source'
            write(sd / 'snapshot-layout.json', {
                'nq': env.raw.sim.model.nq, 'nv': env.raw.sim.model.nv,
                'integration_spec': int(env.spec),
                'current_qpos': np.asarray(env.raw.sim.data.qpos).copy(),
                'current_qvel': np.asarray(env.raw.sim.data.qvel).copy(),
                'audit_only_not_converter_input': True,
            })
            for name, value in [('causal-robot-dynamics.json', robot), ('static-workspace-collision.json', workspace),
                                ('current-controller-parity.json', parity)]:
                write(sd / name, value)
            # Feed the exact portable receipts into the model, not live NumPy views.
            robot = read(sd / 'causal-robot-dynamics.json')
            workspace = read(sd / 'static-workspace-collision.json')
            parity = read(sd / 'current-controller-parity.json')
            static_hash = sha(sd / 'static-workspace-collision.json')
            if static_identity is None:
                static_identity = static_hash
            assert static_identity == static_hash, 'Static workspace cannot vary by source'
            # MuJoCo XML serialization retains process-global compiler state.
            # Never compile the isolated predictor in the live native-env process.
            with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context('spawn')) as check_pool:
                model_xml, parity_check = check_pool.submit(model_receipt_worker, (robot, workspace, parity)).result()
            (sd / 'controller-model.xml').write_text(model_xml)
            write(sd / 'model-parity.json', parity_check)
            assert parity_check['passed']
            q0 = np.asarray([j['q'] for j in robot['joints'] if j['name'].startswith('robot0_')])
            limits = np.asarray([j['range'] for j in robot['joints'] if j['name'].startswith('robot0_')])
            ctr = {'joint_limits': limits, 'input_type': controller.input_type,
                   'input_ref_frame': controller.input_ref_frame, 'goal_update_mode': controller._goal_update_mode}
            for name in ['kp', 'kd', 'origin_pos', 'origin_ori', 'input_min', 'input_max', 'output_min', 'output_max']:
                ctr[name] = np.asarray(getattr(controller, name)).copy()
            write(sd / 'controller.json', ctr)
            plans = causal_refinement_bank(geometry, q0, nominal)
            write(sd / 'planner.json', plans)
            offsets = [np.zeros((7, 3))] + [np.asarray(p['optimized_offsets']) for p in plans['proposals']]
            commands, conversions = [], []
            tasks = [(robot, workspace, nominal, offset, spec, cfg) for spec, offset in zip(specs, offsets)]
            construction_order = []
            with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context('spawn')) as pool:
                for spec, (command, receipt) in zip(specs, pool.map(construction_worker, tasks)):
                    commands.append(command); conversions.append(receipt)
                    write(sd / f'conversion-{spec["slot"]:02d}.json', receipt)
                    if command is not None:
                        np.save(sd / f'command-{spec["slot"]:02d}.npy', command)
                    print(json.dumps({'source': source, 'slot': spec['slot'], 'construction_passed': receipt['passed']}), flush=True)
                for slot, (again, receipt) in zip(range(17, -1, -1), pool.map(construction_worker, tasks[::-1])):
                    write(sd / f'conversion-reverse-{slot:02d}.json', receipt)
                    if again is not None:
                        np.save(sd / f'command-reverse-{slot:02d}.npy', again)
                    same = (again is None and commands[slot] is None) or (
                        again is not None and commands[slot] is not None and exact(again, commands[slot]))
                    construction_order.append({'slot': slot, 'commands_exact': same,
                                               'acceptance_exact': receipt['passed'] == conversions[slot]['passed']})
            np.savez_compressed(sd / 'requested-bank.npz', requested_offsets=np.asarray(offsets),
                                template_offsets=np.asarray([requested_offsets(s) for s in specs]))
            locked_files = [p for p in sd.iterdir() if p.is_file()]
            write(sd / 'choice-lock.json', {'locked_unix': time.time(), 'nominal_native_index': selected,
                'pre_execution_hashes': {p.name: sha(p) for p in locked_files},
                'construction_reverse_order': construction_order,
                'valid_slots': [s for s, r in enumerate(conversions) if r['passed']],
                'failed_constructions_remain_failed_slots': True, 'task_outcomes_used': False})
            observed = {}
            for slot, receipt in enumerate(conversions):
                if receipt['passed']:
                    observed[slot] = physical_rollout(env, snapshot, commands[slot])
                    np.savez_compressed(sd / f'forward-{slot:02d}.npz', **observed[slot])
            repeat = physical_rollout(env, snapshot, nominal)
            np.savez_compressed(sd / 'nominal-repeat.npz', **repeat)
            replay_exact = all(exact(repeat[k], observed[0][k]) for k in repeat)
            order_exact = True
            for slot in reversed(list(observed)):
                reverse = physical_rollout(env, snapshot, commands[slot])
                np.savez_compressed(sd / f'reverse-{slot:02d}.npz', **reverse)
                order_exact &= all(exact(reverse[k], observed[slot][k]) for k in reverse)
            rows = []
            for spec, offset, receipt in zip(specs, offsets, conversions):
                slot = spec['slot']
                if slot not in observed:
                    rows.append({'slot': slot, 'name': spec['name'], 'family': spec['family'],
                                 'passed': False, 'checks': {'construction_accepted': False},
                                 'metrics': None, 'conversion': receipt})
                    continue
                # The original evaluator's passed field represented command bounds.
                # Construction acceptance is recorded separately, without changing its thresholds.
                bounds = {'passed': bool(np.all(np.abs(commands[slot]) <= 1)),
                          'clipped': False, 'rotation_gripper_bytes_preserved': exact(commands[slot][:, 3:], nominal[:, 3:])}
                row = evaluate(spec, observed[slot], observed[0], offset, bounds, cfg, limits)
                row['conversion'] = receipt; row['family'] = spec['family']
                row['checks']['construction_accepted'] = receipt['passed']
                if slot:
                    plan = plans['proposals'][slot - 1]['receipt']
                    row['checks'].update(
                        planner_iteration_budget=not plan['iteration_cap_reached'],
                        planner_joint_limits=plan['max_joint_limit_violation_rad'] <= cfg['thresholds']['joint_limit_tolerance_rad'],
                        planner_position=max(plan['position_error_m']) <= cfg['planner_position_error_max_m'],
                        planner_orientation=max(plan['orientation_error_rad']) <= cfg['thresholds']['orientation_change_from_nominal_max_rad'],
                        planner_start_exact=plan['q0_exact'])
                row['passed'] = all(row['checks'].values())
                rows.append(row)
            construction_exact = all(all([r['commands_exact'], r['acceptance_exact']]) for r in construction_order)
            result = {'source': source, 'nominal_native_index': selected, 'rows': rows,
                      'nominal_replay_exact': replay_exact, 'reverse_order_exact': order_exact,
                      'construction_reverse_exact': construction_exact,
                      'passed': all(r['passed'] for r in rows) and replay_exact and order_exact and construction_exact}
            write(sd / 'verification.json', result); source_results.append(result)
    finally:
        env.close()
    for path, digest in hashes.items():
        assert sha(path) == digest, f'Code/input changed during screen: {path}'
    result = {'schema': 'dml-controller-model-screen-v1', 'sources': source_results,
              'screen_passed': all(s['passed'] for s in source_results),
              'nonzero_passed': sum(r['passed'] for s in source_results for r in s['rows'][2:]),
              'nonzero_required': 32, 'scientific_sources_collected': 0,
              'physical_criteria_unchanged': True}
    write(args.output / 'verification.json', result)
    print(json.dumps({k: v for k, v in result.items() if k != 'sources'}), flush=True)
    raise SystemExit(0 if result['screen_passed'] else 2)


if __name__ == '__main__':
    main()
