"""Excluded-state physical screen for policy-refinement OSC conversions.

Direct-template mode isolates command conversion from trajectory planning.
GTDynamics mode checks actual planned offsets. Neither certifies a scientific run.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import pickle
import shutil
import time

import numpy as np

from dml_pilot.policy_refinement import (
    commands_from_offsets, refinement_specs, requested_offsets, tracking_metrics,
)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def exact(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def write(path, data):
    def scalar(value):
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, np.ndarray):
            return value.tolist()
        raise TypeError(f'Unsupported JSON value: {type(value)}')
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False, default=scalar) + "\n")


def physical_rollout(env, snapshot, commands):
    """Measure independent FK on a copied state; never forward the live model."""
    import mujoco
    env.restore(snapshot)
    robot = env.raw.robots[0]
    controller = robot.part_controllers['right']
    model = env.raw.sim.model._model
    data = mujoco.MjData(model)
    site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, 'gripper0_right_grip_site')
    rotation = np.asarray(controller.origin_ori).copy()
    origin = np.asarray(controller.origin_pos).copy()
    qids = robot._ref_joint_pos_indexes
    positions, orientations, joints, integration = [], [], [], []

    def measure():
        state = env.integration().copy()
        mujoco.mj_setState(model, data, state, env.spec)
        mujoco.mj_forward(model, data)
        integration.append(state)
        positions.append(rotation.T @ (data.site_xpos[site] - origin))
        orientations.append(rotation.T @ data.site_xmat[site].reshape(3, 3))
        joints.append(data.qpos[qids].copy())

    measure()
    for command in commands:
        env.commands(command[None], full_trace=True)
        measure()
    return {"positions": np.asarray(positions), "orientations": np.asarray(orientations),
            "joints": np.asarray(joints), "integration": np.asarray(integration),
            "commands": commands.copy(), "terminal_step": np.asarray(env.raw.timestep)}


def evaluate(spec, measured, nominal, requested, conversion, cfg, joint_limits):
    metrics = tracking_metrics(measured['positions'], nominal['positions'], requested)
    relative_rot = measured['orientations'] @ nominal['orientations'].transpose(0, 2, 1)
    angles = np.arccos(np.clip((np.trace(relative_rot, axis1=1, axis2=2) - 1) / 2, -1, 1))
    q = measured['joints']
    violation = np.maximum(joint_limits[:, 0] - q, q - joint_limits[:, 1]).max()
    metrics.update(orientation_change_max_rad=float(angles.max()),
                   joint_limit_violation_max_rad=float(max(0, violation)))
    t = cfg['thresholds']
    checks = {'command_bounds': conversion['passed'],
              'rotation_gripper_bytes': conversion['rotation_gripper_bytes_preserved'],
              'six_commands_executed': int(measured['terminal_step']) == 66,
              'joint_limits': violation <= t['joint_limit_tolerance_rad'],
              'orientation_preserved': metrics['orientation_change_max_rad'] <= t['orientation_change_from_nominal_max_rad']}
    if spec['slot'] >= 2:
        allowance = t['position_numerical_allowance_m']
        checks.update(
            tracking_rms=metrics['error_rms_m'] <= t['relative_tracking_rms_error_max'] * metrics['requested_rms_m'] + allowance,
            projection_gain=t['projection_gain_min'] <= metrics['gain'] <= t['projection_gain_max'],
            off_axis=metrics['orthogonal_error_rms_m'] <= t['off_axis_rms_fraction_max'] * metrics['requested_rms_m'] + allowance,
        )
        if spec['family'] == 'endpoint':
            checks['endpoint_tracking'] = metrics['endpoint_error_m'] <= t['endpoint_relative_error_max'] * np.linalg.norm(requested[-1]) + allowance
        else:
            checks['bend_returns'] = metrics['endpoint_residual_m'] <= t['bend_final_offset_fraction_of_peak_max'] * metrics['requested_peak_m'] + allowance
    return {'slot': spec['slot'], 'name': spec['name'], 'conversion': conversion,
            'metrics': metrics, 'checks': checks, 'passed': all(checks.values())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('configs/policy_refinement_engineering_2026-12-01.json'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    args.output.mkdir(parents=True, exist_ok=False)
    parent = Path(cfg['parent_run'])
    protocol = json.loads((parent / 'protocol.json').read_text())
    specs = refinement_specs()
    lock = {'created_unix': time.time(), 'config': cfg, 'config_sha256': sha(args.config),
            'script_sha256': sha(__file__), 'core_sha256': sha('src/dml_pilot/policy_refinement.py'),
            'runtime_hashes': {p: sha(p) for p in ('scripts/mulligan_runtime.py', 'scripts/visual_fullbank_runtime.py')},
            'parent_protocol_sha256': sha(parent / 'protocol.json'),
            'specs': specs, 'purpose': 'controller conversion screen; excluded engineering only',
            'scientific_submission_authorized_by_this_screen': False,
            'input_hashes': {str(s): {n: sha(parent / 'inputs' / str(s) / n)
                for n in ('snapshot.pkl', 'bank.npz', 'choice.json')} for s in cfg['sources']}}
    write(args.output / 'lock.json', lock)
    archive = args.output / 'source'
    archive.mkdir()
    for path in (Path(__file__), Path('src/dml_pilot/policy_refinement.py'),
                 Path('scripts/mulligan_runtime.py'), Path('scripts/visual_fullbank_runtime.py'),
                 args.config, parent / 'protocol.json'):
        shutil.copy2(path, archive / path.name)
    planner_enabled = cfg.get('planner') == 'gtdynamics'
    if planner_enabled:
        from gtdynamics_refinement_backend import causal_refinement_bank, geometry_from_mujoco_receipt, DEFAULT_BINARY, DEFAULT_WEIGHTS
        geometry_path = Path(cfg['geometry_receipt'])
        geometry_receipt = json.loads(geometry_path.read_text())
        geometry = geometry_from_mujoco_receipt(geometry_receipt)
        assert DEFAULT_WEIGHTS == cfg['planner_weights'], 'Planner weights changed after engineering freeze'
        planner_paths = [geometry_path, DEFAULT_BINARY, Path('scripts/gtdynamics_refinement_backend.py'),
                         Path('cpp/gtdynamics_refinement/main.cpp'), Path('cpp/gtdynamics_refinement/CMakeLists.txt')]
        write(args.output / 'planner-lock.json', {'created_unix': time.time(),
            'hashes': {str(p): sha(p) for p in planner_paths}, 'weights': DEFAULT_WEIGHTS})
        for path in planner_paths:
            shutil.copy2(path, archive / path.name)
    from visual_fullbank_runtime import PortableSquare
    env = PortableSquare(protocol['model_portability'])
    records = []
    try:
        for source in cfg['sources']:
            sd = args.output / str(source)
            sd.mkdir()
            directory = parent / 'inputs' / str(source)
            choice = json.loads((directory / 'choice.json').read_text())
            snapshot = pickle.loads((directory / 'snapshot.pkl').read_bytes())
            assert choice['eligible'] and not choice['early_success']
            selected = int(choice['choices']['mulligan_min_q32'])
            nominal = np.load(directory / 'bank.npz')['commands'][0, selected].copy()
            env.reset(source)
            env.restore(snapshot)
            controller = env.raw.robots[0].part_controllers['right']
            for key, expected in (('input_type', 'delta'), ('input_ref_frame', 'base'), ('_goal_update_mode', 'achieved')):
                assert getattr(controller, key) == expected, (key, getattr(controller, key))
            np.testing.assert_array_equal(controller.output_max[:3], cfg['translation_scale_m'])
            bridge = commands_from_offsets
            bridge_kwargs = {}
            if cfg.get('bridge') == 'critical_response_inverse':
                from dml_pilot.policy_refinement import commands_from_offsets_response_model
                bridge = commands_from_offsets_response_model
                bridge_kwargs = {'stiffness': cfg['response_model']['stiffness'],
                                 'control_period': cfg['control_period_seconds'],
                                 'damping_ratio': cfg['response_model']['damping_ratio']}
                np.testing.assert_array_equal(controller.kp[:3], np.full(3, bridge_kwargs['stiffness']))
                np.testing.assert_allclose(controller.kd[:3], 2 * np.sqrt(controller.kp[:3]), rtol=0, atol=1e-12)
            model = env.raw.sim.model._model
            ids = env.raw.robots[0]._ref_joint_indexes
            limits = np.asarray(model.jnt_range[ids]).copy()
            write(sd / 'controller.json', {'joint_ids': np.asarray(ids).tolist(),
                'joint_limits': limits.tolist(), 'input_type': controller.input_type,
                'input_ref_frame': controller.input_ref_frame, 'goal_update_mode': controller._goal_update_mode,
                'kp': np.asarray(controller.kp).tolist(), 'kd': np.asarray(controller.kd).tolist(),
                'origin_pos': np.asarray(controller.origin_pos).tolist(),
                'origin_ori': np.asarray(controller.origin_ori).tolist(),
                'input_min': np.asarray(controller.input_min).tolist(),
                'input_max': np.asarray(controller.input_max).tolist(),
                'output_min': np.asarray(controller.output_min).tolist(),
                'output_max': np.asarray(controller.output_max).tolist()})
            offsets = [requested_offsets(s) for s in specs]
            requested = [x.copy() for x in offsets]
            plans = None
            if planner_enabled:
                np.testing.assert_array_equal(controller.origin_pos, geometry_receipt['controller']['origin_pos'])
                np.testing.assert_array_equal(controller.origin_ori, geometry_receipt['controller']['origin_ori'])
                q0 = np.asarray(env.raw.sim.data.qpos[env.raw.robots[0]._ref_joint_pos_indexes]).copy()
                plans = causal_refinement_bank(geometry, q0, nominal)
                write(sd / 'planner.json', plans)
                offsets = [offsets[0]] + [x['optimized_offsets'] for x in plans['proposals']]
            converted = [bridge(nominal, d, cfg['translation_scale_m'], **bridge_kwargs) for d in offsets]
            np.savez_compressed(sd / 'locked-bank.npz', commands=np.stack([x[0] for x in converted]),
                                requested_offsets=np.stack(offsets), template_offsets=np.stack(requested))
            write(sd / 'choice-lock.json', {'source': source, 'nominal_native_index': selected,
                'created_unix': time.time(), 'bank_sha256': sha(sd / 'locked-bank.npz'),
                'conversion': [x[1] for x in converted]})
            observed = []
            for slot, (commands, receipt) in enumerate(converted):
                if not receipt['passed']:
                    observed.append(None)
                    continue
                result = physical_rollout(env, snapshot, commands)
                np.savez_compressed(sd / f'forward-{slot:02d}.npz', **result)
                observed.append(result)
            repeated = physical_rollout(env, snapshot, nominal)
            np.savez_compressed(sd / 'nominal-repeat.npz', **repeated)
            nominal_exact = all(exact(v, repeated[k]) for k, v in observed[0].items())
            reverse_exact = []
            for slot in reversed(range(len(specs))):
                if observed[slot] is None:
                    reverse_exact.append(False)
                    continue
                result = physical_rollout(env, snapshot, converted[slot][0])
                np.savez_compressed(sd / f'reverse-{slot:02d}.npz', **result)
                reverse_exact.append(all(exact(v, result[k]) for k, v in observed[slot].items()))
            rows = [evaluate(s, observed[i], observed[0], offsets[i], converted[i][1], cfg, limits)
                    if observed[i] is not None else {'slot': i, 'name': s['name'], 'passed': False,
                        'conversion': converted[i][1], 'not_executed_reason': 'command_bounds', 'metrics': None,
                        'checks': {'command_bounds': False}}
                    for i, s in enumerate(specs)]
            if plans is not None:
                for row, proposal in zip(rows[1:], plans['proposals']):
                    receipt = proposal['receipt']
                    row['planner_receipt'] = receipt
                    row['checks'].update(
                        planner_iteration_budget=not receipt['iteration_cap_reached'],
                        planner_joint_limits=receipt['max_joint_limit_violation_rad'] <= cfg['thresholds']['joint_limit_tolerance_rad'],
                        planner_position=max(receipt['position_error_m']) <= cfg['planner_position_error_max_m'],
                        planner_orientation=max(receipt['orientation_error_rad']) <= cfg['thresholds']['orientation_change_from_nominal_max_rad'],
                        planner_start_exact=receipt['q0_exact'])
                    row['passed'] = all(row['checks'].values())
            record = {'source': source, 'nominal_native_index': selected,
                'nominal_replay_exact': nominal_exact, 'reverse_order_exact': all(reverse_exact),
                'rows': rows, 'passed': nominal_exact and all(reverse_exact) and all(r['passed'] for r in rows)}
            records.append(record)
            write(sd / 'verification.json', record)
            print(json.dumps({'source': source, 'passed': record['passed'], 'passed_slots': sum(r['passed'] for r in rows), 'slots': len(rows), 'replay_exact': nominal_exact, 'order_exact': all(reverse_exact)}), flush=True)
    finally:
        env.close()
    result = {'screen_passed': all(r['passed'] for r in records) and len(records) == len(cfg['sources']),
        'scientific_verification_complete': False, 'gtdynamics_enabled': planner_enabled,
        'sources': records, 'elapsed_seconds': time.time() - lock['created_unix'],
        'warning': 'Excluded-state engineering only. Scientific source/runtime/storage and provenance gates remain required.'}
    write(args.output / 'verification.json', result)
    raise SystemExit(0 if result['screen_passed'] else 2)


if __name__ == '__main__':
    main()
