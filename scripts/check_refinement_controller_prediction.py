#!/usr/bin/env python3
"""Validate an imported mechanical predictor against held engineering traces.

Actual trajectories enter only this comparison, after independent prediction;
they are never inputs to the controller inverse or a fitting objective.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from policy_refinement_controller_model import ControllerResponseModel, osc_torque


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_json(path):
    return json.loads(Path(path).read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--metadata', type=Path, required=True)
    parser.add_argument('--screen', type=Path, required=True)
    parser.add_argument('--diagnosis', type=Path, required=True)
    parser.add_argument('--sources', type=int, nargs='+', default=[66990, 66991])
    parser.add_argument('--candidate-slots', type=int, nargs='*', default=[])
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if set(args.sources) != {66990, 66991} or len(args.sources) != 2:
        raise ValueError('only the two excluded engineering sources are allowed')
    if any(slot < 0 or slot >= 18 for slot in args.candidate_slots):
        raise ValueError('engineering candidate slots must be in 0..17')
    args.output.mkdir(parents=True, exist_ok=False)
    records = {}
    for source in args.sources:
        metadata = args.metadata / str(source)
        inputs = [metadata / 'causal-robot-dynamics.json',
                  metadata / 'static-workspace-collision.json']
        model = ControllerResponseModel(*(load_json(p) for p in inputs))
        actual_path = args.screen / str(source) / 'forward-00.npz'
        with np.load(actual_path) as archive:
            commands = archive['commands'].copy()
            actual = {k: archive[k].copy() for k in ('positions', 'orientations', 'joints')}
        # This call receives only static/current robot metadata and commands.
        prediction = model.predict(commands)
        # No actual trajectory is used until the independent prediction is done.
        position_error = np.linalg.norm(prediction.positions - actual['positions'], axis=1)
        relative = prediction.orientations @ actual['orientations'].transpose(0, 2, 1)
        orientation_error = np.arccos(np.clip((np.trace(relative, axis1=1, axis2=2) - 1) / 2, -1, 1))
        joint_error = np.max(abs(prediction.joint_positions - actual['joints']), axis=1)
        trace_path = args.diagnosis / str(source) / 'trace-00.npz'
        with np.load(trace_path) as archive:
            trace = {k: archive[k].copy() for k in archive.files}
        reconstructed = []
        for k in range(len(trace['q'])):
            reconstructed.append(osc_torque(
                mass_matrix=trace['arm_mass_matrix'][k],
                jacobian_position=trace['jacobian'][k, :3],
                jacobian_orientation=trace['jacobian'][k, 3:],
                position=trace['reference_pos'][k], orientation=trace['reference_ori'][k],
                linear_velocity=trace['reference_pos_vel'][k],
                angular_velocity=trace['reference_ori_vel'][k],
                goal_position=trace['goal_pos_world'][k],
                goal_orientation=model.R @ trace['goal_ori_base'][k],
                joint_positions=trace['q'][k], joint_velocities=trace['qdot'][k],
                initial_joint=model.initial_joint, compensation=trace['torque_compensation'][k],
                kp=trace['kp'][k], kd=trace['kd'][k], uncoupling=True))
        torque_error = float(abs(np.asarray(reconstructed) - trace['torque_requested']).max())
        current = model._fresh_data()
        passive_error = float(abs(current.qfrc_passive[model.arm_vids] - trace['qfrc_passive'][0]).max())
        parity_path = metadata / 'current-controller-parity.json'
        parity = model.verify_current_parity(load_json(parity_path))
        record = {
            'model_scope': model.mode, 'model_input_sha256': model.input_sha256,
            'current_parity': parity, 'current_passive_torque_max_abs_error_nm': passive_error,
            'native_osc_formula_max_abs_error_nm': torque_error,
            'position_error_m_by_knot': position_error.tolist(),
            'orientation_error_rad_by_knot': orientation_error.tolist(),
            'joint_error_rad_by_knot': joint_error.tolist(),
            'position_max_error_m': float(position_error.max()),
            'orientation_max_error_rad': float(orientation_error.max()),
            'joint_max_error_rad': float(joint_error.max()),
            'source_sha256': {str(p): digest(p) for p in [*inputs, actual_path, trace_path, parity_path]},
        }
        np.savez_compressed(args.output / f'{source}-paths.npz', commands=commands,
            predicted_positions=prediction.positions, actual_positions=actual['positions'],
            predicted_orientations=prediction.orientations, actual_orientations=actual['orientations'],
            predicted_joints=prediction.joint_positions, actual_joints=actual['joints'],
            predicted_velocities=prediction.joint_velocities, predicted_raw_torques=prediction.raw_torques,
            native_formula_torques=np.asarray(reconstructed))
        records[str(source)] = record
        if args.candidate_slots:
            candidates = {}
            for slot in args.candidate_slots:
                path = args.screen / str(source) / f'forward-{slot:02d}.npz'
                with np.load(path) as archive:
                    commands = archive['commands'].copy()
                    truth = {k: archive[k].copy() for k in ('positions', 'orientations', 'joints')}
                predicted = model.predict(commands)
                relative = predicted.orientations @ truth['orientations'].transpose(0, 2, 1)
                angles = np.arccos(np.clip((np.trace(relative, axis1=1, axis2=2) - 1) / 2, -1, 1))
                candidates[str(slot)] = {
                    'archive_sha256': digest(path),
                    'position_max_error_m': float(np.linalg.norm(predicted.positions-truth['positions'],axis=1).max()),
                    'orientation_max_error_rad': float(angles.max()),
                    'joint_max_error_rad': float(abs(predicted.joint_positions-truth['joints']).max()),
                }
                np.savez_compressed(args.output / f'{source}-candidate-{slot:02d}.npz', commands=commands,
                    predicted_positions=predicted.positions, actual_positions=truth['positions'],
                    predicted_orientations=predicted.orientations, actual_orientations=truth['orientations'],
                    predicted_joints=predicted.joint_positions, actual_joints=truth['joints'])
            record['candidate_trajectory_diagnostics'] = candidates
    receipt = {
        'schema': 'dml-controller-prediction-diagnostic-v1',
        'actual_trajectories_used_as_model_inputs': False, 'actual_simulation_steps': 0,
        'excluded_engineering_sources': args.sources,
        'physical_gate_pass_claimed': False,
        'interpretation': 'Trajectory errors are a mechanical model diagnostic, not a replacement for the unchanged physical gate.',
        'predictor_source_sha256': digest(Path(__file__).with_name('policy_refinement_controller_model.py')),
        'records': records,
    }
    (args.output / 'verification.json').write_text(json.dumps(receipt, indent=2, allow_nan=False) + '\n')
    print(json.dumps({s: {k: v for k, v in r.items() if k.endswith(('error_m', 'error_rad', 'error_nm'))}
                      for s, r in records.items()}, indent=2))


if __name__ == '__main__':
    main()
