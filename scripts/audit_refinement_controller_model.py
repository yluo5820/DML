"""Independent read-only audit of an excluded-state controller-model screen.

Physical acceptance is recomputed from raw records with the original frozen
gates. Model predictions are construction evidence, never task-success data.
The verifier does not rerun an optimizer or simulator and refuses overwrites.
"""
from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import pickle
import sys
import xml.etree.ElementTree as ET

import numpy as np

from audit_policy_refinement_engineering import (
    close, load, metrics, model_functions, planner_check, read,
    requested_template, same, sha,
)

ROOT = Path(__file__).resolve().parents[1]
ORIGINAL = ROOT / 'runs/policy-refinement-2026-12-01-engineering/gtdynamics-screen-01'
CONSTRAINED_ALGORITHMS = ('SLSQP', 'SLSQP_with_first_model_feasible_major_iterate')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def inventory(path):
    return {str(p.relative_to(path)): sha(p) for p in sorted(path.rglob('*'))
            if p.is_file()}


def unchanged_experiment(config, original):
    allowed = {'bridge', 'response_model', 'prior_attempt', 'controller_model'}
    require({k: v for k, v in config.items() if k not in allowed} ==
            {k: v for k, v in original.items() if k not in allowed}, 'Original experiment/gates changed')


def summarize_screen_rows(rows, source_ids=(66990, 66991)):
    expected = {(s, slot) for s in source_ids for slot in range(18)}
    keys = [(r['source'], r['slot']) for r in rows]
    require(len(keys) == len(set(keys)) and set(keys) == expected, 'All allocated source/slots required once')
    for row in rows:
        require(bool(row['passed']) == all(row['checks'].values()), 'Row acceptance differs from its gates')
        if row['metrics'] is None:
            require(row['checks'].get('construction_accepted') is False and not row['passed'],
                    'A missing physical record must remain a rejected construction')
    return dict(screen_passed=all(r['passed'] for r in rows),
                nonzero_passed=sum(bool(r['passed']) for r in rows if r['slot'] >= 2),
                nonzero_required=16*len(source_ids))


def controller_inputs(robot):
    """Reconstruct the declared hash inputs independently from the exporter."""
    require(robot['schema'] == 'dml-current-robot-dynamics-v1', 'Robot schema')
    option_keys = {'timestep', 'gravity', 'integrator', 'solver', 'iterations',
        'ls_iterations', 'tolerance', 'ls_tolerance', 'noslip_iterations',
        'noslip_tolerance', 'disableflags', 'enableflags', 'cone', 'jacobian',
        'impratio', 'density', 'viscosity', 'wind'}
    require(set(robot['simulator_options']) <= option_keys, 'Only native static simulator options allowed')
    joints = []
    for j in robot['joints']:
        item = {k: j[k] for k in ('id', 'name', 'bodyid', 'type', 'pos', 'axis',
                                  'range', 'limited', 'stiffness', 'margin')}
        item.update(qpos0=j['qpos_reference'], springref=j['qpos_spring'],
                    damping=j['dof']['damping'], armature=j['dof']['armature'],
                    frictionloss=j['dof']['frictionloss'], solreflimit=j['solref'],
                    solimplimit=j['solimp'], solreffriction=j['dof']['solref'],
                    solimpfriction=j['dof']['solimp'])
        joints.append(item)
    byid = {j['id']: j for j in joints}
    actuators = []
    for a in robot['actuators']:
        item = {k: a[k] for k in ('id', 'name', 'trntype', 'dyntype', 'gaintype',
                'biastype', 'gear', 'gainprm', 'biasprm', 'ctrllimited', 'ctrlrange',
                'forcelimited', 'forcerange')}
        item['joint_name'] = byid[a['trnid'][0]]['name']
        actuators.append(item)
    arm_names = [j['name'] for j in joints if j['name'].startswith('robot')]
    contract = robot['controller_contract']
    require(contract['interpolator_pos_is_none'] and contract['interpolator_ori_is_none']
            and contract['nullspace_joint_kp'] == 10, 'Controller contract')
    controller = {k: robot['controller'][k] for k in ('kp', 'kd', 'origin_pos',
                  'origin_ori', 'input_min', 'input_max', 'output_min', 'output_max')}
    controller.update({k: contract[k] for k in ('input_type', 'input_ref_frame',
                                             'goal_update_mode', 'uncoupling')})
    controller.update(control_period=1. / contract['control_frequency_hz'],
        eef_site_name='gripper0_right_grip_site', lite_physics=contract.get('lite_physics', True))
    bodies = []
    for b in robot['bodies']:
        item = {k: b[k] for k in ('id', 'name', 'pos', 'mass', 'inertia', 'ipos')}
        item.update(parent=b['parentid'], quat_wxyz=b['quat'], iquat_wxyz=b['iquat'])
        bodies.append(item)
    sites = [{**{k: s[k] for k in ('id', 'name', 'bodyid', 'pos')},
              'quat_wxyz': s['quat']} for s in robot['sites']]
    metadata = dict(bodies=bodies, joints=joints, actuators=actuators, sites=sites,
        option=robot['simulator_options'], controller=controller, arm_joint_names=arm_names,
        arm_actuator_names=[a['name'] for a in actuators if a['joint_name'] in arm_names],
        gripper_actuator_names=[a['name'] for a in actuators if a['joint_name'] not in arm_names])
    current = dict(joint_names=[j['name'] for j in robot['joints']],
        qpos=[j['q'] for j in robot['joints']], qvel=[j['qvel'] for j in robot['joints']],
        initial_joint=robot['controller']['initial_joint'],
        gripper_current_action=robot['gripper_current_action']['right'])
    return metadata, current


def physical_checks(m, slot, family, offset, commands, nominal, terminal_step, thresholds):
    t = thresholds
    checks = dict(command_bounds=bool(np.isfinite(commands).all() and (np.abs(commands) <= 1).all()),
        rotation_gripper_bytes=same(commands[:, 3:], nominal[:, 3:]),
        six_commands_executed=int(terminal_step) == 66,
        joint_limits=m['joint_limit_violation_max_rad'] <= t['joint_limit_tolerance_rad'],
        orientation_preserved=m['orientation_change_max_rad'] <= t['orientation_change_from_nominal_max_rad'])
    if slot >= 2:
        allowance, requested = t['position_numerical_allowance_m'], m['requested_rms_m']
        checks.update(tracking_rms=m['error_rms_m'] <= t['relative_tracking_rms_error_max'] * requested + allowance,
            projection_gain=t['projection_gain_min'] <= m['gain'] <= t['projection_gain_max'],
            off_axis=m['orthogonal_error_rms_m'] <= t['off_axis_rms_fraction_max'] * requested + allowance)
        if family == 'endpoint':
            checks['endpoint_tracking'] = m['endpoint_error_m'] <= t['endpoint_relative_error_max'] * np.linalg.norm(offset[-1]) + allowance
        else:
            checks['bend_returns'] = m['endpoint_residual_m'] <= t['bend_final_offset_fraction_of_peak_max'] * m['requested_peak_m'] + allowance
    return {k: bool(v) for k, v in checks.items()}


def verify_inverse(receipt, command, nominal, offsets, input_hash, xml_hash, budget, limits, fk,
                   config=None, spec=None):
    constrained = budget.get('algorithm') in CONSTRAINED_ALGORITHMS
    expected_bridge = ('causal_constrained_native_dynamics_inverse' if constrained
                       else 'causal_robot_dynamics_numerical_inverse')
    require(receipt['bridge'] == expected_bridge, 'Inverse method identity')
    if constrained:
        require(config is not None and spec is not None and receipt['physical_thresholds'] == config['thresholds']
                and receipt['spec'] == spec, 'Constrained inverse uses unchanged gates/spec')
    require(receipt['robot_input_sha256'] == input_hash and receipt['robot_xml_sha256'] == xml_hash,
            'Inverse input identity')
    request = hashlib.sha256(nominal.dtype.str.encode() + nominal.tobytes() +
                            offsets.astype(np.float64).tobytes() + input_hash.encode()).hexdigest()
    require(receipt['request_sha256'] == request, 'Inverse request hash')
    require(receipt['budget'] == budget and receipt['predictor_calls'] <= budget['max_predictor_calls'],
            'Fixed inverse budget')
    require(receipt['model_scope'] == 'robot_and_known_static_table'
            and receipt['known_static_table_geometry_used'], 'Declared static-table scope')
    for key in ('future_actual_observations_used', 'dynamic_object_geometry_or_state_used',
                'observed_contact_points_or_forces_used', 'physical_tracking_verified', 'clipped'):
        require(receipt[key] is False, 'Forbidden input or scope: ' + key)
    require(receipt['fixed_commands_before_scoring'] and receipt['rotation_gripper_bytes_preserved'],
            'Command protection declarations')
    if command is None:
        require(receipt['passed'] is False and bool(receipt['rejection_reason']), 'Missing command without failure')
        return {'construction_passed': False, 'request_sha256_reconstructed': request,
                'rejection_reason': receipt['rejection_reason'], 'model_prediction_recomputed': False}
    require(command.shape == (6, 7) and command.dtype == nominal.dtype
            and np.isfinite(command).all() and (np.abs(command) <= 1).all(), 'Executable command contract')
    require(same(command[:, 3:], nominal[:, 3:]), 'Protected command bytes')
    if receipt['zero_offset_bypass']:
        require(not np.any(offsets) and same(command, nominal) and receipt['predictor_calls'] == 0,
                'Exact zero-offset bypass')
        require(receipt['passed'] and receipt['nominal_bytes_preserved'], 'Bypass acceptance')
        return {'construction_passed': True, 'zero_offset_bypass': True,
                'request_sha256_reconstructed': request, 'model_prediction_recomputed': False}
    digest = hashlib.sha256(command.dtype.str.encode() + command.tobytes()).hexdigest()
    require(receipt['emitted_commands_sha256'] == digest, 'Emitted command hash')
    trace = receipt['optimizer_trace']
    require(trace[-1]['kind'] == 'emitted_command_verification'
            and same(np.asarray(trace[-1]['commands_xyz']).reshape(6, 3).astype(command.dtype), command[:, :3]),
            'Emitted command must be the verified final trace call')
    require([r['call'] for r in trace] == list(range(1 if constrained else 2, receipt['predictor_calls'] + 1)), 'Predictor call trace')
    p0, p1 = np.asarray(receipt['predicted_nominal_positions']), np.asarray(receipt['predicted_candidate_positions'])
    error = p1[1:] - p0[1:] - offsets[1:]
    close(float(abs(error).max()), receipt['predicted_tracking_max_abs_error_m'])
    close(float((error.ravel() @ error.ravel())), trace[-1]['squared_error_m2'])
    R0, R1 = np.asarray(receipt['predicted_nominal_orientations']), np.asarray(receipt['predicted_candidate_orientations'])
    relative = R1 @ R0.transpose(0, 2, 1)
    angles = np.arccos(np.clip((np.trace(relative, axis1=1, axis2=2) - 1) / 2, -1, 1))
    q = np.asarray(receipt['predicted_candidate_joint_positions'])
    require(p0.shape == p1.shape == (7, 3) and R0.shape == R1.shape == (7, 3, 3)
            and q.shape == (7, 7) and all(np.isfinite(a).all() for a in (p0, p1, R0, R1, q)),
            'Recorded model trajectory shapes/finite')
    predicted_poses = np.asarray([fk(joints) for joints in q])
    close(predicted_poses[:, :3, 3], p1); close(predicted_poses[:, :3, :3], R1)
    violation = float(np.maximum(np.maximum(limits[:, 0] - q, q - limits[:, 1]), 0).max())
    if constrained:
        candidate = dict(positions=p1, orientations=R1, joints=q)
        reference = dict(positions=p0, orientations=R0)
        predicted_metrics = metrics(candidate, reference, offsets, limits)
        for key, value in predicted_metrics.items():
            if value is None:
                require(receipt['predicted_physical_metrics'][key] is None, 'Null predicted physical metric')
            else:
                close(value, receipt['predicted_physical_metrics'][key])
        checks = physical_checks(predicted_metrics, spec['slot'], spec['family'], offsets,
                                 command, nominal, 66, config['thresholds'])
        if budget['algorithm'] == 'SLSQP_with_first_model_feasible_major_iterate':
            reason = receipt['termination_reason']
            require(reason in ('model_feasible', 'optimizer_converged', 'optimizer_failure')
                    and receipt['optimality_claimed'] is False, 'Honest feasibility termination scope')
            require(0 <= receipt['major_iterations'] <= budget['max_iterations'], 'Major-iteration budget')
            if reason == 'model_feasible':
                require(receipt['optimizer_success'] is False and receipt['optimizer_status'] == -100
                        and 1 <= receipt['major_iterations'] == receipt['iterations'], 'Feasibility is not solver convergence')
            elif reason == 'optimizer_converged':
                require(receipt['optimizer_success'] is True and receipt['optimizer_status'] == 0,
                        'Convergence status mismatch')
            else:
                require(receipt['optimizer_success'] is False and receipt['optimizer_status'] not in (0, -100),
                        'Failed solver status mismatch')
            checks['solver_termination_valid'] = bool(receipt['optimizer_success'] or reason == 'model_feasible')
        else:
            checks['optimizer_converged'] = bool(receipt['optimizer_success'])
        search_angle = config['thresholds']['orientation_change_from_nominal_max_rad'] * budget['orientation_constraint_fraction_of_physical_limit']
        cosine = (np.trace(relative[1:], axis1=1, axis2=2) - 1) / 2
        joint_tol = config['thresholds']['joint_limit_tolerance_rad'] * budget['joint_tolerance_fraction_of_physical_limit']
        constraint = np.concatenate([(cosine - np.cos(search_angle)) / (1 - np.cos(search_angle)),
            ((q[1:] - limits[:, 0] + joint_tol) / (limits[:, 1] - limits[:, 0])).ravel(),
            ((limits[:, 1] + joint_tol - q[1:]) / (limits[:, 1] - limits[:, 0])).ravel()])
        close(float(constraint.min()), receipt['internal_constraint_min'])
        checks['emitted_constraints'] = bool(constraint.min() >= -budget['emitted_constraint_tolerance'])
        scale2 = float(np.mean(np.sum(offsets[1:]**2, axis=1)))
        close(float(np.mean(np.sum(error**2, axis=1)) / scale2), trace[-1]['normalized_position_error'])
        require(receipt['iterations'] <= budget['max_iterations'], 'Constrained iteration budget')
        require(all(r['completed'] for r in trace), 'Returned command has incomplete prediction calls')
    else:
        close(angles, receipt['predicted_orientation_change_rad'])
        close(violation, receipt['predicted_joint_limit_violation_rad'])
        checks = {'optimizer_converged': bool(receipt['optimizer_success']),
                  'predicted_tracking': bool(abs(error).max() <= budget['predicted_tracking_max_abs_error_m']),
                  'predicted_orientation': bool(angles.max() <= .01),
                  'predicted_joint_limits': bool(violation <= .001)}
        require(receipt['function_evaluations'] <= budget['max_function_evaluations'], 'Optimizer evaluation budget')
    require(receipt['construction_checks'] == checks and receipt['passed'] == all(checks.values()),
            'Construction acceptance must equal declared model-only gates')
    return {'construction_passed': bool(receipt['passed']), 'request_sha256_reconstructed': request,
            'emitted_command_hash_verified': True, 'construction_checks': checks,
            'predicted_tracking_max_abs_error_m': float(abs(error).max()),
            'predicted_orientation_change_max_rad': float(angles.max()),
            'model_prediction_recomputed': False}


def verify_backend_build(archive, original, build_path, verification_path):
    """Bind a platform-specific binary to the same pinned planner source."""
    build,check=read(build_path),read(verification_path)
    require(build['gtdynamics_revision']=='6e8347469d7619c963e9c6adfa597bd3c29f2482'
            and build['gtsam_revision']=='43ed4c07232375d5ac8ac9399e7f0f6cc09df453','Pinned upstream planner revisions')
    expected={
        'universal_robot/Joint.cpp':'7b922f458e9e78d443e961af196461768609458ca23c6f93f79e6e72e8635aa3',
        'universal_robot/Joint.h':'750db040eee2111e00607eaef2f292a50d731760957d3f29ccfb8f56ad61e70d',
        'universal_robot/Link.h':'8992152771cdcfc66eb11054e912b2ff4a1e52ce9fb8d357ac5f54144fcf0799',
        'universal_robot/RevoluteJoint.h':'3aecd46cf931704f702e4cfbd8088f17d351f9a988373098ad17c86a37e0598e',
        'utils/DynamicsSymbol.cpp':'4149af8832ab98389e36bc94e9d490c75236d90b67d3580401c7e6d039f96932',
        'utils/values.cpp':'73adaa934e05c6f5bd969117abef8baae81e17ff84d52ae2660d32d4bff6a83f',
        'utils/utils.cpp':'7a0a5d932557bef4c9e1787d0cc0f13028dee67bfb98b7ae3b0d32861dc21148',
        'factors/JointLimitFactorVector.h':'d195e5558ce407ff1151f54b430357d4b4142329e94cd39b2decbaadef7ad06c',
        'gpmp2/JointLimitCost.h':'0b437e6f3beab321c40f928c9eeb56fbdf63bc3b29b5a99d86ab820093e05361'}
    require(build['upstream_sources_sha256']==expected,'Pinned actual upstream source files')
    original_planner=read(original/'planner-lock.json')
    for name in ('cpp/gtdynamics_refinement/main.cpp','cpp/gtdynamics_refinement/CMakeLists.txt',
                 'scripts/gtdynamics_refinement_backend.py'):
        require(build['project_sources_sha256'][name]==original_planner['hashes'][name]
                ==sha(archive/Path(name).name),'Unchanged planner implementation: '+name)
    for name,digest in build['project_sources_sha256'].items():
        require(sha(ROOT/name)==digest,'Platform build dependency identity: '+name)
    binary=sha(archive/'gtdynamics_refinement')
    require(binary==build['binary_sha256'],'Actual archived platform binary')
    require(check['passed'] and check['neutral_exact'] and check['fk_configurations']==70
            and check['fk_max_matrix_abs_error']<2e-12
            and check['measured_site_max_position_abs_error_m']<2e-12
            and check['measured_site_max_rotation_abs_error']<2e-12
            and check['model_sha256']==sha(archive/'panda-model.json'),'Independent platform FK/neutral check')
    require(check['fixed_objective']==original_planner['weights'] and len(check['refinements'])==16,
            'Unchanged planner objective and both families')
    require(all(r['binary_sha256']==binary and r['weights']==original_planner['weights']
                and not r['iteration_cap_reached'] and max(r['position_error_m'])<1e-4
                and r['max_joint_limit_violation_rad']==0 for r in check['refinements']),
            'Platform engineering checks bound to actual binary')
    return {'platform':build['platform'],'binary_sha256':binary,
            'build_receipt_sha256':sha(build_path),'verification_sha256':sha(verification_path),
            'pinned_sources_verified':True,'independent_platform_fk_verified':True}


def verify(run, report, *, original_gate_reference=None, parent_run=None,
           backend_build_receipt=None, backend_verification=None):
    run, report = Path(run).resolve(), Path(report).resolve()
    if report.exists():
        raise FileExistsError('Preserve prior audit report: ' + str(report))
    before = inventory(run)
    original_path=Path(original_gate_reference).resolve() if original_gate_reference else ORIGINAL
    lock, original = read(run/'lock.json'), read(original_path/'lock.json')
    cfg, baseline = lock['config'], original['config']
    unchanged_experiment(cfg, baseline)
    require(cfg['sources'] == [66990, 66991] and lock['specs'] == original['specs'], 'Engineering cohort/slots')
    require(lock['physical_criteria_unchanged'] and not lock['scientific_submission_authorized_by_this_screen'], 'Scope')
    archive = run/'source'
    for path, digest in lock['source_hashes'].items():
        require(sha(archive/Path(path).name) == digest, 'Archived source mismatch: ' + path)
    config_archives = [archive/Path(p).name for p in lock['source_hashes']
                       if Path(p).name.startswith('policy_refinement_engineering') and p.endswith('.json')]
    require(any(read(p) == cfg for p in config_archives), 'Running config absent from archive')
    require(read(archive/'policy_refinement_engineering_gtdynamics_2026-12-01.json') == baseline,
            'Original config archive mismatch')
    budget = cfg['controller_model']['inverse_budget']
    constrained = budget.get('algorithm') in CONSTRAINED_ALGORITHMS
    budget_source = 'policy_refinement_constrained_inverse.py' if constrained else 'policy_refinement_controller_model.py'
    budget_symbol = 'CONSTRAINED_BUDGET' if constrained else 'INVERSE_BUDGET'
    tree = ast.parse((archive/budget_source).read_text())
    assignments = [n for n in tree.body if isinstance(n, ast.Assign)
                   and any(isinstance(t, ast.Name) and t.id == budget_symbol for t in n.targets)]
    require(len(assignments) == 1 and ast.literal_eval(assignments[0].value) == budget, 'Archived inverse budget')
    geometry, fk = model_functions(read(archive/'panda-model.json'))
    model = read(archive/'panda-model.json')
    parent = Path(parent_run).resolve() if parent_run else ROOT/cfg['parent_run']
    require(sha(parent/'protocol.json') == sha(archive/'protocol.json') == original['parent_protocol_sha256'],
            'Inherited frozen policy protocol')
    if backend_build_receipt is not None:
        require(backend_verification is not None,'Portable binary requires independent platform verification')
        platform_build=verify_backend_build(archive,original_path,Path(backend_build_receipt),Path(backend_verification))
    else:
        require(backend_verification is None,'Platform verification requires explicit build receipt')
        require(sha(archive/'gtdynamics_refinement') == sha(original_path/'source/gtdynamics_refinement'),
                'GTDynamics binary changed')
        platform_build={'mode':'original exact binary','binary_sha256':sha(archive/'gtdynamics_refinement')}
    overall = read(run/'verification.json')
    require(overall['scientific_sources_collected'] == 0 and overall['nonzero_required'] == 32, 'Engineering scope')
    source_rows, all_rows, workspace_identity, passive_identity = [], [], None, None
    for sid in cfg['sources']:
        sd, inp = run/str(sid), parent/'inputs'/str(sid)
        require(lock['input_hashes'][str(sid)] == original['input_hashes'][str(sid)], 'Original input identities')
        for name, digest in lock['input_hashes'][str(sid)].items():
            require(sha(inp/name) == digest, 'Source input mismatch: ' + name)
        snapshot = pickle.loads((inp/'snapshot.pkl').read_bytes())
        native, choice = load(inp/'bank.npz'), read(inp/'choice.json')
        selected = int(np.argmax(native['q_members'][0].min(axis=1)))
        require(selected == choice['choices']['mulligan_min_q32'] == int(native['choices'][0])
                and choice['eligible'] and not choice['early_success'], 'Original nominal choice')
        nominal = native['commands'][0, selected]
        cl, stored = read(sd/'choice-lock.json'), read(sd/'verification.json')
        require(cl['nominal_native_index'] == selected and not cl['task_outcomes_used']
                and cl['failed_constructions_remain_failed_slots'], 'Pre-action lock scope')
        mandatory = {'causal-robot-dynamics.json', 'static-workspace-collision.json',
            'static-robot-passive.json',
            'snapshot-layout.json', 'current-controller-parity.json', 'controller-model.xml',
            'model-parity.json', 'controller.json', 'planner.json', 'requested-bank.npz'}
        mandatory.update(f'conversion{suffix}-{slot:02d}.json' for suffix in ('', '-reverse') for slot in range(18))
        mandatory.update(p.name for p in sd.glob('command*.npy'))
        require(mandatory <= set(cl['pre_execution_hashes']), 'Required files missing from pre-action lock')
        for name, digest in cl['pre_execution_hashes'].items():
            require(sha(sd/name) == digest, 'Locked input changed: ' + name)
            require((sd/name).stat().st_mtime <= cl['locked_unix'], 'Input generated after lock: ' + name)
        robot, workspace, layout = (read(sd/n) for n in ('causal-robot-dynamics.json',
            'static-workspace-collision.json', 'snapshot-layout.json'))
        require(robot['source'] == sid and snapshot['source'] == sid and snapshot['env']['timestep'] == 60,
                'Source identity/time')
        nq, nv = int(layout['nq']), int(layout['nv'])
        qp, qv = np.asarray(layout['current_qpos']), np.asarray(layout['current_qvel'])
        require(same(qp, snapshot['integration'][1:1+nq]) and
                same(qv, snapshot['integration'][1+nq:1+nq+nv]), 'Original q/qvel snapshot bytes')
        require(layout['audit_only_not_converter_input'], 'Layout is audit-only')
        for j in robot['joints']:
            require(j['q'] == qp[j['qposadr']] and j['qvel'] == qv[j['dofadr']], 'Current joint input')
        ctr = snapshot['robots'][0]['parts']['right']
        for k in ('kp', 'kd', 'origin_pos', 'origin_ori', 'input_min', 'input_max', 'output_min', 'output_max', 'initial_joint'):
            require(same(np.asarray(robot['controller'][k]), np.asarray(ctr[k])), 'Original controller: ' + k)
        require(same(np.asarray(robot['gripper_current_action']['right']), snapshot['robots'][0]['grippers']['right']), 'Original gripper state')
        metadata, current = controller_inputs(robot)
        passive = read(sd/'static-robot-passive.json')
        require(passive['schema'] == 'dml-static-robot-passive-v1', 'Static passive schema')
        for key, value in passive['options'].items():
            require(key in metadata['option'] and metadata['option'][key] == value, 'Native passive option mismatch')
        require(metadata['option']['density'] == 1.2 and metadata['option']['viscosity'] == 2e-5
                and metadata['option']['wind'] == [0., 0., 0.], 'Frozen native air-fluid constants')
        phash = sha(sd/'static-robot-passive.json')
        passive_identity = passive_identity or phash
        require(passive_identity == phash, 'Static passive parameters differ by source')
        input_hash = canonical_hash(dict(metadata=metadata, current=current, static_workspace=workspace))
        xml_hash = sha(sd/'controller-model.xml')
        xml = ET.parse(sd/'controller-model.xml').getroot()
        require(all(b.attrib['name'].startswith(('robot', 'gripper', 'fixed_mount')) for b in xml.findall('.//body')), 'Model object body forbidden')
        table = [g for g in workspace['geometries'] if g['is_static_workspace']]
        require(len(table) == 1 and table[0]['name'] == 'table_collision' and int(table[0]['type']) == 6, 'Fixed table only')
        bodyids = {b['id'] for b in robot['bodies']}
        require(all(g['is_static_workspace'] or g['bodyid'] in bodyids for g in workspace['geometries']), 'Object geometry forbidden')
        require({g.attrib['name'] for g in xml.findall('.//geom')} ==
                {g['name'] for g in workspace['geometries']}, 'Robot/table XML geometry allowlist')
        whash = sha(sd/'static-workspace-collision.json')
        workspace_identity = workspace_identity or whash
        require(workspace_identity == whash, 'Static table differs by source')
        parity = read(sd/'model-parity.json')
        require(parity['passed'] and parity['tolerance'] == 2e-10 and
                all(0 <= e <= 2e-10 for e in parity['current_robot_max_abs_errors'].values()),
                'Current-state parity receipt failed')
        bank, plans = load(sd/'requested-bank.npz'), read(sd/'planner.json')
        require(bank['requested_offsets'].shape == (18, 7, 3), 'All 18 requested slots required')
        q0 = np.asarray([j['q'] for j in robot['joints'] if j['name'].startswith('robot0_')])
        limits = np.asarray([j['range'] for j in robot['joints'] if j['name'].startswith('robot0_')])
        planrows, reconstruction = planner_check(plans, geometry, fk, q0, nominal, cfg, sha(archive/'gtdynamics_refinement'))
        first, repeat = load(sd/'forward-00.npz'), load(sd/'nominal-repeat.npz')
        require(first.keys() == repeat.keys() and all(same(first[k], repeat[k]) for k in first), 'Nominal exact replay')
        rows, valid = [], []
        for slot, spec in enumerate(lock['specs']):
            require(spec['slot'] == slot and same(bank['template_offsets'][slot], requested_template(slot)), 'Family template')
            offset = bank['requested_offsets'][slot]
            expected = np.asarray(plans['proposals'][slot-1]['optimized_offsets']) if slot else np.zeros((7, 3))
            require(same(offset, expected), 'Planned offsets identity')
            receipts = [read(sd/f'conversion{suffix}-{slot:02d}.json') for suffix in ('', '-reverse')]
            cmds = [np.load(sd/f'command{suffix}-{slot:02d}.npy', allow_pickle=False)
                    if (sd/f'command{suffix}-{slot:02d}.npy').exists() else None for suffix in ('', '-reverse')]
            require((cmds[0] is None and cmds[1] is None) or (cmds[0] is not None and cmds[1] is not None and same(*cmds)), 'Construction command order exact')
            require(receipts[0]['passed'] == receipts[1]['passed'], 'Construction acceptance order exact')
            construction = [verify_inverse(r, c, nominal, offset, input_hash, xml_hash, budget, limits, fk, cfg, spec)
                            for r, c in zip(receipts, cmds)]
            old = stored['rows'][slot]
            require(old['conversion'] == receipts[0], 'Stored conversion identity')
            if not receipts[0]['passed']:
                require(not (sd/f'forward-{slot:02d}.npz').exists() and not (sd/f'reverse-{slot:02d}.npz').exists(), 'Rejected command executed')
                require(old['metrics'] is None and old['checks'] == {'construction_accepted': False}
                        and not old['passed'], 'Rejected slot must remain failed')
                rows.append(dict(source=sid, slot=slot, family=spec['family'], passed=False,
                    checks={'construction_accepted': False}, metrics=None, construction=construction[0]))
                continue
            valid.append(slot)
            f, r = load(sd/f'forward-{slot:02d}.npz'), load(sd/f'reverse-{slot:02d}.npz')
            require(f.keys() == r.keys() == first.keys() and all(same(f[k], r[k]) for k in f), 'Exact physical reverse order')
            require(same(f['commands'], cmds[0]) and same(f['integration'][0], snapshot['integration']), 'Recorded commands/start exact')
            require((sd/f'forward-{slot:02d}.npz').stat().st_mtime > cl['locked_unix'], 'Physical rollout predates lock')
            require(f['positions'].shape == (7, 3) and f['orientations'].shape == (7, 3, 3)
                    and f['joints'].shape == (7, 7) and all(np.isfinite(a).all() for a in f.values()), 'Raw physical shapes/finite')
            require(same(f['joints'], f['integration'][:, 1+np.asarray(model['qpos_indexes'])]), 'Recorded joint positions')
            poses = np.asarray([fk(q) for q in f['joints']])
            close(poses[:, :3, 3], f['positions']); close(poses[:, :3, :3], f['orientations'])
            m = metrics(f, first, offset, limits)
            for k, value in m.items():
                if value is None:
                    require(old['metrics'][k] is None, 'Null physical metric')
                else:
                    close(value, old['metrics'][k])
            checks = physical_checks(m, slot, spec['family'], offset, cmds[0], nominal, f['terminal_step'], cfg['thresholds'])
            checks['construction_accepted'] = True
            if slot:
                checks.update(planrows[slot-1]['checks'])
            require(checks == old['checks'] and all(checks.values()) == old['passed'], 'Physical gate recomputation')
            rows.append(dict(source=sid, slot=slot, family=spec['family'], passed=all(checks.values()),
                             checks=checks, metrics=m, construction=construction[0]))
        require(valid == cl['valid_slots'], 'Locked accepted-slot list')
        require([r['slot'] for r in cl['construction_reverse_order']] == list(range(17, -1, -1))
                and all(r['commands_exact'] and r['acceptance_exact'] for r in cl['construction_reverse_order']), 'Recorded construction order')
        require(stored['nominal_replay_exact'] and stored['reverse_order_exact'] and stored['construction_reverse_exact'], 'Recorded exact checks')
        require(stored['passed'] == all(r['passed'] for r in rows), 'Source screen acceptance')
        require(stored == next(s for s in overall['sources'] if s['source'] == sid), 'Overall/source consistency')
        source_rows.append(dict(source=sid, nominal_native_index=selected, rows=rows,
            planner=planrows, nominal_reconstruction=reconstruction, input_sha256=input_hash,
            robot_model_xml_sha256=xml_hash, accepted_slots=valid,
            current_q_qvel_original_snapshot_verified=True, exact_replay_order_verified=True))
        all_rows.extend(rows)
    accounting = summarize_screen_rows(all_rows)
    passed, count = accounting['screen_passed'], accounting['nonzero_passed']
    require(overall['screen_passed'] == passed and overall['nonzero_passed'] == count,
            'Full engineering denominator/acceptance')
    require(inventory(run) == before, 'Audit altered raw records')
    result = dict(schema='dml-controller-model-independent-audit-v1',
        verified_at_utc=datetime.now(timezone.utc).isoformat(), run=str(run),
        independent_record_consistency_verified=True, frozen_controller_screen_passed=passed,
        scientific_submission_authorized=False, scientific_verification_complete=False,
        nonzero_physical_passed=count, nonzero_required=32, thresholds=cfg['thresholds'],
        original_gate_reference=str(original_path/'lock.json'), original_gate_reference_sha256=sha(original_path/'lock.json'),
        platform_backend=platform_build,
        static_workspace_sha256=workspace_identity, static_passive_sha256=passive_identity, sources=source_rows,
        source_archive_hashes=lock['source_hashes'], raw_inventory=before,
        verifier_source_sha256=sha(__file__), reused_independent_equations_sha256=sha(Path(__file__).with_name('audit_policy_refinement_engineering.py')),
        verifier_source=Path(__file__).read_text(),
        reused_independent_equations_source=Path(__file__).with_name('audit_policy_refinement_engineering.py').read_text(),
        runtime=dict(executable=sys.executable, python=sys.version, numpy=np.__version__),
        limitations=['Excluded engineering states only; no task-success claims or scientific collection.',
            'Raw physical checks use original gates; model-only construction acceptance is separate.',
            'Verifies recorded trajectories and solver/model receipts; does not rerun optimization or physics.',
            'Current-state parity receipt is not a proof of future model fidelity.',
            'Filesystem lock timing supports ordering but is not tamper-proof attestation.'])
    report.parent.mkdir(parents=True, exist_ok=True)
    with report.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False); stream.write('\n')
    return result


def verify_model_probe(run, report, metadata_dir, *, failed_only=False):
    """Verify a preserved solver probe, without claiming a physical screen."""
    run, report, metadata_dir = Path(run).resolve(), Path(report).resolve(), Path(metadata_dir).resolve()
    if report.exists():
        raise FileExistsError('Preserve prior audit report: ' + str(report))
    before = inventory(run)
    lock, receipt = read(run/'lock.json'), read(run/'verification.json')
    sid, slot = lock['source'], lock['slot']
    require(sid in (66990, 66991) and 2 <= slot < 18, 'Excluded engineering probe only')
    if failed_only:
        require(not receipt['passed'] and not list(run.glob('*.npy')), 'Only failed probes without emitted commands')
    for path, digest in lock['hashes'].items():
        require(sha(run/Path(path).name) == digest, 'Probe archived source identity')
    robot, workspace = read(metadata_dir/'causal-robot-dynamics.json'), read(metadata_dir/'static-workspace-collision.json')
    metadata, current = controller_inputs(robot)
    require(robot['source'] == sid, 'Probe current source identity')
    input_hash = canonical_hash(dict(metadata=metadata, current=current, static_workspace=workspace))
    # Reproduce serialization using the archived, hash-checked implementation.
    # No simulator, model trajectory or optimization is executed by this call.
    module_spec = importlib.util.spec_from_file_location('_archived_refinement_probe', run/'policy_refinement_controller_model.py')
    module = importlib.util.module_from_spec(module_spec)
    sys.modules[module_spec.name] = module
    previous_bytecode = sys.dont_write_bytecode
    try:
        sys.dont_write_bytecode = True
        module_spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = previous_bytecode
    xml = module.robot_only_xml(metadata, workspace)
    xml_hash = hashlib.sha256(xml.encode()).hexdigest()
    original = read(ORIGINAL/'lock.json'); config = original['config']; spec = original['specs'][slot]
    bank = load(ORIGINAL/str(sid)/'locked-bank.npz')
    nominal, offset = bank['commands'][0], bank['requested_offsets'][slot]
    geometry, fk = model_functions(read(ORIGINAL/'source/panda-model.json'))
    limits = np.stack([geometry['joint_lower'], geometry['joint_upper']], 1)
    command = np.load(run/'commands.npy', allow_pickle=False) if (run/'commands.npy').exists() else None
    evidence = verify_inverse(receipt, command, nominal, offset, input_hash, xml_hash,
                              lock['budget'], limits, fk, config, spec)
    trace = receipt['optimizer_trace']; calls = receipt['predictor_calls']
    require([row['call'] for row in trace] == list(range(1, calls+1)), 'Contiguous failed probe trace')
    require(trace[0]['kind'] == 'model_nominal' and same(np.asarray(trace[0]['commands_xyz']), nominal[:, :3].astype(float)), 'Causal model nominal')
    for row in trace:
        xyz = np.asarray(row['commands_xyz'])
        require(xyz.shape == (6, 3) and np.isfinite(xyz).all() and (np.abs(xyz) <= 1).all(), 'Trace command bounds')
    require(calls <= lock['budget']['max_predictor_calls'], 'Failed-probe compute budget')
    if 'predictor-call budget exhausted' in (receipt['rejection_reason'] or ''):
        require(calls == lock['budget']['max_predictor_calls'], 'Budget-rejection counter')
    require(inventory(run) == before, 'Probe changed during audit')
    result = dict(schema='dml-controller-model-probe-independent-v1',
        verified_at_utc=datetime.now(timezone.utc).isoformat(), run=str(run), source=sid, slot=slot,
        independent_record_consistency_verified=True, construction_passed=receipt['passed'],
        full_controller_screen_completed=False, scientific_submission_authorized=False,
        physical_execution_performed=False, task_outcomes_evaluated=False,
        preserved_rejection_reason=receipt['rejection_reason'], predictor_calls=calls,
        termination_reason=receipt.get('termination_reason'), optimizer_success=receipt.get('optimizer_success'),
        predicted_physical_metrics=receipt.get('predicted_physical_metrics'),
        predictor_calls_completed=sum(bool(row['completed']) for row in trace), budget=lock['budget'],
        evidence=evidence, archived_source_hashes=lock['hashes'],
        causal_input_sha256_reconstructed=input_hash, archived_xml_serialization_sha256=xml_hash,
        metadata_receipts={name:sha(metadata_dir/name) for name in ('causal-robot-dynamics.json','static-workspace-collision.json')},
        original_physical_thresholds=config['thresholds'], probe_inventory=before,
        verifier_source_sha256=sha(__file__), verifier_source=Path(__file__).read_text(),
        reused_independent_equations_sha256=sha(Path(__file__).with_name('audit_policy_refinement_engineering.py')),
        reused_independent_equations_source=Path(__file__).with_name('audit_policy_refinement_engineering.py').read_text(),
        runtime=dict(executable=sys.executable, python=sys.version, numpy=np.__version__),
        limitations=['This is a model-construction probe, not a physical controller screen.',
            'Trace objective values are not independently simulated; a derivative probe is not an accepted action.',
            'XML serialization was reproduced with archived source; model dynamics and optimization were not rerun.'])
    report.parent.mkdir(parents=True, exist_ok=True)
    with report.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False); stream.write('\n')
    return result


def verify_failed_model_probe(run, report, metadata_dir):
    return verify_model_probe(run, report, metadata_dir, failed_only=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--failed-model-probe', action='store_true')
    modes.add_argument('--model-probe', action='store_true')
    parser.add_argument('--metadata-dir', type=Path)
    parser.add_argument('--original-gate-reference', type=Path)
    parser.add_argument('--parent-run', type=Path)
    parser.add_argument('--backend-build-receipt', type=Path)
    parser.add_argument('--backend-verification', type=Path)
    args = parser.parse_args()
    if args.failed_model_probe or args.model_probe:
        if args.metadata_dir is None:
            parser.error('Model-probe auditing requires --metadata-dir')
        result = verify_model_probe(args.run, args.report, args.metadata_dir, failed_only=args.failed_model_probe)
        print(json.dumps({k: result[k] for k in ('independent_record_consistency_verified',
                          'construction_passed', 'preserved_rejection_reason', 'predictor_calls')}))
        return
    result = verify(args.run, args.report, original_gate_reference=args.original_gate_reference,
                    parent_run=args.parent_run, backend_build_receipt=args.backend_build_receipt,
                    backend_verification=args.backend_verification)
    print(json.dumps({k: result[k] for k in ('independent_record_consistency_verified',
          'frozen_controller_screen_passed', 'nonzero_physical_passed', 'nonzero_required')}))


if __name__ == '__main__':
    main()
