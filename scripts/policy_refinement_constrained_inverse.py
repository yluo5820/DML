"""Causal command inversion with protected-motion constraints.

This is an engineering bridge, not an action-utility optimizer. It sees no task
outcome, detector score, object state, or actual future trajectory. The original
physical screen remains authoritative. The earlier position-only inverse is
preserved separately.
"""
from __future__ import annotations

import hashlib
import time
from types import SimpleNamespace
import numpy as np

from check_policy_refinement_controller import evaluate
from policy_refinement_controller_model import ControllerInverseFailure, _finite


CONSTRAINED_BUDGET = {
    'algorithm': 'SLSQP_with_first_model_feasible_major_iterate', 'max_iterations': 80, 'max_predictor_calls': 4800,
    'max_wall_seconds': 120., 'finite_difference_step': 1e-4, 'ftol': 1e-9,
    'emitted_constraint_tolerance': 1e-6,
    # A fixed internal reserve protects float32 emission and model roundoff;
    # the unchanged physical acceptance threshold is still 0.01 rad.
    'orientation_constraint_fraction_of_physical_limit': .9,
    'joint_tolerance_fraction_of_physical_limit': .9,
    'finite_difference_scheme': 'central_second_order_one_sided_at_bounds',
}


def commands_from_constrained_model(nominal, offsets, predictor, spec, config):
    from scipy.optimize import minimize
    raw = np.asarray(nominal)
    if raw.dtype.kind != 'f':
        raise ValueError('floating nominal commands required')
    nominal64 = _finite(raw, (6, 7), 'nominal')
    desired = _finite(offsets, (7, 3), 'offsets')
    if np.any(desired[0]) or np.any(np.abs(nominal64) > 1):
        raise ValueError('invalid current offset or nominal command bounds')
    thresholds = config['thresholds']
    request_hash = hashlib.sha256(raw.dtype.str.encode() + raw.tobytes() + desired.tobytes()
                                 + predictor.input_sha256.encode()).hexdigest()
    basic = {
        'bridge': 'causal_constrained_native_dynamics_inverse', 'model_scope': predictor.mode,
        'request_sha256': request_hash, 'robot_input_sha256': predictor.input_sha256,
        'robot_xml_sha256': predictor.xml_sha256, 'budget': dict(CONSTRAINED_BUDGET),
        'clipped': False, 'future_actual_observations_used': False,
        'dynamic_object_geometry_or_state_used': False, 'observed_contact_points_or_forces_used': False,
        'known_static_table_geometry_used': predictor.static_workspace is not None,
        'physical_tracking_verified': False, 'rotation_gripper_bytes_preserved': True,
        'dtype': raw.dtype.str, 'fixed_commands_before_scoring': True,
        'objective': 'minimize model-predicted paired position tracking error, normalized by requested RMS',
        'constraints': 'native command bounds, joint tolerance <=0.9 times original tolerance, orientation <=0.9 times original limit',
        'physical_thresholds': dict(thresholds), 'spec': dict(spec),
        'input_allowlist': 'static native robot/table/controller/fluid properties and current robot state only',
    }
    if not np.any(desired):
        return raw.copy(), {**basic, 'passed': True, 'zero_offset_bypass': True,
                            'predictor_calls': 0, 'optimizer_trace': [], 'nominal_bytes_preserved': True}
    started = time.monotonic()
    calls = 0; trace = []; cache = {}; major_checks = []
    major_iterations = 0; objective_calls = 0; gradient_calls = 0
    baseline = None
    limits = np.asarray([j['range'] for j in predictor.metadata['joints'] if j['name'] in predictor.arm_names])
    scale = float(np.sqrt(np.mean(np.sum(desired[1:] ** 2, axis=1))))
    assert scale > 0
    angle_limit = thresholds['orientation_change_from_nominal_max_rad']
    search_angle = angle_limit * CONSTRAINED_BUDGET['orientation_constraint_fraction_of_physical_limit']
    joint_tol = thresholds['joint_limit_tolerance_rad'] * CONSTRAINED_BUDGET['joint_tolerance_fraction_of_physical_limit']

    def prediction(command, kind):
        nonlocal calls
        if calls >= CONSTRAINED_BUDGET['max_predictor_calls']:
            raise RuntimeError('fixed predictor-call budget exhausted')
        if time.monotonic() - started >= CONSTRAINED_BUDGET['max_wall_seconds']:
            raise RuntimeError('fixed inverse wall guard exhausted')
        calls += 1
        row = {'call': calls, 'kind': kind, 'commands_xyz': command[:, :3].tolist(), 'completed': False}
        trace.append(row)
        path = predictor.predict(command)
        row['completed'] = True
        return path, row

    def assess(x, kind='solver'):
        key = np.asarray(x, dtype=np.float64).tobytes()
        if key in cache:
            return cache[key]
        command = nominal64.copy(); command[:, :3] = x.reshape(6, 3)
        path, row = prediction(command, kind)
        error = path.positions[1:] - baseline.positions[1:] - desired[1:]
        objective = float(np.mean(np.sum(error ** 2, axis=1)) / scale ** 2)
        rel = path.orientations[1:] @ baseline.orientations[1:].transpose(0, 2, 1)
        cosine = (np.trace(rel, axis1=1, axis2=2) - 1) / 2
        # Trace/cosine avoids the singular derivative of acos at zero rotation.
        orientation_constraint = (cosine - np.cos(search_angle)) / (1 - np.cos(search_angle))
        joints = path.joint_positions[1:]
        constraint = np.concatenate([orientation_constraint,
            ((joints - limits[:, 0] + joint_tol) / (limits[:, 1] - limits[:, 0])).ravel(),
            ((limits[:, 1] + joint_tol - joints) / (limits[:, 1] - limits[:, 0])).ravel()])
        row.update(normalized_position_error=objective, squared_error_m2=float(np.sum(error ** 2)),
                   max_abs_error_m=float(np.abs(error).max()), min_constraint=float(constraint.min()))
        cache[key] = objective, constraint, path, error
        return cache[key]

    def objective(x):
        nonlocal objective_calls
        objective_calls += 1
        return assess(x)[0]

    def constraint(x):
        return assess(x)[1]

    def derivatives(x):
        f, c, _, _ = assess(x, 'jacobian_base')
        jf = np.empty(18); jc = np.empty((len(c), 18))
        step = CONSTRAINED_BUDGET['finite_difference_step']
        for k in range(18):
            if -1 <= x[k] - step and x[k] + step <= 1:
                lo = x.copy(); lo[k] -= step
                hi = x.copy(); hi[k] += step
                lf, lc, _, _ = assess(lo, 'jacobian_column_minus')
                hf, hc, _, _ = assess(hi, 'jacobian_column_plus')
                jf[k] = (hf - lf) / (2 * step); jc[:, k] = (hc - lc) / (2 * step)
            else:
                delta = step if x[k] + 2 * step <= 1 else -step
                first = x.copy(); first[k] += delta
                second = x.copy(); second[k] += 2 * delta
                af, ac, _, _ = assess(first, 'jacobian_column_one_sided_first')
                bf, bc, _, _ = assess(second, 'jacobian_column_one_sided_second')
                jf[k] = (-3 * f + 4 * af - bf) / (2 * delta)
                jc[:, k] = (-3 * c + 4 * ac - bc) / (2 * delta)
        return jf, jc

    def objective_jacobian(x):
        nonlocal gradient_calls
        gradient_calls += 1
        return derivatives(x)[0]

    def physical_prediction(path, commands):
        def data(p, command):
            return {'positions': p.positions, 'orientations': p.orientations,
                    'joints': p.joint_positions, 'commands': command, 'terminal_step': np.asarray(66)}
        bounds = {'passed': bool(np.all(np.abs(commands) <= 1)), 'clipped': False,
                  'rotation_gripper_bytes_preserved': commands[:, 3:].tobytes() == raw[:, 3:].tobytes()}
        return evaluate(spec, data(path, commands), data(baseline, raw), desired, bounds, config, limits)

    class ModelFeasible(Exception):
        def __init__(self, x):
            self.x = x.copy()

    def feasible_major_iterate(x):
        nonlocal major_iterations
        major_iterations += 1
        emitted = raw.copy(); emitted[:, :3] = x.reshape(6, 3).astype(raw.dtype)
        if np.any(np.abs(emitted) > 1):
            return
        emitted_x = emitted[:, :3].astype(float).ravel()
        _, constraints, path, _ = assess(emitted_x, 'major_iterate_emitted_feasibility')
        physical = physical_prediction(path, emitted)
        accepted = bool(all(physical['checks'].values())
                        and constraints.min() >= -CONSTRAINED_BUDGET['emitted_constraint_tolerance'])
        major_checks.append({'iteration': major_iterations, 'commands_xyz': emitted[:, :3].tolist(),
            'emitted_commands_sha256': hashlib.sha256(emitted.dtype.str.encode() + emitted.tobytes()).hexdigest(),
            'constraint_min': float(constraints.min()),
            'physical_checks': {k: bool(v) for k, v in physical['checks'].items()},
            'physical_metrics': physical['metrics'], 'accepted': accepted})
        if accepted:
            raise ModelFeasible(emitted_x)

    try:
        baseline, _ = prediction(nominal64, 'model_nominal')
        feasible_exit = False
        try:
            result = minimize(objective, nominal64[:, :3].ravel(), method='SLSQP',
                jac=objective_jacobian, bounds=[(-1., 1.)] * 18,
                constraints=[{'type': 'ineq', 'fun': constraint, 'jac': lambda x: derivatives(x)[1]}],
                callback=feasible_major_iterate,
                options={'maxiter': CONSTRAINED_BUDGET['max_iterations'], 'ftol': CONSTRAINED_BUDGET['ftol'], 'disp': False})
        except ModelFeasible as found:
            feasible_exit = True
            result = SimpleNamespace(x=found.x, success=False, status=-100,
                message='Stopped at first verified model-feasible emitted major iterate; no optimality claim',
                nit=major_iterations, nfev=objective_calls, njev=gradient_calls)
        commands = raw.copy(); commands[:, :3] = result.x.reshape(6, 3).astype(raw.dtype)
        if not np.isfinite(commands).all() or np.any(np.abs(commands) > 1):
            raise RuntimeError('solver produced invalid emitted commands; no clipping allowed')
        emitted_x = commands[:, :3].astype(float).ravel()
        cache.pop(emitted_x.tobytes(), None)
        _, final_constraint, path, error = assess(emitted_x, 'emitted_command_verification')
        predicted = physical_prediction(path, commands)
        checks = {k: bool(v) for k, v in predicted['checks'].items()}
        checks.update(solver_termination_valid=bool(result.success or feasible_exit),
                      emitted_constraints=bool(final_constraint.min() >= -CONSTRAINED_BUDGET['emitted_constraint_tolerance']))
        receipt = {**basic, 'passed': all(checks.values()), 'zero_offset_bypass': False,
            'predictor_calls': calls, 'optimizer_trace': trace,
            'major_iterate_checks': major_checks,
            'optimizer_success': bool(result.success), 'optimizer_status': int(result.status),
            'optimizer_message': str(result.message), 'iterations': int(result.nit),
            'termination_reason': 'model_feasible' if feasible_exit else ('optimizer_converged' if result.success else 'optimizer_failure'),
            'optimality_claimed': False, 'major_iterations': major_iterations,
            'function_evaluations': int(result.nfev), 'jacobian_evaluations': int(result.njev),
            'construction_checks': checks, 'predicted_physical_metrics': predicted['metrics'],
            'predicted_nominal_positions': baseline.positions.tolist(),
            'predicted_nominal_orientations': baseline.orientations.tolist(),
            'predicted_candidate_positions': path.positions.tolist(),
            'predicted_candidate_orientations': path.orientations.tolist(),
            'predicted_candidate_joint_positions': path.joint_positions.tolist(),
            'predicted_tracking_max_abs_error_m': float(np.abs(error).max()),
            'predicted_torque_saturations': path.torque_saturation_count,
            'internal_constraint_min': float(final_constraint.min()),
            'emitted_commands_sha256': hashlib.sha256(commands.dtype.str.encode() + commands.tobytes()).hexdigest(),
            'elapsed_seconds': time.monotonic() - started,
        }
        receipt['rejection_reason'] = None if receipt['passed'] else 'inverse_did_not_satisfy_unchanged_physical_gates_in_prediction'
        return commands, receipt
    except Exception as error:
        receipt = {**basic, 'passed': False, 'predictor_calls': calls, 'optimizer_trace': trace,
                   'major_iterate_checks': major_checks,
                   'rejection_reason': f'{type(error).__name__}:{error}', 'elapsed_seconds': time.monotonic() - started}
        if baseline is not None:
            receipt['predicted_nominal_positions'] = baseline.positions.tolist()
        raise ControllerInverseFailure(str(error), receipt) from error
