"""Mechanical inverse checks using a coupled, outcome-free synthetic plant."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import policy_refinement_constrained_inverse as inverse
from policy_refinement_controller_model import ControllerInverseFailure, Prediction


CONFIG = {'thresholds': {
    'relative_tracking_rms_error_max': .5, 'projection_gain_min': .5,
    'projection_gain_max': 1.5, 'off_axis_rms_fraction_max': .5,
    'endpoint_relative_error_max': .5, 'bend_final_offset_fraction_of_peak_max': .25,
    'position_numerical_allowance_m': .0001,
    'orientation_change_from_nominal_max_rad': .01, 'joint_limit_tolerance_rad': .001,
}}
SPEC = {'slot': 2, 'name': 'synthetic_endpoint', 'family': 'endpoint'}


class CoupledPredictor:
    """Translation necessarily rotates the tool unless the inverse backs off."""
    input_sha256 = 'synthetic-current-robot-input'
    xml_sha256 = 'synthetic-static-robot'
    static_workspace = None
    mode = 'synthetic-coupled-mechanics'
    arm_names = [f'robot_joint{i}' for i in range(7)]

    def __init__(self, rotation_per_meter=2.5, joint_per_meter=0., joint_max=1., fail_at=None):
        self.rotation_per_meter = rotation_per_meter
        self.joint_per_meter = joint_per_meter
        self.metadata = {'joints': [{'name': name, 'range': [-1., joint_max]}
                                    for name in self.arm_names]}
        self.calls = 0
        self.fail_at = fail_at

    def predict(self, commands):
        self.calls += 1
        if self.calls == self.fail_at:
            raise RuntimeError('synthetic predictor failure')
        commands = np.asarray(commands)
        assert np.max(abs(commands)) <= 1.
        positions = np.zeros((7, 3))
        positions[1:] = np.cumsum(.05 * commands[:, :3], axis=0)
        angles = self.rotation_per_meter * positions[:, 0]
        rotations = np.tile(np.eye(3), (7, 1, 1))
        rotations[:, 0, 0] = rotations[:, 1, 1] = np.cos(angles)
        rotations[:, 1, 0] = np.sin(angles)
        rotations[:, 0, 1] = -np.sin(angles)
        q = np.zeros((7, 7)); q[:, 0] = self.joint_per_meter * positions[:, 0]
        return Prediction(positions, rotations, q, np.zeros((7, 7)), 0,
                          np.zeros((150, 7)), np.zeros((150, 7)))


def request():
    nominal = np.zeros((6, 7), dtype=np.float32)
    nominal[:, 3:6] = [.03, -.04, .05]
    nominal[:, 6] = -1.
    offsets = np.zeros((7, 3)); offsets[:, 0] = np.linspace(0., .006, 7)
    return nominal, offsets


def convert(model, nominal=None, offsets=None):
    base, target = request()
    return inverse.commands_from_constrained_model(
        base if nominal is None else nominal, target if offsets is None else offsets,
        model, SPEC, CONFIG)


def test_coupled_rotation_constraint_sacrifices_exact_tracking_but_passes_original_gate():
    nominal, offsets = request()
    commands, receipt = convert(CoupledPredictor())
    assert receipt['passed'] and receipt['termination_reason'] == 'model_feasible'
    assert not receipt['optimizer_success'] and not receipt['optimality_claimed']
    final = np.asarray(receipt['predicted_candidate_positions'])
    # Exact tracking would rotate .015rad. Feasibility, rather than objective
    # optimality, determines termination; all original physical bounds remain.
    assert abs(final[-1, 0] - .006) <= .5 * .006 + .0001
    assert final[-1, 0] <= .0036001
    assert receipt['predicted_tracking_max_abs_error_m'] > .002
    assert receipt['predicted_physical_metrics']['orientation_change_max_rad'] <= .009001
    assert receipt['construction_checks']['orientation_preserved']
    assert receipt['construction_checks']['endpoint_tracking']
    assert commands[:, 3:].tobytes() == nominal[:, 3:].tobytes()
    assert commands.dtype == nominal.dtype and np.max(abs(commands)) <= 1.
    assert receipt['optimizer_trace'][-1]['kind'] == 'emitted_command_verification'
    assert receipt['optimizer_trace'][-1]['completed']


def test_joint_constraint_is_enforced_without_changing_protected_commands():
    nominal, _ = request()
    commands, receipt = convert(CoupledPredictor(rotation_per_meter=0., joint_per_meter=100., joint_max=.35))
    assert receipt['passed']
    joints = np.asarray(receipt['predicted_candidate_joint_positions'])
    assert joints[:, 0].max() <= .351001
    # Endpoint tolerance, rather than attaining the active bound, is required.
    assert abs(joints[-1, 0] / 100. - .006) <= .5 * .006 + .0001
    assert commands[:, 3:].tobytes() == nominal[:, 3:].tobytes()


def test_unreachable_tracking_is_rejected_even_if_orientation_is_feasible():
    _, receipt = convert(CoupledPredictor(rotation_per_meter=10.))
    assert not receipt['passed']
    assert not all(receipt['construction_checks'].values())
    assert receipt['rejection_reason'] == 'inverse_did_not_satisfy_unchanged_physical_gates_in_prediction'
    assert receipt['optimizer_trace']


def test_successful_optimizer_status_does_not_override_emitted_motion_checks(monkeypatch):
    import scipy.optimize
    def fake_success(fun, x0, **kwargs):
        # This exactly tracks the requested translation but rotates .015rad.
        # An incorrectly trusted solver-success flag must not authorize it.
        x = np.zeros((6, 3)); x[:, 0] = .02
        return SimpleNamespace(x=x.ravel(), success=True, status=0, message='synthetic success',
                               nit=1, nfev=1, njev=1)
    monkeypatch.setattr(scipy.optimize, 'minimize', fake_success)
    _, receipt = convert(CoupledPredictor())
    assert receipt['optimizer_success']
    assert not receipt['passed']
    assert not receipt['construction_checks']['orientation_preserved']
    assert receipt['predicted_physical_metrics']['orientation_change_max_rad'] > .01


def test_first_feasible_major_iterate_stops_only_after_original_motion_checks(monkeypatch):
    import scipy.optimize
    visited = []
    def staged_optimizer(fun, x0, **kwargs):
        callback = kwargs['callback']
        bad = np.zeros((6, 3)); bad[:, 0] = .02
        callback(bad.ravel())  # Exact position, but .015rad rotation: reject.
        visited.append('rejected_rotation_violation')
        good = np.zeros((6, 3)); good[:, 0] = .0119
        callback(good.ravel())  # .008925rad rotation and original position gates pass.
        pytest.fail('feasible major iterate did not stop the optimizer')
    monkeypatch.setattr(scipy.optimize, 'minimize', staged_optimizer)
    nominal, _ = request()
    commands, receipt = convert(CoupledPredictor())
    assert visited == ['rejected_rotation_violation']
    assert receipt['passed'] and receipt['termination_reason'] == 'model_feasible'
    assert receipt['optimizer_status'] == -100
    assert not receipt['optimizer_success'] and not receipt['optimality_claimed']
    assert receipt['major_iterations'] == 2
    history = receipt['major_iterate_checks']
    assert [row['iteration'] for row in history] == [1, 2]
    assert [row['accepted'] for row in history] == [False, True]
    assert not history[0]['physical_checks']['orientation_preserved']
    assert all(history[1]['physical_checks'].values())
    assert history[1]['emitted_commands_sha256'] == receipt['emitted_commands_sha256']
    np.testing.assert_array_equal(commands[:, 0], np.full(6, .0119, np.float32))
    assert commands[:, 3:].tobytes() == nominal[:, 3:].tobytes()
    assert receipt['optimizer_trace'][-1]['kind'] == 'emitted_command_verification'


def test_feasible_objective_probe_is_not_selected_without_major_iterate_acceptance(monkeypatch):
    import scipy.optimize
    def failed_optimizer(fun, x0, **kwargs):
        good_probe = np.zeros((6, 3)); good_probe[:, 0] = .0119
        fun(good_probe.ravel())  # Feasible line-search/probe data is not acceptance.
        return SimpleNamespace(x=x0, success=False, status=9, message='synthetic failed iteration',
                               nit=1, nfev=1, njev=0)
    monkeypatch.setattr(scipy.optimize, 'minimize', failed_optimizer)
    _, receipt = convert(CoupledPredictor())
    assert not receipt['passed']
    assert receipt['termination_reason'] == 'optimizer_failure'
    assert receipt['major_iterations'] == 0
    assert not receipt['construction_checks']['solver_termination_valid']


def test_failure_after_rejected_major_iterate_retains_its_full_check_history(monkeypatch):
    import scipy.optimize
    def interrupted_optimizer(fun, x0, **kwargs):
        bad = np.zeros((6, 3)); bad[:, 0] = .02
        kwargs['callback'](bad.ravel())
        other = bad.copy(); other[:, 0] = .0119
        kwargs['callback'](other.ravel())  # Third model call fails.
        pytest.fail('predictor failure was not propagated')
    monkeypatch.setattr(scipy.optimize, 'minimize', interrupted_optimizer)
    with pytest.raises(ControllerInverseFailure) as caught:
        convert(CoupledPredictor(fail_at=3))
    receipt = caught.value.receipt
    assert receipt['predictor_calls'] == 3
    assert not receipt['optimizer_trace'][-1]['completed']
    history = receipt['major_iterate_checks']
    assert len(history) == 1 and not history[0]['accepted']
    assert not history[0]['physical_checks']['orientation_preserved']
    assert history[0]['physical_metrics']['orientation_change_max_rad'] > .01


def test_zero_offset_preserves_nominal_bytes_without_any_model_call():
    nominal, offsets = request(); nominal[0, 0] = -0.; offsets[:] = 0.
    model = CoupledPredictor(fail_at=1)
    commands, receipt = convert(model, nominal, offsets)
    assert receipt['passed'] and receipt['zero_offset_bypass']
    assert commands.tobytes() == nominal.tobytes()
    assert model.calls == receipt['predictor_calls'] == 0


@pytest.mark.parametrize('fail_at', [1, 3])
def test_baseline_and_later_predictor_failures_preserve_request_count_and_trace(fail_at):
    model = CoupledPredictor(fail_at=fail_at)
    with pytest.raises(ControllerInverseFailure) as caught:
        convert(model)
    receipt = caught.value.receipt
    assert not receipt['passed']
    assert receipt['predictor_calls'] == model.calls == fail_at
    assert len(receipt['optimizer_trace']) == fail_at
    assert not receipt['optimizer_trace'][-1]['completed']
    assert all(row['completed'] for row in receipt['optimizer_trace'][:-1])
    assert receipt['robot_input_sha256'] == model.input_sha256
    assert 'synthetic predictor failure' in receipt['rejection_reason']
    assert ('predicted_nominal_positions' in receipt) == (fail_at > 1)


def test_model_request_budget_includes_baseline_and_finite_differences(monkeypatch):
    monkeypatch.setitem(inverse.CONSTRAINED_BUDGET, 'max_predictor_calls', 5)
    model = CoupledPredictor()
    with pytest.raises(ControllerInverseFailure) as caught:
        convert(model)
    receipt = caught.value.receipt
    assert receipt['predictor_calls'] == model.calls == 5
    assert len(receipt['optimizer_trace']) == 5
    assert receipt['optimizer_trace'][0]['kind'] == 'model_nominal'
    assert any(row['kind'].startswith('jacobian_column') for row in receipt['optimizer_trace'])
    assert 'budget exhausted' in receipt['rejection_reason']


def test_wall_guard_preserves_completed_baseline(monkeypatch):
    times = iter(range(0, 1000, 100))
    monkeypatch.setattr(inverse.time, 'monotonic', lambda: next(times))
    with pytest.raises(ControllerInverseFailure) as caught:
        convert(CoupledPredictor())
    receipt = caught.value.receipt
    assert not receipt['passed'] and receipt['predictor_calls'] == 1
    assert receipt['optimizer_trace'][0]['completed']
    assert 'wall guard exhausted' in receipt['rejection_reason']


def test_new_instances_and_intervening_requests_are_deterministic():
    model = CoupledPredictor()
    first, a = convert(model)
    nominal, different = request(); different[:, 0] *= .7
    convert(model, nominal, different)
    second, b = convert(model)
    third, c = convert(CoupledPredictor())
    assert first.tobytes() == second.tobytes() == third.tobytes()
    assert a['optimizer_trace'] == b['optimizer_trace'] == c['optimizer_trace']
    assert a['request_sha256'] == b['request_sha256'] == c['request_sha256']


def test_invalid_start_and_nominal_bounds_fail_before_prediction():
    nominal, offsets = request(); model = CoupledPredictor()
    offsets[0, 0] = 1e-8
    with pytest.raises(ValueError, match='invalid current offset'):
        convert(model, nominal, offsets)
    offsets[0, 0] = 0.; nominal[1, 0] = 1.01
    with pytest.raises(ValueError, match='nominal command bounds'):
        convert(model, nominal, offsets)
    assert model.calls == 0


def test_nominal_at_native_boundary_uses_inward_derivatives_without_clipping():
    nominal, offsets = request(); nominal[:, 0] = 1.; offsets[:, 0] *= -1
    commands, receipt = convert(CoupledPredictor(rotation_per_meter=0.), nominal, offsets)
    assert receipt['passed'] and not receipt['clipped']
    predicted = np.asarray(receipt['predicted_candidate_positions'])
    baseline = np.asarray(receipt['predicted_nominal_positions'])
    assert np.linalg.norm(predicted[-1] - baseline[-1] - offsets[-1]) <= .5 * .006 + .0001
    assert commands[:, 3:].tobytes() == nominal[:, 3:].tobytes()
    assert any(row['kind'].startswith('jacobian_column_one_sided')
               for row in receipt['optimizer_trace'])
