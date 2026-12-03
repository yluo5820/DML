"""Audit contracts: failed slots remain allocated; frozen gates cannot drift."""
import copy
import hashlib
import unittest

import numpy as np

from audit_refinement_controller_model import (
    physical_checks, summarize_screen_rows, unchanged_experiment,
    verify_inverse,
)


THRESHOLDS = {
    'relative_tracking_rms_error_max': .5, 'projection_gain_min': .5,
    'projection_gain_max': 1.5, 'off_axis_rms_fraction_max': .5,
    'endpoint_relative_error_max': .5, 'bend_final_offset_fraction_of_peak_max': .25,
    'position_numerical_allowance_m': .0001,
    'orientation_change_from_nominal_max_rad': .01, 'joint_limit_tolerance_rad': .001,
}


def allocated_rows():
    return [dict(source=source, slot=slot, passed=True, metrics={'recorded': True},
                 checks={'construction_accepted': True, 'physical_tracking': True})
            for source in (66990, 66991) for slot in range(18)]


class ControllerModelAuditTests(unittest.TestCase):
    def test_constrained_prediction_uses_physical_scale_and_keeps_physics_unverified(self):
        nominal = np.zeros((6, 7), dtype=np.float32)
        command = nominal.copy(); command[:, 0] = .04
        desired = np.zeros((7, 3)); desired[1:, 0] = .0025
        positions = np.zeros((7, 3)); positions[1:, 0] = .002
        q = np.zeros((7, 7)); q[1:, 0] = .002
        rotations = np.tile(np.eye(3), (7, 1, 1))
        spec = {'slot': 2, 'family': 'endpoint'}
        budget = {'algorithm': 'SLSQP', 'max_iterations': 80, 'max_predictor_calls': 2400,
                  'max_wall_seconds': 120., 'finite_difference_step': 1e-4, 'ftol': 1e-9,
                  'orientation_constraint_fraction_of_physical_limit': .9,
                  'joint_tolerance_fraction_of_physical_limit': .9,
                  'emitted_constraint_tolerance': 1e-6,
                  'finite_difference_scheme': 'central_second_order_one_sided_at_bounds'}
        physical = dict(command_knots=6, requested_rms_m=.0025, achieved_rms_m=.002,
            error_rms_m=.0005, relative_error_rms=.2, gain=.8, orthogonal_error_rms_m=0.,
            sign_agreements=6, sign_denominator=6, sign_agreement=1., requested_peak_m=.0025,
            achieved_peak_m=.002, requested_endpoint_m=[.0025,0.,0.], achieved_endpoint_m=[.002,0.,0.],
            endpoint_error_m=.0005, endpoint_residual_m=.002, initial_pair_discrepancy_m=0.,
            orientation_change_max_rad=0., joint_limit_violation_max_rad=0.)
        checks = {k: True for k in ('optimizer_converged', 'command_bounds', 'rotation_gripper_bytes',
            'six_commands_executed', 'joint_limits', 'orientation_preserved', 'tracking_rms',
            'projection_gain', 'off_axis', 'endpoint_tracking', 'emitted_constraints')}
        receipt = dict(bridge='causal_constrained_native_dynamics_inverse',
            robot_input_sha256='a'*64, robot_xml_sha256='b'*64, budget=budget,
            request_sha256=hashlib.sha256(nominal.dtype.str.encode()+nominal.tobytes()+desired.tobytes()+('a'*64).encode()).hexdigest(),
            model_scope='robot_and_known_static_table', known_static_table_geometry_used=True,
            future_actual_observations_used=False, dynamic_object_geometry_or_state_used=False,
            observed_contact_points_or_forces_used=False, physical_tracking_verified=False, clipped=False,
            fixed_commands_before_scoring=True, rotation_gripper_bytes_preserved=True,
            physical_thresholds=THRESHOLDS, spec=spec, zero_offset_bypass=False,
            emitted_commands_sha256=hashlib.sha256(command.dtype.str.encode()+command.tobytes()).hexdigest(),
            predictor_calls=2, optimizer_trace=[{'call':1, 'kind':'model_nominal', 'completed':True},
                {'call':2, 'kind':'emitted_command_verification', 'completed':True, 'commands_xyz':command[:,:3].astype(float).tolist(),
                 'squared_error_m2':1.5e-6, 'normalized_position_error':.04}],
            predicted_nominal_positions=np.zeros((7,3)).tolist(), predicted_candidate_positions=positions.tolist(),
            predicted_nominal_orientations=rotations.tolist(), predicted_candidate_orientations=rotations.tolist(),
            predicted_candidate_joint_positions=q.tolist(), predicted_tracking_max_abs_error_m=.0005,
            predicted_physical_metrics=physical, internal_constraint_min=.49945,
            optimizer_success=True, iterations=1, construction_checks=checks, passed=True)
        def fk(joints):
            pose = np.eye(4); pose[0,3] = joints[0]; return pose
        result = verify_inverse(receipt, command, nominal, desired, 'a'*64, 'b'*64,
                                budget, np.tile([-1.,1.],(7,1)), fk, {'thresholds':THRESHOLDS}, spec)
        self.assertTrue(result['construction_passed'])
        self.assertFalse(result['model_prediction_recomputed'])
        self.assertGreater(result['predicted_tracking_max_abs_error_m'], 1e-5)
        budget.update(algorithm='SLSQP_with_first_model_feasible_major_iterate', max_predictor_calls=4800)
        receipt.update(optimizer_success=False, optimizer_status=-100,
                       termination_reason='model_feasible', optimality_claimed=False, major_iterations=1)
        checks['solver_termination_valid'] = checks.pop('optimizer_converged')
        feasible = verify_inverse(receipt, command, nominal, desired, 'a'*64, 'b'*64,
                                  budget, np.tile([-1.,1.],(7,1)), fk, {'thresholds':THRESHOLDS}, spec)
        self.assertTrue(feasible['construction_passed'])
        receipt['optimizer_success'] = True
        with self.assertRaisesRegex(ValueError, 'not solver convergence'):
            verify_inverse(receipt, command, nominal, desired, 'a'*64, 'b'*64,
                           budget, np.tile([-1.,1.],(7,1)), fk, {'thresholds':THRESHOLDS}, spec)
        receipt['optimizer_success'] = False
        receipt['physical_tracking_verified'] = True
        with self.assertRaisesRegex(ValueError, 'Forbidden input or scope'):
            verify_inverse(receipt, command, nominal, desired, 'a'*64, 'b'*64,
                           budget, np.tile([-1.,1.],(7,1)), fk, {'thresholds':THRESHOLDS}, spec)

    def test_rejected_construction_stays_in_full_denominator(self):
        rows = allocated_rows()
        rows[25].update(passed=False, metrics=None, checks={'construction_accepted': False})
        self.assertEqual(summarize_screen_rows(rows),
                         {'screen_passed': False, 'nonzero_passed': 31, 'nonzero_required': 32})

    def test_filtering_or_replacing_failed_slot_is_rejected(self):
        rows = allocated_rows()
        with self.assertRaisesRegex(ValueError, 'allocated'):
            summarize_screen_rows(rows[:-1])
        rows[-1] = copy.deepcopy(rows[0])
        with self.assertRaisesRegex(ValueError, 'allocated'):
            summarize_screen_rows(rows)

    def test_missing_physical_record_cannot_be_marked_passed(self):
        rows = allocated_rows(); rows[2]['metrics'] = None
        with self.assertRaisesRegex(ValueError, 'missing physical'):
            summarize_screen_rows(rows)
        rows = allocated_rows(); rows[2]['checks']['physical_tracking'] = False
        with self.assertRaisesRegex(ValueError, 'acceptance'):
            summarize_screen_rows(rows)

    def test_nominal_failure_does_not_reduce_nonzero_denominator(self):
        rows = allocated_rows()
        rows[0].update(passed=False, checks={'construction_accepted': True, 'physical_tracking': False})
        self.assertEqual(summarize_screen_rows(rows),
                         {'screen_passed': False, 'nonzero_passed': 32, 'nonzero_required': 32})

    def test_threshold_or_source_change_rejected_but_engineering_identity_allowed(self):
        original = {'thresholds': THRESHOLDS, 'sources': [66990, 66991],
                    'bridge': 'critical_response_inverse', 'planner': 'gtdynamics'}
        repaired = copy.deepcopy(original)
        repaired.update(bridge='current_robot_inverse', controller_model={'native_density': 1.2})
        unchanged_experiment(repaired, original)
        for field, value in [('relative_tracking_rms_error_max', .6),
                             ('orientation_change_from_nominal_max_rad', .02),
                             ('position_numerical_allowance_m', .0002)]:
            with self.subTest(field=field):
                wrong = copy.deepcopy(repaired); wrong['thresholds'][field] = value
                with self.assertRaisesRegex(ValueError, 'gates changed'):
                    unchanged_experiment(wrong, original)
        repaired['sources'] = [66990]
        with self.assertRaisesRegex(ValueError, 'gates changed'):
            unchanged_experiment(repaired, original)

    def test_physical_boundary_uses_original_gate_without_model_credit(self):
        nominal = np.zeros((6, 7), dtype=np.float32)
        offsets = np.zeros((7, 3)); offsets[-1, 0] = .005
        metrics = dict(joint_limit_violation_max_rad=.001, orientation_change_max_rad=.01,
            requested_rms_m=.005, error_rms_m=.0026, gain=.5,
            orthogonal_error_rms_m=.0026, endpoint_error_m=.0026,
            endpoint_residual_m=.00135, requested_peak_m=.005)
        good = physical_checks(metrics, 2, 'endpoint', offsets, nominal, nominal, 66, THRESHOLDS)
        self.assertTrue(all(good.values()))
        worse = dict(metrics, orientation_change_max_rad=.010001, gain=.499999)
        bad = physical_checks(worse, 2, 'endpoint', offsets, nominal, nominal, 66, THRESHOLDS)
        self.assertFalse(bad['orientation_preserved']); self.assertFalse(bad['projection_gain'])
        bend = physical_checks(dict(metrics, endpoint_residual_m=.001351), 10, 'bend',
                               offsets, nominal, nominal, 66, THRESHOLDS)
        self.assertFalse(bend['bend_returns'])

    def test_signed_zero_protected_bytes_and_full_six_command_duration(self):
        nominal = np.zeros((6, 7), dtype=np.float32)
        changed = nominal.copy(); changed[0, 3] = -0.0
        m = {'joint_limit_violation_max_rad': 0., 'orientation_change_max_rad': 0.}
        checks = physical_checks(m, 1, 'neutral', np.zeros((7, 3)), changed, nominal, 65, THRESHOLDS)
        self.assertFalse(checks['rotation_gripper_bytes']); self.assertFalse(checks['six_commands_executed'])


if __name__ == '__main__':
    unittest.main()
