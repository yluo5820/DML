import copy
import json
import unittest

import numpy as np

from dml_pilot.policy_refinement import (
    command_bounds_report,
    command_representatives,
    commands_from_offsets,
    commands_from_offsets_response_model,
    family_basis,
    refinement_specs,
    requested_offsets,
    tracking_metrics,
)


class PolicyRefinementTests(unittest.TestCase):
    def test_basis_boundaries_and_discrete_normalization(self):
        for horizon in (2, 6, 9):
            for family in ("endpoint", "bend"):
                b = family_basis(family, horizon)
                self.assertEqual(b.shape, (horizon + 1,))
                self.assertEqual(b[0], 0)
                self.assertAlmostEqual(np.mean(b[1:] ** 2), 1, places=14)
                self.assertTrue(np.all(b >= 0))
                if family == "endpoint":
                    self.assertTrue(np.all(np.diff(b) > 0))
                else:
                    self.assertEqual(b[-1], 0)
                    np.testing.assert_allclose(b, b[::-1], atol=1e-14, rtol=0)

    def test_complete_bank_order_symmetry_and_independent_descriptors(self):
        specs = refinement_specs()
        self.assertEqual(len(specs), 18)
        self.assertEqual([s["slot"] for s in specs], list(range(18)))
        self.assertEqual([s["family"] for s in specs], ["nominal", "neutral"] + ["endpoint"] * 8 + ["bend"] * 8)
        self.assertEqual(len({s["name"] for s in specs}), 18)
        for a, b in zip(specs[2::2], specs[3::2]):
            da, db = requested_offsets(a), requested_offsets(b)
            np.testing.assert_array_equal(da, -db)
            self.assertAlmostEqual(np.sqrt(np.mean(np.sum(da[1:] ** 2, axis=1))), a["rms_m"], places=14)
            self.assertTrue(np.all(da[:, 2] == 0))
        specs[0]["name"] = "mutated"
        self.assertEqual(refinement_specs()[0]["name"], "nominal")
        json.dumps(refinement_specs(), allow_nan=False)

    def test_command_bridge_matches_independent_ideal_integrator(self):
        rng = np.random.default_rng(2101)
        original = rng.uniform(-0.2, 0.2, (6, 7)).astype(np.float64)
        scale = np.array([0.05, 0.04, 0.03])
        for spec in refinement_specs()[2:]:
            offsets = requested_offsets(spec)
            revised, report = commands_from_offsets(original, offsets, np.diag(scale))
            self.assertTrue(report["passed"])
            nominal_position = np.zeros(3)
            revised_position = np.zeros(3)
            for k in range(6):
                nominal_position += scale * original[k, :3]
                revised_position += scale * revised[k, :3]
                np.testing.assert_allclose(revised_position - nominal_position, offsets[k + 1], atol=2e-17, rtol=1e-13)
            self.assertFalse(report["physical_tracking_verified"])

    def test_native_dtype_and_protected_bytes_are_preserved(self):
        for dtype in (np.float32, np.float64):
            nominal = np.linspace(-0.7, 0.7, 42).reshape(6, 7).astype(dtype)
            nominal[0, 3:] = np.array([-0.0, 0.0, -0.0, 1.0], dtype=dtype)
            before = nominal.tobytes()
            changed, report = commands_from_offsets(nominal, requested_offsets(refinement_specs()[2]), 0.05)
            self.assertEqual(changed.dtype, nominal.dtype)
            self.assertEqual(changed[:, 3:].tobytes(), nominal[:, 3:].tobytes())
            self.assertEqual(nominal.tobytes(), before)
            self.assertTrue(report["rotation_gripper_bytes_preserved"])
            zero, receipt = commands_from_offsets(nominal, np.zeros((7, 3)), 0.05)
            self.assertEqual(zero.tobytes(), before)
            self.assertTrue(receipt["zero_offset_bypass"])
            self.assertFalse(np.shares_memory(zero, nominal))

    def test_out_of_bounds_are_reported_never_clipped(self):
        nominal = np.zeros((6, 7), dtype=np.float32)
        nominal[:, 0] = 0.99
        offsets = requested_offsets(next(s for s in refinement_specs() if s["family"] == "endpoint" and s["axis"] == 0 and s["sign"] == 1))
        commands, report = commands_from_offsets(nominal, offsets, 0.05)
        self.assertFalse(report["passed"])
        self.assertGreater(report["out_of_bounds_count"], 0)
        self.assertGreater(float(commands[:, 0].max()), 1)
        self.assertFalse(report["clipped"])
        self.assertTrue(all(channel == 0 for _, channel in report["out_of_bounds"]))
        np.testing.assert_array_equal(nominal[:, 0], np.full(6, 0.99, dtype=np.float32))
        lo, hi = np.full(7, -2), np.full(7, 2)
        self.assertTrue(command_bounds_report(commands, lo, hi)["passed"])

    def test_rounding_cannot_hide_out_of_bounds(self):
        nominal = np.zeros((6, 7), dtype=np.float32)
        nominal[0, 0] = 1.0
        offsets = np.zeros((7, 3)); offsets[1:, 0] = 1e-10
        commands, report = commands_from_offsets(nominal, offsets, 0.05)
        self.assertEqual(commands[0, 0], 1)
        self.assertFalse(report["passed"])
        self.assertEqual(report["out_of_bounds_count"], 0)
        self.assertEqual(report["unrounded_out_of_bounds"], [[0, 0]])

    def test_exact_dedup_retains_fallback_slots_and_signed_zero(self):
        a = np.zeros((6, 7), dtype=np.float32)
        b = a.copy(); b[0, 0] = -0.0
        c = a.copy(); c[0, 0] = np.nextafter(np.float32(0), np.float32(1))
        bank = [a, a.copy(), b, c, a.copy(), c.copy(), a.astype(np.float64)]
        self.assertEqual(command_representatives(bank), [0, 0, 2, 3, 0, 3, 6])
        representative_outcomes = {0: 1.0, 2: 0.0, 3: 0.0, 6: 0.0}
        means = [representative_outcomes[r] for r in command_representatives(bank)]
        self.assertEqual(np.mean(means), 3 / 7)
        self.assertEqual(len(command_representatives(bank)), len(bank))

    def test_response_model_matches_independent_differential_equation_integrator(self):
        """Numerically integrate the OSC ODE, not the inversion coefficients."""
        nominal = np.random.default_rng(2201).uniform(-0.1, 0.1, (6, 7))
        scale = np.array([0.05, 0.04, 0.03])
        stiffness = np.array([150.0, 120.0, 180.0])
        period = 0.05
        damping = 2 * np.sqrt(stiffness)
        for spec in refinement_specs()[2:]:
            desired = requested_offsets(spec)
            commands, report = commands_from_offsets_response_model(
                nominal, desired, scale, stiffness=stiffness, control_period=period,
            )
            self.assertTrue(report["passed"])
            positions = np.zeros((2, 3))
            velocities = np.zeros((2, 3))
            achieved = [np.zeros(3)]
            for k in range(6):
                goals = positions + scale * np.stack((nominal[k, :3], commands[k, :3]))
                state = np.stack((positions, velocities))

                def derivative(s):
                    return np.stack((s[1], stiffness * (goals - s[0]) - damping * s[1]))

                dt = period / 100
                for _ in range(100):
                    k1 = derivative(state)
                    k2 = derivative(state + dt * k1 / 2)
                    k3 = derivative(state + dt * k2 / 2)
                    k4 = derivative(state + dt * k3)
                    state += dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
                positions, velocities = state
                achieved.append(positions[1] - positions[0])
            np.testing.assert_allclose(achieved, desired, atol=2e-12, rtol=0)
            np.testing.assert_allclose(velocities[1] - velocities[0], report["response_model"]["model_predicted_residual_velocity_m_s"][-1], atol=2e-11, rtol=0)
            self.assertFalse(report["physical_tracking_verified"])
            self.assertFalse(report["response_model"]["fitted_from_tracking"])

    def test_response_model_preserves_nominal_dtype_bytes_and_reports_bounds(self):
        for dtype in (np.float32, np.float64):
            nominal = np.linspace(-0.1, 0.1, 42).reshape(6, 7).astype(dtype)
            nominal[0] = np.array([-0.0, 0.0, -0.0, -0.0, 0.0, -0.0, 1.0], dtype=dtype)
            before = nominal.tobytes()
            unchanged, receipt = commands_from_offsets_response_model(nominal, np.zeros((7, 3)), 0.05)
            self.assertEqual(unchanged.tobytes(), before)
            self.assertFalse(np.shares_memory(unchanged, nominal))
            self.assertTrue(receipt["zero_offset_bypass"])
            changed, receipt = commands_from_offsets_response_model(nominal, requested_offsets(refinement_specs()[3]), 0.05)
            self.assertEqual(changed.dtype, nominal.dtype)
            self.assertEqual(changed[:, 3:].tobytes(), nominal[:, 3:].tobytes())
            self.assertEqual(nominal.tobytes(), before)
            json.dumps(receipt, allow_nan=False)
        nominal = np.zeros((6, 7), dtype=np.float32)
        nominal[:, 0] = 0.99
        changed, receipt = commands_from_offsets_response_model(nominal, requested_offsets(refinement_specs()[3]), 0.05)
        self.assertFalse(receipt["passed"])
        self.assertFalse(receipt["clipped"])
        self.assertGreater(changed[:, 0].max(), 1)
        self.assertGreater(receipt["out_of_bounds_count"], 0)
        nominal[0, 0] = 1.0
        tiny = np.zeros((7, 3)); tiny[1:, 0] = 1e-11
        changed, receipt = commands_from_offsets_response_model(nominal, tiny, 0.05)
        self.assertEqual(changed[0, 0], 1.0)
        self.assertFalse(receipt["passed"])
        self.assertIn([0, 0], receipt["unrounded_out_of_bounds"])

    def test_response_model_rejects_unverified_or_invalid_parameters(self):
        nominal = np.zeros((6, 7), dtype=np.float64)
        offsets = np.zeros((7, 3))
        for field, bad_values in {
            "stiffness": [0, -1, np.nan, np.inf, True, [150, 150], [150, 0, 150]],
            "control_period": [0, -1, np.nan, np.inf, True, [0.05]],
            "damping_ratio": [0, 0.9, 1.1, np.nan, True, [1]],
        }.items():
            for value in bad_values:
                with self.subTest(field=field, value=value):
                    with self.assertRaises(ValueError):
                        commands_from_offsets_response_model(nominal, offsets, 0.05, **{field: value})
        for bad in (np.zeros((6, 3)), np.full((7, 3), np.inf), np.ones((7, 3))):
            with self.assertRaises(ValueError):
                commands_from_offsets_response_model(nominal, bad, 0.05)

    def test_tracking_gain_sign_and_endpoint_have_explicit_denominators(self):
        reference = np.tile([0.3, 0.4, 0.7], (7, 1))
        requested = requested_offsets(refinement_specs()[10])
        perfect = tracking_metrics(reference + requested, reference, requested)
        self.assertAlmostEqual(perfect["gain"], 1.0, places=12)
        self.assertAlmostEqual(perfect["relative_error_rms"], 0, places=12)
        self.assertEqual(perfect["sign_denominator"], 5)
        self.assertEqual(perfect["sign_agreement"], 1)
        self.assertEqual(perfect["endpoint_residual_m"], 0)
        opposite = tracking_metrics(reference - requested, reference, requested)
        self.assertAlmostEqual(opposite["gain"], -1.0, places=12)
        self.assertAlmostEqual(opposite["relative_error_rms"], 2, places=12)
        self.assertEqual(opposite["sign_agreement"], 0)
        half = tracking_metrics(reference + 0.5 * requested, reference, requested)
        self.assertAlmostEqual(half["gain"], 0.5, places=12)
        self.assertAlmostEqual(half["relative_error_rms"], 0.5, places=12)
        unchanged = tracking_metrics(reference, reference, np.zeros_like(requested))
        self.assertIsNone(unchanged["gain"])
        self.assertIsNone(unchanged["relative_error_rms"])
        self.assertIsNone(unchanged["sign_agreement"])
        json.dumps(unchanged, allow_nan=False)

    def test_tracking_reports_cross_axis_error_and_start_discrepancy(self):
        reference = np.zeros((7, 3))
        requested = requested_offsets(refinement_specs()[3])
        actual = requested.copy(); actual[1:, 2] = 0.001; actual[0, 1] = 0.002
        report = tracking_metrics(actual, reference, requested)
        self.assertAlmostEqual(report["gain"], 1)
        self.assertAlmostEqual(report["orthogonal_error_rms_m"], 0.001)
        self.assertAlmostEqual(report["initial_pair_discrepancy_m"], 0.002)
        self.assertAlmostEqual(report["endpoint_error_m"], 0.001)

    def test_invalid_shapes_values_units_and_descriptors_are_rejected(self):
        nominal = np.zeros((6, 7), dtype=np.float32)
        offsets = np.zeros((7, 3))
        for bad_h in (0, 1, 6.0, True):
            with self.assertRaises(ValueError): family_basis("endpoint", bad_h)
        with self.assertRaises(ValueError): family_basis("unknown")
        for key, value in [("axis", 2), ("axis", True), ("sign", 0), ("sign", True), ("rms_m", -0.01), ("rms_m", np.nan), ("rms_m", [0.001]), ("family", "bad")]:
            spec = copy.deepcopy(refinement_specs()[2]); spec[key] = value
            with self.assertRaises(ValueError): requested_offsets(spec)
        for bad in (np.zeros((6, 6)), np.zeros((6, 7), dtype=int), np.full((6, 7), np.nan)):
            with self.assertRaises(ValueError): commands_from_offsets(bad, offsets, 0.05)
        for bad in (np.zeros((6, 3)), np.full((7, 3), np.inf), np.ones((7, 3))):
            with self.assertRaises(ValueError): commands_from_offsets(nominal, bad, 0.05)
        for bad in (0, -0.05, np.nan, [0.05, 0.05], [[1, 1, 0], [0, 1, 0], [0, 0, 1]]):
            with self.assertRaises(ValueError): commands_from_offsets(nominal, offsets, bad)
        with self.assertRaises(ValueError): command_bounds_report(nominal, 1, -1)
        with self.assertRaises(ValueError): tracking_metrics(offsets[:-1], offsets, offsets)


if __name__ == "__main__":
    unittest.main()
