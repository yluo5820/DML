"""Focused, simulator-free tests for mechanism translation corrections."""

import json
import unittest

import numpy as np

from dml_pilot.mechanism_actions import audit_correction, correct_chunk, geometric_probe


class MechanismActionsTests(unittest.TestCase):
    def setUp(self):
        self.full = np.linspace(-0.7, 0.9, 100, dtype=np.float32).reshape(10, 10)
        self.full[0, 0] = np.float32(-0.0)
        self.full[9, 8] = np.float32(-0.0)
        self.full[2, 5] = np.float32(-0.0)
        self.limits = np.array([0.02, 0.01, 0.005])

    def assertBitsEqual(self, left, right):
        np.testing.assert_array_equal(left.view(np.uint32), right.view(np.uint32))

    def test_expected_envelope_and_preserved_components(self):
        z = np.array([1.0, -0.5, 0.25])
        result = correct_chunk(self.full, z, self.limits)
        weights = np.array([np.sin(np.pi * row / 9) ** 2 for row in range(1, 9)])
        expected = (
            self.full[1:9, :3].astype(np.float64)
            + weights[:, None] * (self.limits * z)[None, :]
        ).astype(np.float32)
        self.assertEqual(result.dtype, np.dtype(np.float32))
        self.assertBitsEqual(result[1:9, :3], expected)
        self.assertBitsEqual(result[[0, 9]], self.full[[0, 9]])
        self.assertBitsEqual(result[:, 3:], self.full[:, 3:])
        audit = audit_correction(self.full, result, z, self.limits)
        self.assertTrue(audit["passed"])
        self.assertEqual(audit["float32_rounding_tolerance_ulps"], 1)
        json.dumps(audit, allow_nan=False)

    def test_no_input_mutation_or_shared_prediction_memory(self):
        z = np.array([0.5, -0.5, 1.0])
        full_before, z_before, limits_before = self.full.copy(), z.copy(), self.limits.copy()
        result = correct_chunk(self.full, z, self.limits)
        self.assertFalse(np.shares_memory(result, self.full))
        self.assertBitsEqual(self.full, full_before)
        np.testing.assert_array_equal(z, z_before)
        np.testing.assert_array_equal(self.limits, limits_before)

    def test_zero_preserves_every_bit_including_executable_signed_zero(self):
        self.full[4, 1] = np.float32(-0.0)
        result = correct_chunk(self.full, [-0.0, 0.0, -0.0], self.limits)
        self.assertBitsEqual(result, self.full)
        self.assertIsNot(result, self.full)
        audit = audit_correction(self.full, result, np.zeros(3), self.limits)
        self.assertTrue(audit["zero_correction_bitwise_equal"])

    def test_probe_order_axis_and_independent_arrays(self):
        before = self.full.copy()
        probe = geometric_probe(self.full, "y", self.limits)
        self.assertEqual(
            [item["candidate_id"] for item in probe],
            ["nominal", "minus_full", "minus_half", "plus_half", "plus_full"],
        )
        for item, amplitude in zip(probe, [0.0, -1.0, -0.5, 0.5, 1.0]):
            np.testing.assert_array_equal(item["z"], [0.0, amplitude, 0.0])
            audit_correction(self.full, item["full_prediction"], item["z"], self.limits)
            self.assertFalse(np.shares_memory(item["full_prediction"], self.full))
        self.assertBitsEqual(probe[0]["full_prediction"], self.full)
        self.assertBitsEqual(before, self.full)
        probe[1]["z"][0] = 1.0
        probe[1]["full_prediction"][0, 0] = 10.0
        self.assertEqual(probe[2]["z"][0], 0.0)
        self.assertBitsEqual(probe[2]["full_prediction"][[0, 9]], self.full[[0, 9]])
        for axis in (0, 1, 2, np.int64(2), "x", "z"):
            self.assertEqual(len(geometric_probe(self.full, axis, self.limits)), 5)

    def test_invalid_z(self):
        for bad in ([0.0, 0.0], [[0.0, 0.0, 0.0]], [np.nan, 0, 0],
                    [np.inf, 0, 0], [1.0001, 0, 0], [-1.0001, 0, 0],
                    [0j, 0, 0], ["0", "0", "0"]):
            with self.subTest(z=bad), self.assertRaises(ValueError):
                correct_chunk(self.full, bad, self.limits)

    def test_invalid_limits(self):
        for bad in ([1, 1], [[1, 1, 1]], [0, 1, 1], [-1, 1, 1],
                    [np.nan, 1, 1], [np.inf, 1, 1]):
            with self.subTest(limits=bad), self.assertRaises(ValueError):
                correct_chunk(self.full, np.zeros(3), bad)

    def test_invalid_predictions(self):
        for bad in (self.full[:9], self.full[:, :9], self.full.astype(np.float64)):
            with self.subTest(shape=bad.shape, dtype=bad.dtype), self.assertRaises(ValueError):
                correct_chunk(bad, np.zeros(3), self.limits)
        for nonfinite in (np.inf, -np.inf, np.nan):
            bad = self.full.copy()
            bad[9, 9] = nonfinite
            with self.subTest(value=nonfinite), self.assertRaises(ValueError):
                correct_chunk(bad, np.zeros(3), self.limits)

    def test_invalid_probe_axis(self):
        for bad in (-1, 3, 1.0, True, "yaw", None):
            with self.subTest(axis=bad), self.assertRaises(ValueError):
                geometric_probe(self.full, bad, self.limits)

    def test_audit_detects_modified_tail_rotation_and_gripper(self):
        z = np.array([0.5, 0.0, 0.0])
        for row, column, message in ((9, 0, "unexecuted"), (0, 2, "unexecuted"),
                                     (3, 5, "rotation"), (5, 9, "gripper")):
            candidate = correct_chunk(self.full, z, self.limits)
            candidate[row, column] += np.float32(0.1)
            with self.subTest(row=row, column=column), self.assertRaisesRegex(ValueError, message):
                audit_correction(self.full, candidate, z, self.limits)

    def test_audit_detects_bit_only_changes(self):
        self.full[2, 4] = np.float32(-0.0)
        candidate = correct_chunk(self.full, [0, 0, 0], self.limits)
        candidate[2, 4] = np.float32(0.0)
        with self.assertRaisesRegex(ValueError, "bitwise"):
            audit_correction(self.full, candidate, [0, 0, 0], self.limits)
        self.full[2, 0] = np.float32(-0.0)
        candidate = self.full.copy()
        candidate[2, 0] = np.float32(0.0)
        with self.assertRaisesRegex(ValueError, "zero correction"):
            audit_correction(self.full, candidate, [0, 0, 0], self.limits)

    def test_audit_rejects_limit_violation_and_wrong_envelope(self):
        z = [0.5, 0.0, 0.0]
        candidate = correct_chunk(self.full, z, self.limits)
        candidate[1, 0] = self.full[1, 0] + np.float32(0.1)
        with self.assertRaisesRegex(ValueError, "exceeds limits"):
            audit_correction(self.full, candidate, z, self.limits)
        candidate = correct_chunk(self.full, z, self.limits)
        candidate[1, 0] = self.full[1, 0] + np.float32(0.005)
        with self.assertRaisesRegex(ValueError, "envelope"):
            audit_correction(self.full, candidate, z, self.limits)

    def test_audit_rejects_malformed_candidate_and_parameters(self):
        for bad in (self.full[:9], self.full.astype(np.float64), np.full((10, 10), np.nan, dtype=np.float32)):
            with self.subTest(shape=bad.shape), self.assertRaises(ValueError):
                audit_correction(self.full, bad, [0, 0, 0], self.limits)
        with self.assertRaises(ValueError):
            audit_correction(self.full, self.full, [2, 0, 0], self.limits)
        with self.assertRaises(ValueError):
            audit_correction(self.full, self.full, [0, 0, 0], [0, 1, 1])

    def test_audit_accounts_for_float32_absolute_coordinate_rounding(self):
        full = np.zeros((10, 10), dtype=np.float32)
        full[1:9, :3] = np.float32(2**20)
        limits = np.array([0.1, 0.1, 0.1])
        candidate = correct_chunk(full, [1, 1, 1], limits)
        # One rounded displacement is 0.125 m despite a requested 0.1 m limit.
        self.assertGreater(float(np.max(candidate[1:9, :3] - full[1:9, :3])), 0.1)
        audit = audit_correction(full, candidate, [1, 1, 1], limits)
        self.assertTrue(audit["residual_within_limits"])
        self.assertEqual(audit["max_float32_rounding_tolerance_m"], 0.125)

    def test_rejects_overflowing_correction(self):
        with self.assertRaisesRegex(ValueError, "finite"):
            correct_chunk(self.full, [1, 0, 0], [1e300, 1, 1])


if __name__ == "__main__":
    unittest.main()
