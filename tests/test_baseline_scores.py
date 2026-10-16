import unittest
import numpy as np

from dml_pilot.baseline_scores import mmd_rbf, temporal_mmd


class TemporalScoreTest(unittest.TestCase):
    def test_identical_distributions_and_degenerate_bandwidth(self):
        x = np.random.default_rng(14).normal(size=(8, 3))
        self.assertAlmostEqual(mmd_rbf(x, x, 'median'), 0., places=14)
        self.assertEqual(mmd_rbf(np.ones((8, 3)), np.ones((8, 3)), 'median'), 0.)
        self.assertGreater(mmd_rbf(x, x+5, gamma=1.), .1)

    def test_overlap_uses_same_future_time_and_ignores_unrelated_slots(self):
        rng = np.random.default_rng(8)
        previous = rng.normal(size=(8, 10, 10))
        current = rng.normal(size=(8, 10, 10))
        current[:, 1, :3] = previous[:, 9, :3]
        self.assertAlmostEqual(temporal_mmd(current, previous), 0., places=14)
        current[:, 0, :3] += 100  # past slot is irrelevant
        current[:, 2:, :3] += 100  # later times have no matching previous prediction
        self.assertAlmostEqual(temporal_mmd(current, previous), 0., places=14)
        current[:, 1, :3] += 100
        self.assertGreater(temporal_mmd(current, previous), .1)

    def test_no_overlap_and_nonfinite_data_are_rejected(self):
        x = np.zeros((8, 10, 10))
        with self.assertRaisesRegex(ValueError, 'No overlapping'):
            temporal_mmd(x, x, execution_steps=9)
        with self.assertRaises(ValueError):
            mmd_rbf(np.ones((8, 3)), np.full((8, 3), np.nan))


if __name__ == '__main__':
    unittest.main()
