import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from label_coverage_diagnostic import partitions, reliability, coverage, standardize


class ReliabilityCoverageTests(unittest.TestCase):
    def test_balanced_partition_enumeration(self):
        parts = partitions()
        self.assertEqual(len(parts), 35)
        self.assertEqual(len({tuple(a) for a, b in parts}), 35)
        for a, b in parts:
            self.assertEqual(len(a), 4); self.assertEqual(len(b), 4)
            self.assertEqual(set(a) | set(b), set(range(8)))
            self.assertFalse(set(a) & set(b))

    def test_stable_action_signal(self):
        y = np.zeros((3, 5, 8)); y[:, 1] = 1
        r, arrays = reliability(y, 1, 100)
        self.assertEqual(r['opposite_half_gain'], 1)
        self.assertEqual(r['same_half_apparent_gain'], 1)
        self.assertEqual(r['exact_choice_agreement'], 1)
        self.assertEqual(r['opposite_half_concordance']['mean'], 1)
        self.assertTrue(np.all(arrays['effect_variance'] == 0))

    def test_common_randomness_cancels_and_ties_are_exposed(self):
        y = np.broadcast_to(np.array([0, 1]*4), (3, 5, 8)).copy()
        r, arrays = reliability(y, 1, 100)
        self.assertEqual(r['opposite_half_gain'], 0)
        self.assertEqual(r['either_half_tie_fraction'], 1)
        self.assertIsNone(r['opposite_half_concordance']['mean'])
        self.assertEqual(r['estimated_mean_variance'], 0)
        self.assertEqual(r['zero_variance_action_labels'], 12)

    def test_random_variance_matches_balanced_half_identity(self):
        y = np.random.default_rng(42).integers(0, 2, (7, 5, 8))
        _, arrays = reliability(y, 1, 100)
        np.testing.assert_allclose(arrays['effect_variance'], arrays['partition_variance'], atol=1e-15)

    def test_coverage_excludes_self_and_preserves_constant_drift(self):
        x = np.array([[0., 1.], [2., 1.], [10., 1.]])
        d = np.array([[11., 2.]])
        a, b, meta = standardize(x, d, 1e-6)
        self.assertEqual(meta['development_changed_omitted_coordinates'], 1)
        effects = np.repeat(np.array([[0.], [.2], [1.]]), 4, axis=1)
        _, out = coverage(a, b, effects, effects[:1], np.zeros_like(effects), np.zeros((1, 4)), {}, ks=(1, 2))
        np.testing.assert_array_equal(out['train_neighbor_indices'][:, 0], [1, 0, 1])
        np.testing.assert_array_equal(out['selection_neighbor_indices'][0], [2, 1])
        np.testing.assert_allclose(out['train_knn1_error'], [.04, .04, .64])


if __name__ == '__main__':
    unittest.main()
