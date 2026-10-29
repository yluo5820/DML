import importlib.util
from pathlib import Path
import unittest

import numpy as np

spec = importlib.util.spec_from_file_location("branch_pilot", Path(__file__).parents[1] / "scripts/run_branch_supervision_pilot.py")
pilot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pilot)


class BranchPilotContracts(unittest.TestCase):
    def test_equal_labels_and_matched_candidate_marginals(self):
        for seed in (11, 22, 33):
            arms = {arm: pilot.allocation(arm, 48, seed) for arm in pilot.ARMS}
            for pairs in arms.values():
                self.assertEqual(len(pairs), 48)
                self.assertEqual(len(set(map(tuple, pairs))), 48)
            self.assertEqual(len(set(arms['one_per_state'][:, 0])), 48)
            self.assertEqual(len(set(arms['paired_branches'][:, 0])), 16)
            for arm in ('one_per_state', 'paired_branches'):
                np.testing.assert_array_equal(np.bincount(arms[arm][:, 1]), [16, 16, 16])

    def test_features_exclude_outcomes_and_unexecuted_slots(self):
        source = {'observation_history': np.zeros((2, 23))}
        row = {'full_prediction': np.zeros((10, 10)), 'success': False}
        before = pilot.feature(source, row)
        row['success'] = True
        row['full_prediction'][[0, 9]] = 999
        np.testing.assert_array_equal(before, pilot.feature(source, row))
        row['full_prediction'][1, 0] = 1
        self.assertFalse(np.array_equal(before, pilot.feature(source, row)))

    def test_nominal_ties_and_rescue_accounting(self):
        outcomes = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 0.]])
        ties = pilot.evaluate(outcomes, np.zeros_like(outcomes))
        self.assertEqual(ties['choice_indices'], [0, 0, 0])
        self.assertEqual(ties['failure_AUROC'], .5)
        best = pilot.evaluate(outcomes, outcomes)
        self.assertEqual(best['rescued_nominal_failures'], 1)
        self.assertEqual(best['lost_nominal_successes'], 0)
        self.assertEqual(best['informative_pair_accuracy'], 1)

    def test_allocation_reproducibility(self):
        for arm in pilot.ARMS:
            np.testing.assert_array_equal(pilot.allocation(arm, 48, 11), pilot.allocation(arm, 48, 11))
        self.assertFalse(np.array_equal(pilot.allocation('paired_branches', 48, 11), pilot.allocation('paired_branches', 48, 22)))

    def test_auc_direction(self):
        self.assertEqual(pilot.auc([0, 1], [0., 1.]), 1)
        self.assertEqual(pilot.auc([0, 1], [1., 0.]), 0)


if __name__ == '__main__':
    unittest.main()
