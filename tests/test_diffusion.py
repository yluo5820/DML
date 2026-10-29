"""Representation and history contracts; simulator evidence lives in reports."""
import unittest
import importlib.util
from collections import deque

import numpy as np

from dml_pilot.diffusion_backend import DiffusionBackend, rotation_6d_to_matrix, to_sim_actions


@unittest.skipUnless(importlib.util.find_spec('torch') and importlib.util.find_spec('scipy'),
                     'Optional diffusion/robot dependencies are not installed')
class DiffusionContractsTest(unittest.TestCase):
    def test_rotation_rows_and_pose_units(self):
        from scipy.spatial.transform import Rotation
        matrices = Rotation.from_euler('xyz', [[0, 0, 0], [.1, 2.2, -3], [np.pi, 0, 0]]).as_matrix()
        rot = matrices[:, :2, :].reshape(-1, 6)
        np.testing.assert_allclose(rotation_6d_to_matrix(rot), matrices, atol=1e-14)
        action = np.concatenate((np.tile([.2, -.3, 1.1], (3, 1)), rot, np.ones((3, 1))), axis=1)
        sim = to_sim_actions(action)
        np.testing.assert_array_equal(sim[:, :3], action[:, :3])
        np.testing.assert_allclose(Rotation.from_rotvec(sim[:, 3:6]).as_matrix(), matrices, atol=1e-14)
        self.assertGreater(sim[0, 2], 1.)  # absolute pose must not be clipped to delta bounds

    def test_invalid_rotation_rejected(self):
        for rot in (np.zeros((1, 6)), np.array([[1., 0, 0, 2, 0, 0]])):
            with self.assertRaises(ValueError):
                rotation_6d_to_matrix(rot)

    def test_history_and_prediction_snapshot_are_independent(self):
        backend = DiffusionBackend.__new__(DiffusionBackend)
        backend._history = deque([np.zeros(23), np.ones(23)], maxlen=2)
        backend._full_prediction = np.ones((10, 10))
        backend._query_history = np.asarray(backend._history)
        state = backend._policy_state()
        backend._history.append(np.full(23, 2.))
        backend._full_prediction[:] = 2
        backend._restore_policy_state(state)
        np.testing.assert_array_equal(backend._history[0], np.zeros(23))
        np.testing.assert_array_equal(backend._full_prediction, np.ones((10, 10)))
        backend._full_prediction[:] = 3
        np.testing.assert_array_equal(state['full_prediction'], np.ones((10, 10)))

    def test_candidate_generation_preserves_rng_and_unexecuted_tail(self):
        import torch
        from types import SimpleNamespace
        backend = DiffusionBackend.__new__(DiffusionBackend)
        backend._torch = torch
        backend._seed, backend._episode_steps, backend._proposal_pending = 123, 40, True
        full = np.tile([.1, .2, 1.1, 1, 0, 0, 0, 1, 0, 1.], (10, 1)).astype(np.float32)
        backend._full_prediction = full
        backend._query_history = np.ones((2, 23))
        backend.policy = SimpleNamespace(normalizer={'action': SimpleNamespace(params_dict={'scale': torch.ones(10)})})
        def predict(history):
            result = full.copy()
            result[:, 0] += torch.rand(()).item() / 10
            return result
        backend._predict = predict
        rng = torch.get_rng_state().clone()
        bank = backend.candidate_bank(to_sim_actions(full[1:9]), {'translation_meters': .03})
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        for row in bank[2:]:
            np.testing.assert_array_equal(np.asarray(row['full_prediction'])[[0, 9]], full[[0, 9]])
        np.testing.assert_allclose(bank[2]['action'][:, 0] - bank[0]['action'][:, 0], .03, atol=1e-7)
        np.testing.assert_array_equal(bank[3]['action'][:, -1], -np.ones(8))
        recovery = backend.candidate_bank(to_sim_actions(full[1:9]),
                                         {'translation_meters': .03, 'candidate_bank': 'recovery_v1'})
        self.assertEqual(len(recovery), 6)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        np.testing.assert_array_equal(np.asarray(recovery[-1]['full_prediction'])[[0, 9]], full[[0, 9]])
        np.testing.assert_allclose(recovery[-1]['action'][:, 0] - recovery[0]['action'][:, 0], -.03, atol=1e-7)

    def test_policy_only_bank_matches_recovery_samples_and_preserves_context(self):
        import torch
        from types import SimpleNamespace
        backend = DiffusionBackend.__new__(DiffusionBackend)
        backend._torch = torch
        backend._seed, backend._episode_steps, backend._proposal_pending = 123, 40, True
        full = np.tile([.1, .2, 1.1, 1, 0, 0, 0, 1, 0, 1.], (10, 1)).astype(np.float32)
        backend._full_prediction = full
        backend._query_history = np.ones((2, 23))
        backend._history = deque(backend._query_history.copy(), maxlen=2)
        backend.policy = SimpleNamespace(normalizer={'action': SimpleNamespace(params_dict={'scale': torch.ones(10)})})
        calls = []

        def predict(history):
            calls.append(history.copy())
            result = full.copy()
            result[:, 0] += torch.rand(()).item() / 10
            return result

        backend._predict = predict
        nominal = to_sim_actions(full[1:9])
        rng = torch.get_rng_state().clone()
        context = backend.source_context()
        original = backend.candidate_bank(nominal, {'translation_meters': .03})
        recovery = backend.candidate_bank(nominal, {'translation_meters': .03, 'candidate_bank': 'recovery_v1'})
        before = len(calls)
        # Policy-only generation does not require or construct translation edits.
        policy_only = backend.candidate_bank(nominal, {'candidate_bank': 'policy_only_v1'})
        self.assertEqual(len(calls) - before, 2)
        self.assertEqual([r['candidate_id'] for r in policy_only],
                         ['nominal', 'policy_sample', 'policy_sample_2'])
        self.assertEqual([r['candidate_id'] for r in recovery[:4]],
                         [r['candidate_id'] for r in original])
        for expected, actual in zip(original, recovery[:4]):
            np.testing.assert_array_equal(expected['action'], actual['action'])
            self.assertEqual(expected['full_prediction'], actual['full_prediction'])
        by_id = {r['candidate_id']: r for r in recovery}
        for row in policy_only:
            expected = by_id[row['candidate_id']]
            np.testing.assert_array_equal(row['action'], expected['action'])
            self.assertEqual(row['full_prediction'], expected['full_prediction'])
            self.assertEqual(row['action_distance'], expected['action_distance'])
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertEqual(context, backend.source_context())
        self.assertTrue(backend._proposal_pending)
        np.testing.assert_array_equal(nominal, policy_only[0]['action'])
        np.testing.assert_array_equal(backend._history, np.ones((2, 23)))
        before = len(calls)
        with self.assertRaisesRegex(ValueError, 'Unknown candidate bank'):
            backend.candidate_bank(nominal, {'candidate_bank': 'unknown'})
        self.assertEqual(len(calls), before)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))


if __name__ == '__main__':
    unittest.main()
