import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from advantage_critic import (ActionCritic, choose_actions, conservative_advantages,
    load_ensemble, pairwise_loss, predict_ensemble, relative_advantages, select_gate,
    ungated_actions, validate_features)
from train_advantage_critic import load_data, train


class AdvantageCriticTests(unittest.TestCase):
    def test_pairwise_direction_and_gradients(self):
        labels = torch.tensor([[1., 0., 0.]])
        right = torch.tensor([[2., -1., -2.]], requires_grad=True)
        wrong = -right.detach()
        self.assertLess(pairwise_loss(right, labels), pairwise_loss(wrong, labels))
        pairwise_loss(right, labels).backward()
        self.assertLess(float(right.grad[0, 0]), 0)
        self.assertTrue(torch.all(right.grad[0, 1:] > 0))

    def test_all_tied_outcomes_have_zero_ranking_loss(self):
        logits = torch.randn(2, 3, requires_grad=True)
        labels = torch.tensor([[0., 0., 0.], [1., 1., 1.]])
        loss = pairwise_loss(logits, labels)
        self.assertEqual(float(loss), 0)
        loss.backward()
        torch.testing.assert_close(logits.grad, torch.zeros_like(logits))

    def test_nominal_advantage_and_spread_are_zero(self):
        scores = np.array([[[2., 3., 5.]], [[-8., -7., -6.]], [[4., 5., 7.]]])
        np.testing.assert_array_equal(relative_advantages(scores)[:, :, 0], 0)
        np.testing.assert_array_equal(conservative_advantages(scores)[:, 0], 0)
        np.testing.assert_array_equal(choose_actions(scores, "never"), [0])

    def test_strict_threshold_and_candidate_tie_rules(self):
        scores = np.array([[[0., 1., 1.], [2., 2., 2.]]]*3)
        np.testing.assert_array_equal(choose_actions(scores, 0.), [1, 0])
        np.testing.assert_array_equal(choose_actions(scores, 1.), [0, 0])
        np.testing.assert_array_equal(ungated_actions(scores), [1, 0])

    def test_gate_validation_ties_prefer_fewer_interventions_then_larger_threshold(self):
        scores = np.array([[[0., 1., .5], [0., .5, .2]]]*3)
        outcomes = np.ones((2, 3))
        selected = select_gate(scores, outcomes, [0., .25, 1., "never"])
        self.assertEqual(selected["threshold"], "never")
        outcomes = np.array([[0., 1., 0.], [0., 1., 0.]])
        selected = select_gate(scores, outcomes, [0., .25, 1., "never"])
        self.assertEqual(selected["threshold"], .25)

    def test_population_spread_penalty(self):
        scores = np.array([[[0., 3., 1.]], [[0., 0., 1.]], [[0., 0., 1.]]])
        expected = scores.mean(axis=0) - scores.std(axis=0, ddof=0)
        np.testing.assert_allclose(conservative_advantages(scores), expected)
        np.testing.assert_array_equal(choose_actions(scores, 0.), [2])

    def test_shape_validation(self):
        for invalid in (np.zeros((3, 126)), np.zeros((1, 3, 125)), np.zeros((0, 3, 126))):
            with self.assertRaises(ValueError):
                validate_features(invalid)
        with self.assertRaises(ValueError):
            choose_actions(np.zeros((3, 2)), 0)
        with self.assertRaises(ValueError):
            choose_actions(np.zeros((3, 2, 3)), -.1)

    def test_train_only_normalization_reload_and_checkpoint_integrity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rng = np.random.default_rng(123)
            x = rng.normal(size=(4, 3, 126)).astype(np.float32)
            vx = rng.normal(size=(2, 3, 126)).astype(np.float32) + 20
            labels = np.array([[1, 0, 1], [0, 1, 0], [1, 1, 1], [0, 0, 0]], np.float32)
            np.savez(root/'input.npz', train_x=x, train_y=labels, validation_x=vx,
                     validation_y=np.array([[1, 0, 0], [0, 1, 0]], np.float32),
                     train_seeds=np.arange(4), validation_seeds=np.arange(10, 12))
            config = {"model": {"hidden": [4, 4], "seeds": [11, 22, 33], "updates": 2,
                "batch_states": 2, "lr": .001, "weight_decay": .001, "pair_weight": 1.,
                "gate_penalty": 1., "gate_thresholds": [0., .25, "never"], "std_floor": .01}}
            (root/'protocol.json').write_text(json.dumps(config))
            train(root/'input.npz', root/'protocol.json', root/'models')
            for method in ('bce', 'pairwise'):
                loaded = load_ensemble(root/'models', method)
                again = load_ensemble(root/'models', method)
                np.testing.assert_array_equal(predict_ensemble(loaded, vx), predict_ensemble(again, vx))
                self.assertEqual(predict_ensemble(loaded, vx).shape, (3, 2, 3))
                np.testing.assert_allclose(loaded[0].feature_mean.numpy(), x.mean(axis=(0, 1), dtype=np.float64), rtol=1e-5, atol=1e-7)
            self.assertTrue((root/'models/selection.json').exists())
            with (root/'models/bce-seed11.pt').open('ab') as stream:
                stream.write(b'changed')
            with self.assertRaises(ValueError):
                load_ensemble(root/'models', 'bce')

    def test_episode_overlap_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'input.npz'
            np.savez(path, train_x=np.zeros((1, 3, 126)), train_y=np.zeros((1, 3)),
                     validation_x=np.zeros((1, 3, 126)), validation_y=np.zeros((1, 3)),
                     train_seeds=np.array([1]), validation_seeds=np.array([1]))
            with self.assertRaises(ValueError):
                load_data(path)


if __name__ == '__main__':
    unittest.main()
