"""Equation, causality and leakage checks; these are NOT paper reproductions."""
import math
import unittest

import numpy as np
import torch

from dml_pilot.paper_baselines.foresight import CausalFailureTransformer, functional_band
from dml_pilot.paper_baselines.fierce import (
    dynamics_loss, episode_failure_loss, paired_risk_loss, refinement_reward,
)


class ForesightComponentsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(801)
        cls.model = CausalFailureTransformer(activation="relu").eval()

    def test_stated_head_dimensions(self):
        model = self.model
        self.assertEqual((model.projection.in_features, model.projection.out_features), (1408, 256))
        self.assertEqual(len(model.layers), 2)
        for layer in model.layers:
            self.assertTrue(layer.norm_first)
            self.assertEqual(layer.self_attn.num_heads, 4)
            self.assertEqual(layer.linear1.out_features, 1024)
            self.assertEqual(layer.dropout.p, 0.1)
        self.assertEqual(model.readout.out_features, 1)

    def test_no_future_token_influence_and_zero_future_gradient(self):
        x = torch.randn(1, 5, 1408, requires_grad=True)
        before = self.model(x)
        changed = x.detach().clone()
        changed[:, 3:] = torch.randn_like(changed[:, 3:]) * 100
        after = self.model(changed)
        torch.testing.assert_close(before[:, :3], after[:, :3], atol=0, rtol=0)
        grad, = torch.autograd.grad(before[0, 2], x)
        self.assertEqual(torch.count_nonzero(grad[:, 3:]).item(), 0)
        self.assertGreater(torch.count_nonzero(grad[:, :3]).item(), 0)

    def test_prefix_matches_full_sequence_and_padding_is_inert(self):
        x = torch.randn(2, 5, 1408)
        short = self.model(x[:1, :3])
        valid = torch.tensor([[True, True, True, False, False], [True] * 5])
        x[0, 3:] = float("nan")
        padded = self.model(x, valid)
        torch.testing.assert_close(short[0], padded[0, :3], atol=1e-6, rtol=1e-6)
        self.assertTrue(torch.isfinite(padded).all())
        self.assertEqual(torch.count_nonzero(padded[0, 3:]).item(), 0)
        with self.assertRaises(ValueError):
            self.model(x, torch.tensor([[True, False, True, False, False], [True] * 5]))

    def test_candidate_scoring_is_order_independent_and_matches_individual_calls(self):
        history = torch.randn(3, 1408)
        candidates = torch.randn(4, 1408)
        expected = torch.stack([self.model(torch.cat([history, c[None]])[None])[0, -1].sigmoid()
                                for c in candidates])
        actual = self.model.candidate_scores(history, candidates)
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)
        order = torch.tensor([3, 0, 2, 1])
        reordered = self.model.candidate_scores(history, candidates[order])
        torch.testing.assert_close(reordered, actual[order], atol=1e-6, rtol=1e-6)

    def test_dropout_training_cannot_silently_choose_candidates(self):
        self.model.train()
        try:
            with self.assertRaises(ValueError):
                self.model.candidate_scores(torch.zeros(0, 1408), torch.zeros(3, 1408))
        finally:
            self.model.eval()

    def test_band_equations_and_unresolved_zero_scale(self):
        scores = [[0.1, 0.1], [0.3, 0.5], [0.5, 0.9]]
        band = functional_band(scores, [0.2, 0.4], alpha=1/3, quantile_method="higher")
        np.testing.assert_allclose(band["mean"], [0.3, 0.5])
        np.testing.assert_allclose(band["nonconformity"], [-1, 0, 1], atol=1e-15)
        np.testing.assert_allclose(band["threshold"], [0.5, 0.9])
        with self.assertRaises(ValueError):
            functional_band(scores, [0, 1], alpha=0.1, quantile_method="higher")


class FierceEquationsTest(unittest.TestCase):
    def test_failure_loss_equal_episode_weight_and_label_direction(self):
        logits = torch.tensor([[0., float('nan'), float('nan')],
                               [math.log(3)] * 3], requires_grad=True)
        valid = torch.tensor([[True, False, False], [True, True, True]])
        loss = episode_failure_loss(logits, torch.tensor([0., 1.]), valid)
        self.assertAlmostEqual(loss.item(), (math.log(2) + math.log(4)) / 2, places=6)
        loss.backward()
        self.assertLess(logits.grad[0, 0].item(), 0)  # failure: push risk up
        self.assertGreater(logits.grad[1, 0].item(), 0)  # success: push risk down
        self.assertEqual(logits.grad[0, 1].item(), 0)

    def test_unknown_outcome_is_masked_not_imputed(self):
        logits = torch.tensor([[0.], [float('nan')]], requires_grad=True)
        loss = episode_failure_loss(logits, torch.tensor([1., float('nan')]),
                                    torch.tensor([[True], [False]]))
        self.assertAlmostEqual(loss.item(), math.log(2), places=6)
        loss.backward()
        self.assertEqual(logits.grad[1, 0].item(), 0)
        with self.assertRaises(ValueError):
            episode_failure_loss(torch.zeros(1, 1), torch.tensor([float('nan')]),
                                 torch.ones(1, 1, dtype=torch.bool))

    def test_pairwise_risk_gradient_prefers_better_action(self):
        better = torch.tensor([0.], requires_grad=True)
        worse = torch.tensor([0.], requires_grad=True)
        loss = paired_risk_loss(better, worse, torch.tensor([True]))
        self.assertAlmostEqual(loss.item(), math.log(2), places=6)
        loss.backward()
        self.assertGreater(better.grad.item(), 0)
        self.assertLess(worse.grad.item(), 0)

    def test_dynamics_masks_partial_prefix_and_stops_target_gradient(self):
        prediction = torch.tensor([[2., 4.], [float('nan')] * 2], requires_grad=True)
        target = torch.tensor([[0., 0.], [float('nan')] * 2], requires_grad=True)
        loss = dynamics_loss(prediction, target, torch.tensor([True, False]), feature_reduction="mean")
        self.assertEqual(loss.item(), 3.)
        self.assertEqual(dynamics_loss(prediction, target, torch.tensor([True, False]),
                                       feature_reduction="sum").item(), 6.)
        loss.backward()
        self.assertIsNone(target.grad)
        self.assertEqual(torch.count_nonzero(prediction.grad[1]).item(), 0)

    def test_all_masked_losses_have_zero_finite_gradient(self):
        x = torch.full((2, 2), float('nan'), requires_grad=True)
        loss = (episode_failure_loss(x, torch.full((2,), float('nan')), torch.zeros_like(x, dtype=torch.bool))
                + dynamics_loss(x, x, torch.zeros(2, dtype=torch.bool), feature_reduction="mean")
                + paired_risk_loss(x, x, torch.zeros_like(x, dtype=torch.bool)))
        self.assertEqual(loss.item(), 0.)
        loss.backward()
        self.assertTrue(torch.equal(x.grad, torch.zeros_like(x)))

    def test_reward_matches_hand_calculation_and_discards_terminal_potential(self):
        reward = refinement_reward(
            torch.tensor([.2, .7]), torch.tensor([.7, float('nan')]),
            torch.tensor([.25, .1]), torch.tensor([float('nan'), 1.]),
            torch.tensor([False, True]), torch.tensor([2., 3.]),
            gamma=.9, dt=.1, outcome_weight=2., time_weight=.5,
            risk_weight=.4, progress_weight=1.5)
        expected = [-.5*2*.1-.4*.25+1.5*(.9**2*.7-.2),
                    2-.5*3*.1-.4*.1-1.5*.7]
        np.testing.assert_allclose(reward.numpy(), expected, atol=2e-7)

    def test_potential_shaping_telescopes_for_variable_chunk_lengths(self):
        reward = refinement_reward(
            torch.tensor([.2, .7]), torch.tensor([.7, 1.]), torch.zeros(2),
            torch.tensor([float('nan'), 1.]), torch.tensor([False, True]),
            torch.tensor([2., 3.]), gamma=.9, dt=.1, outcome_weight=0.,
            time_weight=0., risk_weight=0., progress_weight=1.)
        self.assertAlmostEqual((reward[0] + .9**2 * reward[1]).item(), -.2, places=6)

    def test_unknown_terminal_label_rejected(self):
        with self.assertRaises(ValueError):
            refinement_reward(torch.zeros(1), torch.zeros(1), torch.zeros(1),
                              torch.tensor([float('nan')]), torch.tensor([True]),
                              torch.ones(1), gamma=.99, dt=.05, outcome_weight=1.,
                              time_weight=0., risk_weight=1., progress_weight=1.)


if __name__ == '__main__':
    unittest.main()
