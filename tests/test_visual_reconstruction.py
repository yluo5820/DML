import unittest
import numpy as np
import torch
from torch import nn

from dml_pilot.paper_baselines.visual_data import AlignedTrajectory, assert_disjoint_sources
from dml_pilot.paper_baselines.visual_world_model import ActionLatentPredictor, FrozenFrameEncoder
from dml_pilot.paper_baselines.fierce_adaptation import ProgressRiskEvaluator, masked_progress_loss, preference_loss


class SpyPredictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(.2))
        self.calls = []

    def forward(self, z, actions, states):
        self.calls.append((z.detach().clone(), actions.detach().clone(), states.detach().clone()))
        # Independent features ensure layer normalization cannot erase all gradients.
        return z + self.weight * actions[..., :1] * torch.arange(z.shape[-1], device=z.device)


class PixelEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = nn.Parameter(torch.tensor(1.))

    def forward(self, x):
        assert torch.equal(x[:, :, 0], x[:, :, 1])
        feature = torch.arange(1408, device=x.device).float()[None, None]
        return (x.mean((1, 2, 3, 4))[:, None, None] + feature).expand(-1, 256, -1) * self.anchor


class VisualReconstructionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(381)
        torch.set_num_threads(1)

    def test_causal_data_query_excludes_future_and_outcome(self):
        rgb = np.arange(5 * 2 * 2 * 3, dtype=np.uint8).reshape(5, 2, 2, 3)
        actions = np.arange(28, dtype=np.float32).reshape(4, 7)
        a = AlignedTrajectory(1, rgb, actions, np.arange(5), False, 'test', 'a' * 64)
        q = a.causal_query(2, np.zeros(7), context=2)
        changed_rgb = rgb.copy(); changed_rgb[3:] = 255
        changed_actions = actions.copy(); changed_actions[2:] = 999
        b = AlignedTrajectory(1, changed_rgb, changed_actions, np.arange(5), True, 'test', 'a' * 64)
        other = b.causal_query(2, np.zeros(7), context=2)
        self.assertEqual(set(q), {'rgb', 'commands', 'steps'})
        for key in q: np.testing.assert_array_equal(q[key], other[key])
        np.testing.assert_array_equal(q['commands'][-1], np.zeros(7))

    def test_alignment_and_source_leakage_rejected(self):
        with self.assertRaises(ValueError): assert_disjoint_sources(train=[1, 2], test=[2, 3])
        with self.assertRaises(ValueError): assert_disjoint_sources(train=[1, 1])
        a = AlignedTrajectory(1, np.zeros((4, 2, 2, 3), np.uint8), np.zeros((3, 7)), np.array([0, 1, 3, 4]), False, 'test', 'a' * 64)
        with self.assertRaises(ValueError): a.validate()

    def test_encoder_stays_frozen_and_frame_local(self):
        raw = PixelEncoder()
        model = FrozenFrameEncoder(raw).train()
        rgb = torch.randint(0, 255, (1, 2, 8, 8, 3), dtype=torch.uint8)
        a = model(rgb); rgb[:, 1] = 0; b = model(rgb)
        torch.testing.assert_close(a[:, 0], b[:, 0], atol=0, rtol=0)
        self.assertFalse(raw.training)
        self.assertFalse(a.requires_grad)
        self.assertFalse(raw.anchor.requires_grad)

    def test_ar_does_not_read_real_next_frame_as_context(self):
        spy = SpyPredictor()
        model = ActionLatentPredictor(spy, action_dim=7)
        frames = torch.randn(1, 4, 1, 12, requires_grad=True)
        actions = torch.randn(1, 3, 7)
        loss, _ = model.teacher_and_autoregressive_loss(frames, actions)
        self.assertEqual(len(spy.calls), 2)
        ar_input = spy.calls[1][0]
        self.assertFalse(torch.equal(ar_input[:, 1], frames.detach()[:, 1, 0]))
        torch.testing.assert_close(ar_input[:, 0], frames.detach()[:, 0, 0])
        for _, _, state in spy.calls: self.assertEqual(state.count_nonzero(), 0)
        loss.backward()
        self.assertIsNone(frames.grad)
        self.assertGreater(abs(spy.weight.grad.item()), 0)

    def test_progress_independent_of_candidate_and_future(self):
        model = ProgressRiskEvaluator().eval()
        observed = torch.randn(1, 4, 1408)
        predicted = torch.randn_like(observed)
        budget = torch.tensor([[1., .9, .8, .7]])
        valid = torch.ones((1, 4), dtype=torch.bool)
        a = model(observed, predicted, budget, valid)
        b = model(observed, predicted * 5, budget, valid)
        torch.testing.assert_close(a['progress_logits'], b['progress_logits'], atol=0, rtol=0)
        observed[:, 2:] = 999; predicted[:, 2:] = -999; budget[:, 2:] = 0
        c = model(observed, predicted, budget, valid)
        for key in a: torch.testing.assert_close(a[key][:, :2], c[key][:, :2], atol=1e-6, rtol=1e-6)

    def test_chunk_branching_uses_later_commands_without_cross_branch_history(self):
        model = ActionLatentPredictor(SpyPredictor(), action_dim=7, context_frames=3).eval()
        observed = torch.randn(2, 1, 12)
        past = torch.randn(1, 7)
        candidates = torch.randn(3, 6, 7)
        a = model.candidate_prefixes(observed, past, candidates)
        reverse = model.candidate_prefixes(observed, past, candidates.flip(0)).flip(0)
        torch.testing.assert_close(a, reverse, atol=0, rtol=0)
        for j in range(3):
            single = model.candidate_prefixes(observed, past, candidates[j:j+1])
            torch.testing.assert_close(a[j:j+1], single, atol=0, rtol=0)
        candidates[0, -1, 0] += 10
        b = model.candidate_prefixes(observed, past, candidates)
        torch.testing.assert_close(a[:, :-1], b[:, :-1], atol=0, rtol=0)
        torch.testing.assert_close(a[1:], b[1:], atol=0, rtol=0)
        self.assertFalse(torch.equal(a[0, -1], b[0, -1]))

    def test_progress_labels_mask_and_gradient_direction(self):
        x = torch.tensor([[0., float('nan')]], requires_grad=True)
        target = torch.tensor([[1., float('nan')]])
        loss = masked_progress_loss(x, target, torch.tensor([[True, False]]))
        loss.backward()
        self.assertLess(x.grad[0, 0], 0)
        self.assertEqual(x.grad[0, 1], 0)
        preferred = torch.tensor([0.], requires_grad=True)
        other = torch.tensor([0.], requires_grad=True)
        preference_loss(preferred, other, torch.tensor([True])).backward()
        self.assertLess(preferred.grad.item(), 0); self.assertGreater(other.grad.item(), 0)


if __name__ == '__main__': unittest.main()
