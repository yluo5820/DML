"""Small manual fixtures exercise normalization, causality and candidate isolation."""
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch
from torch import nn

from policy_refinement_scoring import (
    FrozenRefinementScorer, array_sha256, earliest_choices, score_encoded_bank,
    score_native_commands, score_visual_commands,
)
from dml_pilot.paper_baselines.visual_world_model import ActionLatentPredictor


class ManualNormalizer:
    def __init__(self):
        self.action_bias = torch.arange(7, dtype=torch.float32) / 20
        self.action_scale = torch.arange(1, 8, dtype=torch.float32) / 10
        self.calls = 0

    def normalize_action(self, actions):
        self.calls += 1
        return (actions - self.action_bias) / self.action_scale


class ManualCritics(nn.Module):
    def __init__(self, stateful=False):
        super().__init__()
        self.critics = nn.ModuleList([nn.Identity(), nn.Identity()])
        self.calls = []
        self.stateful = stateful

    def _build_flat_state(self, robot, world):
        return torch.cat((robot, world), dim=-1)

    def _expand_critic_state(self, state, n):
        assert n == 1
        return state

    def _stack_critic_outputs(self, members, state, actions):
        assert len(members) == 2 and actions.shape == (1, 42)
        self.calls.append((state.clone(), actions.clone()))
        total = actions.sum(1)
        result = torch.stack((state[:, 0] + total, state[:, 1] - 2 * total))
        return result + (len(self.calls) if self.stateful else 0)


class ManualPolicy:
    def __init__(self, stateful=False):
        self.device = "cpu"
        self.policy = ManualCritics(stateful).eval()
        self.norm = ManualNormalizer()

    def normalized_obs(self, obs):
        z = (torch.tensor(obs, dtype=torch.float32) - 2) / 4
        return {"observation.state": z[:, :9], "observation.environment_state": z[:, 9:]}

    def bank(self, *args, **kwargs):
        raise AssertionError("Scoring must not call the actor")


class ToyPredictor(nn.Module):
    context_frames = 8
    action_dim = 7
    candidate_prefixes = ActionLatentPredictor.candidate_prefixes

    def forward(self, z, commands):
        return z + commands.sum(-1)[..., None, None]


class ToyFailure(nn.Module):
    def __init__(self, stateful=False):
        super().__init__()
        self.calls = 0
        self.stateful = stateful

    def forward(self, features, valid):
        assert len(features) == 1 and bool(valid.all())
        self.calls += 1
        return features.mean(-1) + (self.calls if self.stateful else 0)


class ToyFierce(nn.Module):
    def predicted_risk(self, features, remaining, valid):
        assert len(features) == 1 and bool(valid.all())
        return features.mean(-1) - remaining


def fixture():
    commands = np.zeros((18, 6, 7), np.float32)
    commands[:, :, 3] = np.float32(-0.0)
    commands[2, :, 0] = .5
    observed = np.arange(21 * 2 * 3, dtype=np.float32).reshape(21, 2, 3) / 100
    executed = np.zeros((60, 7), np.float32)
    return commands, observed, executed


class RefinementScoringTests(unittest.TestCase):
    def test_native_members_use_original_state_and_action_normalization(self):
        bank, _, _ = fixture()
        policy = ManualPolicy()
        observation = np.arange(23, dtype=np.float32)
        result = score_native_commands(policy, observation, bank)
        # Explicit hand fixture: state0=-.5, state1=-.25; each member has a known action sum.
        actions = (bank.astype(np.float64) - np.arange(7) / 20) / (np.arange(1, 8) / 10)
        totals = actions.sum(axis=(1, 2))
        expected = np.stack((-.5 + totals, -.25 - 2 * totals), axis=1)
        np.testing.assert_allclose(result['native_q_members'], expected, atol=1e-5, rtol=0)
        np.testing.assert_allclose(result['native_normalized_commands'], actions, atol=1e-6, rtol=0)
        np.testing.assert_array_equal(result['scores_native'], result['native_q_members'].min(1))
        self.assertEqual(policy.norm.calls, 36)
        self.assertEqual(len(policy.policy.calls), 36)
        self.assertTrue(result['native_reverse_order_exact'])

    def test_normalized_actions_are_not_silently_clipped(self):
        bank, _, _ = fixture()
        bank[0] = 1
        result = score_native_commands(ManualPolicy(), np.zeros(23), bank)
        self.assertGreater(result['native_normalized_commands'][0].max(), 1)

    def test_command_dtype_signed_zeros_and_protected_bytes_survive_scoring(self):
        bank, z, executed = fixture()
        before = bank.tobytes()
        result = score_encoded_bank(ManualPolicy(), ToyPredictor().eval(), ToyFailure().eval(),
                                    ToyFierce().eval(), np.zeros(23), z, np.arange(40, 61), executed, bank)
        self.assertEqual(bank.tobytes(), before)
        self.assertTrue(result['receipt']['executable_command_bytes_preserved'])
        self.assertEqual(len(result['receipt']['command_sha256']), 18)
        positive_zero = bank[0].copy(); positive_zero[:, 3] = 0.
        self.assertNotEqual(array_sha256(positive_zero), array_sha256(bank[0]))

    def test_future_poison_cannot_reach_any_scorer(self):
        bank, z, executed = fixture()
        def score(encoded, steps, actions):
            return score_encoded_bank(ManualPolicy(), ToyPredictor().eval(), ToyFailure().eval(),
                                      ToyFierce().eval(), np.zeros(23), encoded, steps, actions, bank)
        original = score(z, np.arange(40, 61), executed)
        poisoned = score(np.concatenate((z, np.full((5, 2, 3), np.nan, np.float32))),
                         np.arange(40, 66), np.concatenate((executed, np.full((5, 7), np.nan, np.float32))))
        for key in ['scores_native', 'scores_foresight', 'scores_fierce', 'predicted_features']:
            np.testing.assert_array_equal(original[key], poisoned[key])
        self.assertEqual(original['receipt']['observed_context_sha256'], poisoned['receipt']['observed_context_sha256'])

    def test_all_logical_slots_receive_identical_past_and_six_imagined_commands(self):
        bank, z, executed = fixture()
        head = ToyFailure().eval()
        result = score_visual_commands(ToyPredictor().eval(), head, ToyFierce().eval(), z, executed[40:60], bank)
        self.assertEqual(result['predicted_features'].shape, (18, 26, 3))
        self.assertEqual(head.calls, 36)
        np.testing.assert_array_equal(result['predicted_steps'], np.arange(41, 67))
        for slot in range(18):
            np.testing.assert_array_equal(result['predicted_features'][slot, :20], result['predicted_features'][0, :20])
        # Six .5 changes sum to exactly3 at the final imagined token.
        np.testing.assert_allclose(result['predicted_features'][2, -1] - result['predicted_features'][0, -1], 3., atol=5e-7)
        np.testing.assert_array_equal(result['predicted_features'][1], result['predicted_features'][0])

    def test_earliest_ties_use_full_logical_slot_indices(self):
        native = np.zeros(18); native[[3, 4]] = 2
        foresight = np.ones(18); foresight[[6, 9]] = 0
        fierce = np.ones(18); fierce[[12, 16]] = 0
        self.assertEqual(earliest_choices(native, foresight, fierce),
                         {'nominal': 0, 'neutral_replan': 1, 'native': 3, 'foresight': 6, 'fierce': 12})
        native[0] = np.nan
        with self.assertRaises(ValueError): earliest_choices(native, foresight, fierce)

    def test_reverse_checks_reject_stateful_native_and_visual_models(self):
        bank, z, executed = fixture()
        with self.assertRaisesRegex(ValueError, 'candidate order'):
            score_native_commands(ManualPolicy(stateful=True), np.zeros(23), bank)
        with self.assertRaisesRegex(ValueError, 'candidate order'):
            score_visual_commands(ToyPredictor().eval(), ToyFailure(stateful=True).eval(), ToyFierce().eval(), z, executed[40:60], bank)

    def test_nonfrozen_submember_or_predictor_rejected(self):
        bank, z, executed = fixture()
        policy = ManualPolicy(); policy.policy.critics[0].train()
        with self.assertRaisesRegex(ValueError, 'eval'):
            score_native_commands(policy, np.zeros(23), bank)
        with self.assertRaisesRegex(ValueError, 'eval'):
            score_visual_commands(ToyPredictor(), ToyFailure().eval(), ToyFierce().eval(), z, executed[40:60], bank)

    def test_invalid_commands_and_history_are_rejected(self):
        bank, z, executed = fixture()
        for bad in [bank.astype(np.float64), bank[:17], np.full_like(bank, 1.001), np.full_like(bank, np.nan)]:
            with self.assertRaises(ValueError): score_native_commands(ManualPolicy(), np.zeros(23), bad)
        with self.assertRaisesRegex(ValueError, 'ordered'):
            score_encoded_bank(ManualPolicy(), ToyPredictor().eval(), ToyFailure().eval(), ToyFierce().eval(),
                               np.zeros(23), z, np.arange(40, 61)[::-1], executed, bank)

    def test_changed_bundle_and_unbound_cache_fail_before_model_loading(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); (root/'encoded').mkdir()
            em = root/'encoded/manifest.json'; em.write_text(json.dumps({'backbone_sha256': 'f'*64}))
            manifest = root/'manifest.json'; manifest.write_text(json.dumps({'files': {'encoded/manifest.json': hashlib.sha256(em.read_bytes()).hexdigest()}}))
            expected = hashlib.sha256(manifest.read_bytes()).hexdigest()
            scorer = FrozenRefinementScorer(root, root/'absent.pt', root, expected_manifest_sha256=expected)
            bank, z, executed = fixture()
            prefix = root/'prefix.npz'; np.savez(prefix, commands=executed, policy_inputs=np.zeros((61,23), dtype=np.float32))
            cache = root/'cache.npz'; np.savez(cache, encoded=z, steps=np.arange(40, 61))
            with self.assertRaisesRegex(ValueError, 'differs from the locked'):
                scorer.score(prefix, np.ones(23), bank, encoded_path=cache)
            with self.assertRaisesRegex(ValueError, 'not bound'):
                scorer.score(prefix, np.zeros(23), bank, encoded_path=cache)
            self.assertIsNone(scorer.predictor)
            self.assertIsNone(scorer._native_policy)
            manifest.write_text('{}')
            with self.assertRaisesRegex(ValueError, 'manifest changed'):
                FrozenRefinementScorer(root, root/'absent.pt', root, expected_manifest_sha256=expected)


if __name__ == '__main__':
    unittest.main()
