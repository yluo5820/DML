import sys
import tempfile
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from action_fixed_budget import fixed_fit
from action_representation_study import matched_heads, fit, digest_state


class FixedBudgetTest(unittest.TestCase):
    def test_matches_prior_full_batch_trainer_and_archives_fixed_endpoint(self):
        torch.set_num_threads(1)
        initial = matched_heads(11, 64, 50000)['relative']
        initial_digest = digest_state(initial.state_dict())
        torch.manual_seed(29)
        x = torch.randn(8, 5, 112)
        y = torch.randint(0, 2, (8, 5, 8)).float()
        cfg = dict(lr=.001, weight_decay=0., updates=3, record_updates=[0, 1, 3],
                   gradient_clip=5., difference_weight=1.)
        reference, _ = fit(initial, x, y, {'fit16': cfg, 'gradient_clip': 5.}, 'fit16', 11)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'fit'
            actual, receipt = fixed_fit(initial, x, y, cfg, path)
            self.assertEqual(receipt['updates'], 3)
            self.assertEqual(list(receipt['snapshots']), ['0', '1', '3'])
            self.assertTrue(all(set(row) == {'update', 'train'} for row in receipt['history']))
            self.assertEqual(digest_state(reference.state_dict()), digest_state(actual.state_dict()))
            self.assertEqual(initial_digest, digest_state(initial.state_dict()))
            self.assertEqual(initial_digest, digest_state(torch.load(path / 'update-0.pt', weights_only=False)))
            self.assertEqual(digest_state(actual.state_dict()), digest_state(torch.load(path / 'update-3.pt', weights_only=False)))


if __name__ == '__main__':
    unittest.main()
