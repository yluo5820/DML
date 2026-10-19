import tempfile
from pathlib import Path
import unittest

import numpy as np
import torch

from dml_pilot.training import train_fit, configure_device


class TrainingTests(unittest.TestCase):
    def setUp(self):
        configure_device('cpu')
        self.data = (torch.arange(24).float().reshape(6,4)/24, torch.zeros(6,1),
                     [np.arange(3), np.arange(3,6)], torch.ones(3,4)/3, torch.zeros(3,1))

    @staticmethod
    def factory(method):
        return torch.nn.Sequential(torch.nn.Linear(4,8), torch.nn.Dropout(.2), torch.nn.Linear(8,4))

    @staticmethod
    def objective(model, method, x, a, generator):
        noise = torch.randn(x.shape, generator=generator, device=x.device)
        return (model(x)-noise).square().mean()

    def run_fit(self, path, **kwargs):
        return train_fit(self.factory, self.objective, 'logpZO', 11, self.data, path,
                         kwargs.pop('identity', 'test-data-code'), steps=8, budgets=[4,8],
                         batch_size=2, validation_every=2, checkpoint_every=3, **kwargs)

    def assert_tree_equal(self, a, b):
        if torch.is_tensor(a):
            self.assertTrue(torch.equal(a,b))
        elif isinstance(a, np.ndarray):
            np.testing.assert_array_equal(a,b)
        elif isinstance(a, dict):
            self.assertEqual(set(a),set(b))
            for key in a:
                self.assert_tree_equal(a[key], b[key])
        elif isinstance(a, (tuple,list)):
            self.assertEqual(len(a),len(b))
            for x,y in zip(a,b):
                self.assert_tree_equal(x,y)
        else:
            self.assertEqual(a,b)

    def test_resume_matches_uninterrupted_with_optimizer_dropout_and_noise(self):
        with tempfile.TemporaryDirectory() as root:
            full, resumed = Path(root)/'full', Path(root)/'resumed'
            self.run_fit(full)
            calls = []
            first = self.run_fit(resumed, should_stop=lambda: calls.append(1) or len(calls)==4)
            self.assertFalse(first['complete'])
            self.assertEqual(first['step'], 3)
            self.assertTrue(self.run_fit(resumed, resume=True)['complete'])
            a = torch.load(full/'resume.pt', weights_only=False)
            b = torch.load(resumed/'resume.pt', weights_only=False)
            for key in ['model','best_model','optimizer','rng','trace','best_step','loss_sum','loss_count']:
                self.assert_tree_equal(a[key],b[key])
            for budget in [4,8]:
                self.assert_tree_equal(torch.load(full/f'budget-{budget}.pt', weights_only=False),
                                       torch.load(resumed/f'budget-{budget}.pt', weights_only=False))

    def test_refuses_changed_identity_and_implicit_overwrite(self):
        with tempfile.TemporaryDirectory() as path:
            self.run_fit(path, should_stop=lambda: True)
            with self.assertRaisesRegex(ValueError, 'requires --resume'):
                self.run_fit(path)
            with self.assertRaisesRegex(ValueError, 'Cannot resume'):
                self.run_fit(path, resume=True, identity='changed')

    def test_completed_resume_keeps_budget_weights(self):
        with tempfile.TemporaryDirectory() as path:
            result = self.run_fit(path)
            second = self.run_fit(path, resume=True)
            self.assertEqual(result['budget_results'],second['budget_results'])
            self.assertEqual(second['step'],8)

    def test_compact_completion_skips_training_and_checks_exports(self):
        with tempfile.TemporaryDirectory() as path:
            self.run_fit(path, compact_completed=True)
            state = torch.load(Path(path)/'resume.pt', weights_only=False)
            self.assertTrue(state['completed'])
            self.assertNotIn('optimizer', state)
            self.assertNotIn('best_model', state)
            self.assertTrue(self.run_fit(path, resume=True)['complete'])
            (Path(path)/'budget-4.pt').write_bytes(b'corrupted')
            with self.assertRaisesRegex(ValueError, 'Budget checkpoint changed'):
                self.run_fit(path, resume=True)


if __name__ == '__main__':
    unittest.main()
