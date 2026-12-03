import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import fit_visual_local as fit


class CPUHeadTrainingTests(unittest.TestCase):
    def test_explicit_cpu_path_updates_identity_adapter_and_records_device(self):
        torch.set_num_threads(1)
        torch.manual_seed(31)
        data = {'predicted': torch.randn(2, 4, 1408), 'observed': torch.randn(2, 3, 1408),
                'remaining': torch.full((2, 4), .8), 'progress': torch.rand(2, 3),
                'success': torch.tensor([0., 1.]), 'valid': torch.ones(2, 4, dtype=torch.bool),
                'observed_valid': torch.ones(2, 3, dtype=torch.bool), 'sources': [1, 2]}
        with TemporaryDirectory() as temp:
            root = Path(temp)
            cfg = root/'config.json'
            cfg.write_text('{}')
            args = SimpleNamespace(output=root, config=cfg, device='cpu', fierce_training_device='cpu',
                                   protocol={'random_seeds': {'foresight': 5, 'fierce_inspired': 6},
                                             'head_training': {'epochs': 2, 'lr': 1e-4, 'weight_decay': .01}})
            with patch.object(fit, 'readout_data', return_value=data):
                fit.train_heads(args)
            receipt = json.loads((root/'heads/fierce_inspired-complete.json').read_text())
            self.assertEqual(receipt['explicit_training_device'], 'cpu')
            self.assertTrue(receipt['all_gradients_finite'])
            state = torch.load(root/'heads/fierce_inspired.pt', map_location='cpu', weights_only=True)['model']
            self.assertTrue(all(torch.isfinite(value).all() for value in state.values()))
            self.assertGreater(float(state['shared_adapter.3.weight'].abs().sum()), 0)
            self.assertEqual(len((root/'heads/fierce_inspired-training.jsonl').read_text().splitlines()), 2)


if __name__ == '__main__':
    unittest.main()
