import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / 'scripts'))
from run_constructive_overnight import freeze_method, sha, shard_configs


class ConstructiveWorkflowContracts(unittest.TestCase):
    def test_test_collection_requires_gate_and_keeps_complete_seed_range(self):
        protocol = {'execution': {'shards': 16}, 'collection': {'candidate_bank': 'policy_only_v1'}}
        with self.assertRaises(ValueError):
            shard_configs(protocol, 'fresh_test', [9000, 9127])
        configs = shard_configs(protocol, 'fresh_test', [9000, 9127], 'locked-hash')
        seeds = [s for c in configs for s in range(c['seed'], c['seed'] + c['max_episodes'])]
        self.assertEqual(seeds, list(range(9000, 9128)))
        self.assertTrue(all(c['selection_receipt_sha256'] == 'locked-hash' for c in configs))
        with self.assertRaises(ValueError):
            shard_configs(protocol, 'train', [10000, 10095], 'invalid-gate')

    def fixture(self, root):
        protocol = {'data': {'train_ranges': [[1, 2]], 'validation_ranges': [[3, 3]]}}
        pp = root / 'protocol.json'; pp.write_text(json.dumps(protocol))
        data = root / 'data.npz'
        np.savez(data, train_seeds=[1, 2], validation_seeds=[3])
        models = root / 'models'; models.mkdir()
        identity = {'data_npz': sha(data), 'protocol': sha(pp)}
        (models / 'selection.json').write_text(json.dumps({'status': 'locked', 'input_hashes': identity}))
        (models / 'run_identity.json').write_text('{}')
        (models / 'weight.pt').write_bytes(b'fixed-checkpoint')
        summary = {'status': 'complete', 'input_hashes': identity,
                   'selection_sha256': sha(models / 'selection.json'), 'train_seeds': [1, 2],
                   'validation_seeds': [3], 'methods': {'bce': {'checkpoints': [
                       {'path': 'weight.pt', 'sha256': sha(models / 'weight.pt')}]}}}
        (models / 'fit_summary.json').write_text(json.dumps(summary))
        return models, data, pp, protocol

    def test_changed_gate_and_weight_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = self.fixture(Path(tmp))
            first = freeze_method(*args)
            self.assertEqual(first, freeze_method(*args))
            path = args[0] / 'selection.json'; original = path.read_text()
            path.write_text(original + ' ')
            with self.assertRaises(ValueError): freeze_method(*args)
            path.write_text(original)
            (args[0] / 'weight.pt').write_bytes(b'changed')
            with self.assertRaises(ValueError): freeze_method(*args)

    def test_protocol_membership_checked_beyond_split_disjointness(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = self.fixture(Path(tmp))
            summary_path = args[0] / 'fit_summary.json'
            summary = json.loads(summary_path.read_text()); summary['train_seeds'] = [1, 4]
            summary_path.write_text(json.dumps(summary))
            with self.assertRaises(ValueError): freeze_method(*args)


if __name__ == '__main__': unittest.main()
