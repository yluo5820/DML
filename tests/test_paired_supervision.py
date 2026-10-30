import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import paired_supervision as learning
import run_paired_supervision as runner
import report_paired_supervision as reporting
from presentation_detector import Detector


class PairedSupervisionTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.config = json.loads(Path('configs/paired_supervision_2026-10-29.json').read_text())

    def test_soft_target_bce_equals_all_binary_repeats(self):
        torch.manual_seed(4)
        logits = torch.randn(3, 5, requires_grad=True)
        y = torch.randint(0, 2, (3, 5, 8)).float()
        _, bce, _ = learning.objective(logits, y, 'B')
        reference = torch.nn.functional.binary_cross_entropy_with_logits(logits[:, :, None].expand_as(y), y)
        torch.testing.assert_close(bce, reference)

    def test_difference_gradient_rewards_better_action(self):
        logits = torch.zeros(1, 5, requires_grad=True)
        y = torch.zeros(1, 5, 8); y[:, 1] = 1
        _, _, difference = learning.objective(logits, y, 'P')
        difference.backward()
        self.assertLess(float(logits.grad[0, 1]), 0)
        self.assertGreater(float(logits.grad[0, 0]), 0)

    def test_nominal_arm_has_no_alternative_training_gradient(self):
        logits = torch.zeros(2, 5, requires_grad=True)
        y = torch.zeros(2, 5, 8); y[:, 1:] = 1
        loss, _, _ = learning.objective(logits, y, 'N'); loss.backward()
        self.assertTrue(torch.equal(logits.grad[:, 1:], torch.zeros(2, 4)))

    def test_repeats_do_not_change_source_weight(self):
        logits = torch.arange(10).reshape(2, 5).float() / 10
        y = torch.randint(0, 2, (2, 5, 4)).float()
        a = learning.objective(logits, y, 'P')[0]
        b = learning.objective(logits, y.repeat(1, 1, 2), 'P')[0]
        torch.testing.assert_close(a, b)
        separate = torch.stack([learning.objective(logits[i:i+1], y[i:i+1], 'P')[0] for i in range(2)]).mean()
        torch.testing.assert_close(a, separate)

    def test_ties_contribute_difference_loss(self):
        logits = torch.tensor([[0., 1., 1., 1., 1.]])
        y = torch.zeros(1, 5, 8)
        _, _, loss = learning.objective(logits, y, 'P')
        self.assertGreater(float(loss), 0)

    def test_causal_features_only_current_candidate_changes(self):
        features = np.arange(6*127).reshape(6, 127).astype(np.float32)
        predictions = np.arange(5*10*10).reshape(5, 10, 10).astype(np.float32)
        x = learning.bank_features(features, predictions)
        np.testing.assert_array_equal(x[:, :-1], np.repeat(features[None, :-1], 5, 0))
        np.testing.assert_array_equal(x[:, -1, :46], np.repeat(features[None, -1, :46], 5, 0))
        np.testing.assert_array_equal(x[:, -1, 126], np.repeat(features[-1, 126], 5))
        np.testing.assert_array_equal(x[:, -1, 46:126], predictions[:, 1:9].reshape(5, 80))

    def test_invalid_overlapping_allocation_rejected(self):
        runner.validate(self.config)
        self.config['test_seeds'][0] = self.config['train_seeds'][0]
        with self.assertRaises(AssertionError): runner.validate(self.config)

    def test_epoch_zero_and_matched_schedule(self):
        config = copy.deepcopy(self.config); config['training'].update(maximum_epochs=3, patience=2, batch_sources=2)
        norm = [np.zeros(127, np.float32), np.ones(127, np.float32), np.ones(23, np.float32)]
        model = Detector('action_gru', 4, *norm)
        for parameter in model.parameters(): parameter.data.zero_()
        rng = np.random.default_rng(12)
        data = {'x': rng.normal(size=(4, 5, 6, 127)).astype(np.float32), 'y': np.zeros((4, 5, 8), np.float32)}
        with tempfile.TemporaryDirectory() as d:
            parent = Path(d) / 'parent.pt'
            torch.save({'method': 'action_gru', 'hidden': 4, 'norm': norm, 'state': model.state_dict()}, parent)
            records = []
            for arm in ('N', 'B', 'P'):
                selected, record = learning.fit(parent, arm, 11, data, data, config)
                self.assertEqual(record['best_epoch'], 0)
                self.assertEqual(record['completed_epoch'], 2)
                for key, tensor in selected.state_dict().items(): torch.testing.assert_close(tensor, model.state_dict()[key])
                records.append(record)
            self.assertEqual(records[0]['batch_order_sha256'], records[1]['batch_order_sha256'])
            self.assertEqual(records[1]['batch_order_sha256'], records[2]['batch_order_sha256'])

    def test_freeze_refuses_changed_choice_and_prior_execution(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'choices.json'
            first = runner.freeze(path, {'choice': 0})
            self.assertEqual(first, runner.freeze(path, {'choice': 0}))
            with self.assertRaises(AssertionError): runner.freeze(path, {'choice': 1})
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d); (folder / 'attempt-old.json').write_text('{}')
            with self.assertRaises(AssertionError): runner.freeze(folder / 'choices.json', {'choice': 0})

    def test_frozen_checkpoint_mutation_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d); path = folder / 'weights'; path.write_text('original')
            (folder / 'frozen_models.json').write_text(json.dumps({'test_seen': False, 'files': {str(path): runner.base.sha(path)}}))
            learning.verify_frozen(folder); path.write_text('changed')
            with self.assertRaises(AssertionError): learning.verify_frozen(folder)

    def test_full_training_receipts_and_test_gate(self):
        config = copy.deepcopy(self.config); config['training'].update(maximum_epochs=1, patience=1, batch_sources=2)
        norm = [np.zeros(127, np.float32), np.ones(127, np.float32), np.ones(23, np.float32)]
        torch.manual_seed(7); model = Detector('action_gru', 4, *norm)
        data = {'x': np.zeros((2, 5, 6, 127), np.float32), 'y': np.zeros((2, 5, 8), np.float32),
                'seeds': np.array([1, 2]), 'hashes': {}}
        validation = {**data, 'seeds': np.array([3, 4])}
        with tempfile.TemporaryDirectory() as d:
            run = Path(d); parent = run / 'parent.pt'
            torch.save({'method': 'action_gru', 'hidden': 4, 'norm': norm, 'state': model.state_dict()}, parent)
            config['score_models'] = [str(parent)] * 3
            (run / 'protocol.json').write_text(json.dumps(config))
            with patch.object(learning, 'dataset', side_effect=lambda _, role, cfg: data if role == 'train' else validation):
                learning.train_models(run, config)
            frozen = learning.verify_frozen(run)
            self.assertFalse(frozen['test_seen'])
            self.assertEqual(len(list((run / 'models').glob('*.pt'))), 9)
            selected = runner.base.read(run / 'selection.json')
            self.assertEqual(set(selected['paths']), {'F', 'N', 'B', 'P'})
            self.assertEqual(selected['constant_choice'], 0)
            before = runner.base.sha(run / 'frozen_models.json')
            (run / 'test').mkdir()
            learning.train_models(run, config)
            self.assertEqual(before, runner.base.sha(run / 'frozen_models.json'))

    def test_split_half_does_not_evaluate_on_selection_futures(self):
        y = np.zeros((1, 5, 8)); y[0, 1, :4] = 1; y[0, 2, 4:] = 1
        outcomes, a, b = reporting.crossfit_selector(y)
        self.assertEqual(int(a[0]), 1); self.assertEqual(int(b[0]), 2)
        self.assertEqual(float(outcomes.sum()), 0)
        self.assertEqual(float(y.max(1).sum()), 8)

    def test_paired_intervals_cluster_by_source(self):
        a = np.array([[1.]*8, [0.]*8]); b = 1-a
        draws = np.array([[0, 0], [1, 1], [0, 1]])
        result = reporting.paired(a, b, draws)
        self.assertEqual(result['difference'], 0)
        self.assertEqual(result['rescued_futures'], 8)
        self.assertEqual(result['lost_futures'], 8)
        self.assertGreater(result['interval_95'][1], .9)

    def test_compact_storage_preserves_observations_and_actions(self):
        result = {'success': True, 'observations': np.arange(12).reshape(3, 4),
                  'actions': np.arange(21).reshape(3, 7), 'trace': np.arange(60).reshape(3, 20)}
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            with runner.compact_trajectories(False): record = runner.base.save_run(folder, 'test', result, 100)
            with np.load(folder / 'test.npz') as arrays:
                np.testing.assert_array_equal(arrays['observations'], result['observations'])
                np.testing.assert_array_equal(arrays['actions'], result['actions'])
                self.assertNotIn('trace', arrays.files)
            self.assertEqual(record['simulator_trace_sha256'], hashlib.sha256(result['trace'].tobytes()).hexdigest())
            with runner.compact_trajectories(True): runner.base.save_run(folder, 'full', result, 100)
            with np.load(folder / 'full.npz') as arrays: np.testing.assert_array_equal(arrays['trace'], result['trace'])

    def test_concordance_reports_ties_and_denominators(self):
        result = reporting.concordance(np.zeros((2, 5)), np.array([[0, 0, 0, 0, 1], [0, 0, 0, 0, 0]]))
        self.assertEqual(result['mean'], .5); self.assertEqual(result['informative_sources'], 1)
        self.assertEqual(result['discordant_pairs'], 4)


if __name__ == '__main__': unittest.main()
