from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
import random
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'src'))
spec = importlib.util.spec_from_file_location('run_score_selection_pilot', ROOT / 'scripts/run_score_selection_pilot.py')
pilot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pilot)


class ScoreSelectionRuntimeTest(unittest.TestCase):
    def setUp(self):
        self.config = json.loads((ROOT / 'configs/score_selection_pilot_2026-10-29.json').read_text())

    def choice(self, values=None):
        return pilot.make_choice(self.config, 27110, values or [0., 3., 2., 1., -1.], {'fixture': 'hash'})

    def test_score_selection_and_exact_tie_order(self):
        self.assertEqual(self.choice()['selected_id'], 'minus_full')
        self.assertEqual(self.choice([1.] * 5)['selected_id'], 'nominal')
        self.assertEqual(self.choice([0., 1., 1., 1., 1.])['selected_index'], 1)
        for values in ([0.] * 4, [0., 1., np.inf, 1., 0.], [0., 1., np.nan, 1., 0.]):
            with self.assertRaises(AssertionError):
                self.choice(values)

    def test_uniform_control_does_not_touch_global_randomness(self):
        before_python = random.getstate()
        before_numpy = np.random.get_state()
        rows = pilot.uniform_schedule(self.config, 27110)
        self.assertEqual(rows, pilot.uniform_schedule(self.config, 27110))
        self.assertEqual(before_python, random.getstate())
        after_numpy = np.random.get_state()
        self.assertEqual(before_numpy[0], after_numpy[0])
        np.testing.assert_array_equal(before_numpy[1], after_numpy[1])
        self.assertEqual(before_numpy[2:], after_numpy[2:])
        self.assertEqual([r['stream'] for r in rows], list(range(100, 108)))
        for row in rows:
            self.assertEqual(row['index'], random.Random(row['selector_seed']).randrange(5))
            for namespace in ['policy-torch', 'environment-python', 'environment-numpy']:
                self.assertNotEqual(row['selector_seed'], pilot.base.seed_for(self.config, namespace, 27110, row['stream'], 40))
        self.assertNotEqual(rows, pilot.uniform_schedule(self.config, 27111))

    def test_uniform_includes_nominal_and_all_candidates_by_definition(self):
        with patch.object(pilot.random, 'Random') as rng:
            rng.return_value.randrange.return_value = 0
            rows = pilot.uniform_schedule(self.config, 27110)
            self.assertTrue(all(r['candidate_id'] == 'nominal' for r in rows))
            self.assertTrue(all(c.args == (5,) for c in rng.return_value.randrange.call_args_list))

    def test_execution_dedup_preserves_all_three_arms(self):
        choice = self.choice()
        choice['uniform_schedule'] = [{'stream': 100, 'index': 0}, {'stream': 101, 'index': 1}, {'stream': 102, 'index': 4}]
        self.assertEqual(list(pilot.execution_plan(choice)), [(100, [0, 1]), (101, [0, 1]), (102, [0, 1, 4])])
        choice['selected_index'] = 0
        self.assertEqual(list(pilot.execution_plan(choice))[0], (100, [0]))

    def test_choice_lock_is_immutable_and_event_is_unique(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            choice = self.choice()
            digest = pilot.freeze_choice(folder, choice)
            self.assertEqual(digest, pilot.freeze_choice(folder, choice))
            events = pilot.read_events(folder)
            self.assertEqual(len(events), 1)
            self.assertEqual(events[0]['event'], 'selection_locked')
            changed = copy.deepcopy(choice)
            changed['selected_index'] = 2
            with self.assertRaisesRegex(AssertionError, 'choice changed'):
                pilot.freeze_choice(folder, changed)

    def test_rejects_execution_before_selection_and_missing_lock_event(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / 'attempt-example.json').write_text('{}')
            with self.assertRaisesRegex(AssertionError, 'predate choice'):
                pilot.freeze_choice(folder, self.choice())
            pilot.base.atomic_json(folder / 'choice.json', self.choice())
            with self.assertRaisesRegex(AssertionError, 'predate selection event'):
                pilot.freeze_choice(folder, self.choice())

    def test_resumed_completion_event_and_artifact_corruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            choice = self.choice()
            digest = pilot.freeze_choice(folder, choice)
            name = 'evaluation-100-nominal'
            (folder / (name + '.npz')).write_bytes(b'fixture trajectory')
            record = {'trace_sha256': pilot.base.sha(folder / (name + '.npz'))}
            pilot.base.atomic_json(folder / (name + '.json'), record)
            pilot.record_evaluation(folder, name, digest, record)
            pilot.record_evaluation(folder, name, digest, record)
            self.assertEqual(len(pilot.read_events(folder)), 2)
            self.assertEqual(digest, pilot.freeze_choice(folder, choice))
            (folder / (name + '.npz')).write_bytes(b'changed')
            with self.assertRaises(AssertionError):
                pilot.freeze_choice(folder, choice)

    def test_event_sequence_and_truncated_event_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            pilot.freeze_choice(folder, self.choice())
            path = folder / 'events.jsonl'
            original = path.read_text()
            path.write_text(original.rstrip())
            with self.assertRaisesRegex(AssertionError, 'Incomplete event'):
                pilot.read_events(folder)
            row = json.loads(original)
            row['sequence'] = 4
            path.write_text(json.dumps(row) + '\n')
            with self.assertRaisesRegex(AssertionError, 'sequence changed'):
                pilot.read_events(folder)

    def test_attempt_ceiling_rejects_extra_execution_and_restores_helper(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            original = pilot.base.execute_and_save
            (folder / 'attempt-one.json').write_text('{}')
            with pilot.bounded_executions(folder, 1):
                with self.assertRaisesRegex(AssertionError, 'ceiling reached'):
                    pilot.base.execute_and_save()
            self.assertIs(pilot.base.execute_and_save, original)

    def test_frozen_protocol_rejects_discovery_or_changed_allocation(self):
        pilot.validate_protocol(self.config)
        for key, value in [('discovery_streams', [0]), ('pilot_seeds', [27110]), ('probe_axis', 1)]:
            changed = copy.deepcopy(self.config)
            changed[key] = value
            with self.assertRaises(AssertionError):
                pilot.validate_protocol(changed)

    def test_workflow_freezes_path_protocol_before_starting_workers(self):
        protocol = ROOT / 'configs/score_selection_pilot_2026-10-29.json'
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)

            def child(folder, phase, seed):
                frozen = pilot.base.read(folder / 'inputs.json')
                self.assertIn(str(protocol.resolve()), frozen['files'])
                target = folder / phase / f'episode-{seed}'
                target.mkdir(parents=True, exist_ok=True)
                pilot.base.atomic_json(target / 'complete.json', {'eligible': phase == 'preflight', 'replay': {'passed': True}})

            with patch.object(pilot.base, 'sha', return_value='fixture-hash'), \
                 patch.object(pilot.base, 'verify_inputs'), \
                 patch.object(pilot, 'run_subprocess', side_effect=child), \
                 patch.object(pilot.subprocess, 'check_output', return_value='fixture-revision\n'):
                pilot.workflow(output, protocol, 2)
            self.assertEqual(pilot.base.read(output / 'workflow_status.json')['state'], 'complete')


if __name__ == '__main__':
    unittest.main()
