import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from run_intervention_timing import (
    ENGINEERING, EXTENSION_SOURCES, REPLICATION_SOURCES, SOURCES, candidate_slots, resume_progress,
    selector_values, summarize,
)
from preflight_mulligan import rollout
from mulligan_runtime import seed_for


class TimingTests(unittest.TestCase):
    def test_replication_cohort_is_disjoint(self):
        self.assertEqual(len(set(REPLICATION_SOURCES)), 48)
        self.assertFalse(set(REPLICATION_SOURCES) & set(SOURCES + ENGINEERING))

    def test_extension_brings_total_to_128_disjoint_episodes(self):
        combined = SOURCES + REPLICATION_SOURCES + EXTENSION_SOURCES
        self.assertEqual(len(combined), 128)
        self.assertEqual(len(set(combined)), 128)
        self.assertFalse(set(combined) & set(ENGINEERING))

    def test_resume_checks_protocol_and_saved_pair_count(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            protocol = {'sources': EXTENSION_SOURCES}
            (root / 'protocol.json').write_text(json.dumps(protocol))
            self.assertEqual(resume_progress(root, protocol, 56), 0)
            (root / 'progress.json').write_text(json.dumps({'verified_sources': 12, 'total': 56}))
            self.assertEqual(resume_progress(root, protocol, 56), 12)
            with self.assertRaises(ValueError):
                resume_progress(root, {'sources': SOURCES}, 56)
            (root / 'results.json').write_text('{}')
            with self.assertRaises(ValueError):
                resume_progress(root, protocol, 56)

    def test_native_slot_is_unique_and_first(self):
        slots = candidate_slots(11, 70200)
        self.assertEqual(slots[0], 11)
        self.assertEqual(len(set(slots)), 16)
        np.testing.assert_array_equal(slots, candidate_slots(11, 70200))

    def test_selection_uses_other_futures_and_retains_early_success(self):
        outcomes = np.zeros((2, 2, 16, 8), dtype=bool)
        outcomes[0, 0, 1, :4] = True
        outcomes[0, 0, 2, 4:] = True
        outcomes[1] = True
        values = selector_values(outcomes)
        self.assertEqual(values['split_half'][0, 0], 0)
        self.assertEqual(values['uniform'][0, 0], 1/16)
        self.assertEqual(values['split_half'][1, 0], 1)
        self.assertEqual(summarize(outcomes)['primary_earlier_minus_later_lift'], 0)
        outcomes[0, 0, 1] = True
        self.assertEqual(summarize(outcomes)['primary_earlier_minus_later_lift'], .5)

    def test_rollout_starts_at_snapshot_and_aligns_future_seed(self):
        class Farm:
            pipes = [0]
            lengths = []
            step = 36

            def call(self, name, args):
                if name == 'restore':
                    return [0]
                commands, _ = args[0]
                self.lengths.append(len(commands))
                self.step += len(commands)
                return [{'obs': 0, 'trace': [], 'integration': [], 'success': False, 'step': self.step}]

        class Policy:
            seen = []

            def bank(self, observations, seeds):
                self.seen.extend(seeds)
                return {'commands': np.zeros((1, 1, 6, 7)), 'choices': [0]}

        farm, policy = Farm(), Policy()
        rollout(policy, farm, {'source': 9, 'env': {'timestep': 36}}, np.zeros((6, 7)),
                [200], 50, absolute_seeds=True)
        self.assertEqual(farm.lengths, [6, 6, 2])
        self.assertEqual(policy.seen, [seed_for('continuation', 9, 200, c) for c in (7, 8)])


if __name__ == '__main__':
    unittest.main()
