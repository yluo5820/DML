"""Focused adversarial tests for prospective evidence auditing; no simulations."""
import copy
import hashlib
import json
from pathlib import Path
import random
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from report_score_selection_pilot import (Auditor, AuditError, ORDER, independent_selection,
    validate_choice, expected_executions, summarize_comparison, aggregate_states, main)

CONFIG = {'rng_root': 2026102902, 'evaluation_streams': list(range(100, 108))}


def choice_fixture(scores=(0., 1., 2., 3., 4.)):
    index, schedule = independent_selection(CONFIG, 27110, scores)
    hashes = {'source.json': 'a' * 64, 'candidate_inputs.npz': 'b' * 64, 'candidate_manifest.json': 'c' * 64}
    return {'schema': 'dml-score-selection-choice-v1', 'seed': 27110, 'candidate_order': ORDER,
            'selected_index': index, 'selected_id': ORDER[index], 'negative_mean_failure_logit': list(scores),
            'uniform_schedule': schedule, 'nominal_first_ties': True, 'locked_before_evaluation': True,
            'input_sha256': hashes}, hashes


def outcome(stream, nominal, score, uniform):
    return {'stream': stream, **{method: {'candidate_id': cid, 'success': value} for method, cid, value in
            [('nominal', 'nominal', nominal), ('score', 'minus_full', score), ('uniform', 'plus_half', uniform)]}}


class SelectorAuditTests(unittest.TestCase):
    def test_nominal_first_ties_and_unbiased_schedule_golden(self):
        index, schedule = independent_selection(CONFIG, 27110, [1.] * 5)
        self.assertEqual(index, 0)
        self.assertEqual(schedule[0], {'stream': 100, 'selector_seed': 3037716248, 'index': 0, 'candidate_id': 'nominal'})
        self.assertEqual([r['index'] for r in schedule], [0, 3, 0, 2, 1, 0, 2, 3])
        before = random.getstate()
        independent_selection(CONFIG, 27110, [0., 1., 2., 3., 4.])
        self.assertEqual(random.getstate(), before)
        other = independent_selection(CONFIG, 27111, [0.] * 5)[1]
        self.assertNotEqual([r['selector_seed'] for r in schedule], [r['selector_seed'] for r in other])
        # Preserve a real near tie rather than rounding it into nominal-first equality.
        self.assertEqual(independent_selection(CONFIG, 27110, [1., 1. + 1e-10, 0., 0., 0.])[0], 1)

    def test_changed_selector_or_input_hash_rejected(self):
        original, hashes = choice_fixture()
        validate_choice(CONFIG, 27110, original['negative_mean_failure_logit'], original, hashes)
        for mutation in ('selected_index', 'uniform_seed', 'input_hash'):
            changed = copy.deepcopy(original)
            if mutation == 'selected_index': changed['selected_index'] = 0
            elif mutation == 'uniform_seed': changed['uniform_schedule'][0]['selector_seed'] += 1
            else: changed['input_sha256']['source.json'] = 'd' * 64
            with self.subTest(mutation=mutation), self.assertRaises(AuditError):
                validate_choice(CONFIG, 27110, original['negative_mean_failure_logit'], changed, hashes)

    def test_nonfinite_score_rejected(self):
        for value in [float('nan'), float('inf'), -float('inf')]:
            with self.subTest(value=value), self.assertRaises(AuditError):
                independent_selection(CONFIG, 27110, [0, 0, value, 0, 0])

    def test_dedup_only_within_stream(self):
        schedule = [{'stream': 100, 'index': 0}, {'stream': 101, 'index': 1}, {'stream': 102, 'index': 2}]
        expected = expected_executions(1, schedule)
        self.assertEqual(len(expected), 7)
        self.assertIn('evaluation-100-nominal', expected)
        self.assertIn('evaluation-101-nominal', expected)
        self.assertIn('evaluation-102-minus_half', expected)
        self.assertEqual(len(expected_executions(0, schedule)), 5)


class EvidenceAuditTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name).resolve()
        self.folder = self.root / 'pilot/episode-27110'
        self.folder.mkdir(parents=True)
        self.auditor = Auditor(self.root, self.root / 'launch.json', False)
        self.name = 'evaluation-100-nominal'
        (self.folder / f'{self.name}.json').write_text('{"success":true}\n')
        (self.folder / f'{self.name}.npz').write_bytes(b'test-trace-not-loaded-by-event-audit')
        self.digest = 'a' * 64
        self.events = [{'sequence': 0, 'event': 'selection_locked', 'created_unix': 100., 'choice_sha256': self.digest},
                       {'sequence': 1, 'event': 'evaluation_complete', 'created_unix': 101., 'choice_sha256': self.digest,
                        'name': self.name,
                        'metadata_sha256': hashlib.sha256((self.folder / f'{self.name}.json').read_bytes()).hexdigest(),
                        'trace_sha256': hashlib.sha256((self.folder / f'{self.name}.npz').read_bytes()).hexdigest()}]

    def tearDown(self):
        self.temp.cleanup()

    def write_events(self, events):
        (self.folder / 'events.jsonl').write_text(''.join(json.dumps(e) + '\n' for e in events))

    def test_event_order_hash_duplicate_and_missing_rejected(self):
        self.write_events(self.events)
        self.auditor.audit_events(self.folder, self.digest, {self.name: {}}, True)
        for mutation in ('order', 'choice_hash', 'trace_hash', 'duplicate', 'missing'):
            events = copy.deepcopy(self.events)
            if mutation == 'order': events.reverse()
            elif mutation == 'choice_hash': events[1]['choice_sha256'] = 'b' * 64
            elif mutation == 'trace_hash': events[1]['trace_sha256'] = 'b' * 64
            elif mutation == 'duplicate': events.append({**events[1], 'sequence': 2})
            else: events.pop()
            self.write_events(events)
            with self.subTest(mutation=mutation), self.assertRaises(AuditError):
                self.auditor.audit_events(self.folder, self.digest, {self.name: {}}, True)

    def test_truncated_event_refused(self):
        self.write_events(self.events)
        path = self.folder / 'events.jsonl'
        path.write_text(path.read_text().rstrip('\n'))
        with self.assertRaises(AuditError):
            self.auditor.audit_events(self.folder, self.digest, {self.name: {}}, True)

    def test_frozen_collector_locks_before_execution(self):
        self.auditor.source_root = ROOT
        self.auditor.audit_selection_control_flow()
        check = self.auditor.checks[-1]
        self.assertLess(check['selection_line'], check['lock_line'])
        self.assertLess(check['lock_line'], check['evaluation_loop_line'])

    def test_incomplete_default_refuses_results(self):
        def incomplete(instance):
            instance.missing.append('pilot/episode-27110/complete.json')
            return {'status': 'incomplete'}
        out = self.root / 'report'
        with patch.object(Auditor, 'run_audit', incomplete):
            rc = main(['--run', str(self.root), '--output', str(out)])
        self.assertEqual(rc, 2)
        self.assertFalse((out / 'RESULTS.md').exists())
        self.assertFalse(json.loads((out / 'verification.json').read_text())['passed'])


class PairedCalculationTests(unittest.TestCase):
    def test_rescues_losses_and_three_comparison_directions(self):
        rows = [outcome(100, False, True, False), outcome(101, True, False, True),
                outcome(102, True, False, False), outcome(103, False, False, True)]
        s = summarize_comparison(rows, 'nominal', 'score')
        self.assertEqual((s['rescues'], s['lost_successes'], s['baseline_successes'], s['candidate_successes']), (1, 2, 2, 1))
        self.assertEqual(s['paired_difference'], -.25)
        u = summarize_comparison(rows, 'uniform', 'score')
        self.assertEqual((u['rescues'], u['lost_successes']), (1, 2))
        n = summarize_comparison(rows, 'nominal', 'uniform')
        self.assertEqual((n['rescues'], n['lost_successes'], n['paired_difference']), (1, 1, 0))

    def test_ineligible_and_incomplete_sources_excluded_from_descriptive_aggregate(self):
        from report_score_selection_pilot import COMPARISONS
        rows = [outcome(s, False, True, False) for s in range(100, 108)]
        complete = {'seed': 27110, 'phase': 'pilot', 'status': 'complete', 'eligible': True,
                    'evaluation_outcomes': rows, 'comparisons': {k: summarize_comparison(rows, *m) for k, m in COMPARISONS.items()}}
        incomplete = {**complete, 'seed': 27111, 'status': 'incomplete'}
        ineligible = {'seed': 27112, 'phase': 'pilot', 'status': 'ineligible', 'eligible': False}
        a = aggregate_states([complete, incomplete, ineligible])
        self.assertEqual(a['independent_source_states'], 1)
        self.assertEqual(a['pairs'], 8)
        self.assertEqual(a['method_successes'], {'nominal': 0, 'score': 8, 'uniform': 0})
        self.assertEqual(a['comparisons']['score_vs_nominal']['source_equal_weight_difference'], 1.)


if __name__ == '__main__':
    unittest.main()
