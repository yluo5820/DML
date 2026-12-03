import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from audit_policy_refinement import bootstrap_summary, conditional_concordance, summarize


def fixture(n=2, futures=4):
    ids = np.arange(68000, 68000 + n)
    return dict(outcomes=np.zeros((n, 18, futures), dtype=bool),
                scores_native=np.zeros((n, 18)), scores_foresight=np.zeros((n, 18)),
                scores_fierce=np.zeros((n, 18)), source_ids=ids,
                allocated_source_ids=ids.copy(), early_success=np.zeros(n, dtype=bool))


def report(data):
    return summarize(**data, draws=512, seed=41)


class RefinementStatisticsTest(unittest.TestCase):
    def test_whole_source_bootstrap_matches_enumerated_two_source_distribution(self):
        # All four possible draws for two sources; nested futures are absent.
        r = bootstrap_summary(np.array([0., 1.]), np.array([[0, 0], [0, 1], [1, 0], [1, 1]]))
        self.assertEqual(r["mean"], .5)
        np.testing.assert_allclose(r["interval_95"], [.0375, .9625])
        with self.assertRaises(ValueError):
            bootstrap_summary([0., 1.], np.array([[0, 0, 1, 1]]))

    def test_early_success_retained_in_utility_excluded_only_from_conditional_diagnostics(self):
        d = fixture()
        d["early_success"][0] = True
        d["outcomes"][0] = True
        d["outcomes"][1, 2] = True
        d["scores_foresight"][1, 2] = -1
        r = report(d)
        self.assertEqual(r["allocated_sources"], 2)
        self.assertEqual(r["early_successes"], 1)
        self.assertEqual(r["banks"]["union"]["methods"]["foresight"]["success"]["mean"], 1.)
        self.assertAlmostEqual(r["primary"]["mean"], 17 / 36)
        c = r["banks"]["union"]["diagnostics"]["foresight"]
        self.assertEqual(c["eligible_sources"], 1)
        self.assertEqual(c["informative_sources"], 1)
        self.assertEqual(c["summary"]["mean"], 1.)

    def test_uniform_expected_preserves_duplicate_logical_slot_multiplicity(self):
        d = fixture(n=1)
        d["outcomes"][0, :17] = True
        d["representatives"] = np.array([[0] * 17 + [17]])
        r = report(d)
        u = r["banks"]["union"]["methods"]["uniform_expected"]
        self.assertAlmostEqual(u["success"]["mean"], 17 / 18)
        self.assertNotIn("rescues", u["versus_nominal"])
        self.assertNotIn("rescues", r["primary"])
        self.assertTrue(r["representative_mapping_checked"])

    def test_opposite_half_selection_does_not_leak_evaluation_outcomes(self):
        d = fixture(n=1)
        d["outcomes"][0, 2, :2] = True
        d["outcomes"][0, 3, 2:] = True
        r = report(d)["banks"]["union"]
        self.assertEqual(r["methods"]["opposite_half_selector"]["success"]["mean"], 0.)
        self.assertEqual(r["methods"]["same_bank_hindsight"]["success"]["mean"], .5)
        self.assertEqual(r["opposite_half_choices"]["selected_using_first_half"], [2])
        self.assertEqual(r["opposite_half_choices"]["selected_using_second_half"], [3])

    def test_secondary_family_choices_use_logical_indices_and_earlier_ties(self):
        d = fixture(n=1)
        d["outcomes"][0, 3] = True
        d["outcomes"][0, 11] = True
        d["scores_foresight"][0, [3, 4, 11, 12]] = -1
        d["scores_native"][0, [3, 4, 11, 12]] = 1
        r = report(d)
        for name in ("native", "foresight"):
            self.assertEqual(r["banks"]["union"]["methods"][name]["logical_choices"], [3])
            self.assertEqual(r["banks"]["endpoint"]["methods"][name]["logical_choices"], [3])
            self.assertEqual(r["banks"]["path_bend"]["methods"][name]["logical_choices"], [11])

    def test_rescue_loss_and_source_direction_counts_are_distinct(self):
        d = fixture(n=3)
        d["outcomes"][:, 0] = [[1, 1, 0, 0], [1, 1, 0, 0], [1, 1, 0, 0]]
        d["outcomes"][:, 2] = [[1, 1, 1, 0], [1, 0, 0, 0], [0, 1, 1, 0]]
        d["scores_foresight"][:, 2] = -1
        c = report(d)["banks"]["union"]["methods"]["foresight"]["versus_nominal"]
        self.assertEqual(c["mean"], 0.)
        self.assertEqual((c["rescues"], c["lost_successes"]), (2, 2))
        self.assertEqual((c["sources_improved"], c["sources_worsened"], c["sources_tied"]), (1, 1, 1))
        self.assertEqual(c["paired_source_future_positions"], 12)

    def test_outcome_and_score_ties_have_explicit_concordance_denominators(self):
        c = conditional_concordance(np.array([[0., 0., 1.]]), np.array([[0, 1, 1]]),
                                    np.array([3]), np.array([True]), draws=8)
        self.assertEqual(c["summary"]["mean"], .75)
        self.assertEqual(c["unequal_outcome_pairs"], 2)
        self.assertEqual(c["outcome_ties"], 1)
        self.assertEqual(c["score_ties_on_unequal_pairs"], 1)

    def test_no_informative_sources_is_null_not_zero_concordance(self):
        r = report(fixture())["banks"]["union"]["diagnostics"]["foresight"]
        self.assertEqual(r["informative_sources"], 0)
        self.assertIsNone(r["summary"]["mean"])
        self.assertIsNone(r["summary"]["interval_95"])

    def test_missing_duplicate_allocations_and_invalid_early_success_rejected(self):
        d = fixture()
        d["allocated_source_ids"] = np.array([68000, 68001, 68002])
        with self.assertRaises(ValueError): report(d)
        d = fixture(); d["source_ids"][1] = d["source_ids"][0]
        with self.assertRaises(ValueError): report(d)
        d = fixture(); d["early_success"][0] = True
        with self.assertRaises(ValueError): report(d)

    def test_nonfinite_scores_nonbinary_outcomes_and_odd_futures_rejected(self):
        d = fixture(); d["scores_native"][0, 0] = np.nan
        with self.assertRaises(ValueError): report(d)
        d = fixture(); d["outcomes"] = d["outcomes"].astype(float); d["outcomes"][0, 0, 0] = .5
        with self.assertRaises(ValueError): report(d)
        d = fixture(futures=3)
        with self.assertRaises(ValueError): report(d)

    def test_false_duplicate_mapping_and_future_reordering_rejected(self):
        d = fixture(n=1); d["representatives"] = np.zeros((1, 18), dtype=int)
        d["outcomes"][0, 3] = True
        with self.assertRaises(ValueError): report(d)
        d = fixture(); d["future_ids"] = np.array([100, 102, 101, 103])
        with self.assertRaises(ValueError): report(d)

    def test_repeating_futures_does_not_increase_bootstrap_sample_size(self):
        d = fixture(n=3)
        d["outcomes"][:, 2] = [[1, 0, 1, 0], [1, 1, 1, 1], [0, 0, 0, 0]]
        d["scores_foresight"][:, 2] = -1
        original = report(d)["primary"]
        d["outcomes"] = np.repeat(d["outcomes"], 2, axis=2)
        repeated = report(d)["primary"]
        self.assertEqual(original, repeated)

    def test_cli_preserves_previous_report_and_does_not_claim_full_audit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); data = root / "records.npz"; output = root / "statistics.json"
            np.savez(data, **fixture())
            command = [sys.executable, str(Path(__file__).resolve().parents[1] / "scripts/audit_policy_refinement.py"),
                       "--input", str(data), "--output", str(output), "--draws", "32"]
            first = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(first.returncode, 0, first.stderr)
            original = output.read_bytes(); r = json.loads(original)
            self.assertTrue(r["statistical_validation_passed"])
            self.assertFalse(r["scientific_verification_complete"])
            self.assertEqual(len(r["input_sha256"]), 64)
            second = subprocess.run(command, capture_output=True, text=True)
            self.assertNotEqual(second.returncode, 0)
            self.assertEqual(output.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
