"""Tamper rejection and paired-statistic tests for the independent reporter."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np


SPEC = importlib.util.spec_from_file_location("mechanism_report", Path(__file__).resolve().parents[1] / "scripts/report_mechanism_pilot.py")
REPORT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(REPORT)


class MechanismReportTest(unittest.TestCase):
    def test_nominal_first_ties_and_paired_harms(self):
        self.assertEqual(REPORT.independent_choice([4, 4, 4, 4, 4]), 0)
        self.assertEqual(REPORT.independent_choice([3, 5, 5, 2, 0]), 1)
        result = REPORT.paired_summary([False, True, True, False], [True, False, True, False])
        self.assertEqual(result["rescues"], 1)
        self.assertEqual(result["lost_successes"], 1)
        self.assertEqual(result["paired_difference"], 0)
        self.assertEqual(result["both_success"], 1)
        self.assertEqual(result["both_failure"], 1)

    def test_correction_preserves_signed_zero_and_unexecuted_bits(self):
        full = np.zeros((10, 10), dtype=np.float32)
        full[0, 0] = -0.0
        full[:, 3] = 1
        full[:, 7] = 1
        full[:, 9] = -1
        config = {"probe_axis": 0, "correction_limits_m": [.01, .01, .01]}
        bank, z = REPORT.expected_bank(full, config)
        self.assertTrue(REPORT.same_bits(bank[0], full))
        self.assertTrue(REPORT.same_bits(bank[:, [0, 9]], np.broadcast_to(full[[0, 9]], (5, 2, 10)).copy()))
        self.assertTrue(REPORT.same_bits(bank[:, :, 3:], np.broadcast_to(full[:, 3:], (5, 10, 7)).copy()))
        self.assertAlmostEqual(float(bank[4, 3, 0]), .0075, places=8)
        np.testing.assert_array_equal(z[:, 0], [0, -1, -.5, .5, 1])

    def make_outcome(self, folder):
        config = {"rng_root": 2026102901}
        name = "evaluation-100-nominal"
        action = np.zeros((8, 7), dtype=np.float64)
        arrays = {"actions": np.zeros((9, 7)), "observations": np.zeros((9, 23)), "trace": np.zeros((9, 10))}
        path = folder / f"{name}.npz"
        np.savez_compressed(path, **arrays)
        row = {"stream": 100, "trace_file": path.name, "trace_sha256": REPORT.sha(path),
               "elapsed_steps": 9, "success": True, "termination_reason": "success", "seconds": 1.0,
               "maximum_controller_position_error": 0.0,
               "queries": [{"step": 48, "seed": REPORT.independent_seed(config, "policy-torch", 27010, 100, 48), "prediction_sha256": "a" * 64}]}
        (folder / f"{name}.json").write_text(json.dumps(row))
        auditor = REPORT.Auditor(folder, folder / "unused.json", recompute_scores=False)
        auditor.config = config
        return auditor, name, action, arrays, row

    def test_changed_executed_orientation_rejected_even_with_updated_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            audit, name, action, arrays, row = self.make_outcome(folder)
            audit.audit_outcome(folder, name, 100, 27010, action)
            arrays["actions"][0, 3] = 0.1
            np.savez_compressed(folder / row["trace_file"], **arrays)
            row["trace_sha256"] = REPORT.sha(folder / row["trace_file"])
            (folder / f"{name}.json").write_text(json.dumps(row))
            with self.assertRaisesRegex(REPORT.AuditError, "Executed first chunk"):
                audit.audit_outcome(folder, name, 100, 27010, action)

    def test_seed_from_another_stream_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            audit, name, action, arrays, row = self.make_outcome(folder)
            row["queries"][0]["seed"] = REPORT.independent_seed(audit.config, "policy-torch", 27010, 101, 48)
            (folder / f"{name}.json").write_text(json.dumps(row))
            with self.assertRaisesRegex(REPORT.AuditError, "Future policy seed"):
                audit.audit_outcome(folder, name, 100, 27010, action)

    def test_missing_query_and_changed_outcome_hash_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            audit, name, action, arrays, row = self.make_outcome(folder)
            row["queries"] = []
            (folder / f"{name}.json").write_text(json.dumps(row))
            with self.assertRaisesRegex(REPORT.AuditError, "query schedule"):
                audit.audit_outcome(folder, name, 100, 27010, action)
            row["trace_sha256"] = "b" * 64
            (folder / f"{name}.json").write_text(json.dumps(row))
            with self.assertRaisesRegex(REPORT.AuditError, "NPZ hash"):
                audit.audit_outcome(folder, name, 100, 27010, action)

    def test_nonfinite_trace_rejected_even_with_matching_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            audit, name, action, arrays, row = self.make_outcome(folder)
            arrays["trace"][5, 2] = np.nan
            np.savez_compressed(folder / row["trace_file"], **arrays)
            row["trace_sha256"] = REPORT.sha(folder / row["trace_file"])
            (folder / f"{name}.json").write_text(json.dumps(row))
            with self.assertRaisesRegex(REPORT.AuditError, "Nonfinite"):
                audit.audit_outcome(folder, name, 100, 27010, action)

    def test_unfinished_attempt_cost_flagged(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            audit, name, action, arrays, row = self.make_outcome(folder)
            (folder / "attempt-one.json").write_text(json.dumps({"name": name, "stream": 100, "state": "complete", "elapsed_steps": 9, "seconds": 1.0}))
            (folder / "attempt-two.json").write_text(json.dumps({"name": name, "stream": 100, "state": "started"}))
            cost = audit.audit_attempts(folder, {name: (100, 0)}, {name: row})
            self.assertEqual(cost["all_attempt_receipts"], 2)
            self.assertEqual(cost["completed_terminal_attempts"], 1)
            self.assertTrue(cost["unfinished_attempt_cost_unknown"])

    def test_default_refuses_incomplete_and_writes_only_verification(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "report"
            def incomplete(auditor):
                auditor.missing.append("pilot/episode-27013/complete.json")
                return {"status": "incomplete"}
            with patch.object(REPORT.Auditor, "run_audit", incomplete):
                code = REPORT.main(["--run", tmp, "--output", str(output)])
            self.assertEqual(code, 2)
            self.assertFalse((output / "RESULTS.md").exists())
            self.assertFalse((output / "results.json").exists())
            self.assertFalse(json.loads((output / "verification.json").read_text())["passed"])


if __name__ == "__main__":
    unittest.main()
