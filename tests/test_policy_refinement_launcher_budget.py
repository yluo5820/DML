"""Execute the real launcher bootstrap against Slurm timing edge cases."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / 'cluster/policy_refinement_pilot.sbatch'
FAILED_RECEIPT = ROOT / 'runs/policy-refinement-2026-12-06-repair/failed-7590794-inventory.json'
# These are the three original fields recorded for failed ICE job 7590794.
RECORDED_FIELDS = ('JobId=7590794 TimeLimit=07:39:00\n'
                   'StartTime=2026-12-06T11:50:21 EndTime=2026-12-06T19:29:22\n')


def bootstrap_source():
    marker = '"$bootstrap" - "$results" "$prior_seconds" <<\'PY\'\n'
    source = LAUNCHER.read_text()
    if source.count(marker) != 1:
        raise AssertionError('Expected exactly one production allocation bootstrap')
    return source.split(marker, 1)[1].split('\nPY\n', 1)[0]


class LauncherBudgetTests(unittest.TestCase):
    def execute(self, slurm=RECORDED_FIELDS, prior='1260'):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            (directory / 'receipts').mkdir()
            receipt = directory / 'receipts/slurm.txt'
            receipt.write_text(slurm)
            process = subprocess.run([sys.executable, '-', str(directory), str(prior)],
                                     input=bootstrap_source(), text=True, capture_output=True,
                                     env=os.environ.copy())
            self.assertEqual(receipt.read_text(), slurm)
            files = {str(p.relative_to(directory)): p.read_text()
                     for p in directory.rglob('*') if p.is_file()}
            return process, files

    def check_success(self, slurm, prior, effective_duration, reported_duration):
        process, files = self.execute(slurm, prior)
        self.assertEqual(process.returncode, 0, process.stderr)
        start = float(files['receipts/allocation-start.txt'])
        deadline = float(files['receipts/deadline.txt'])
        self.assertEqual(deadline, start + effective_duration - 120)
        self.assertLessEqual(float(prior) + effective_duration, 28800)
        self.assertEqual(float(files['receipts/setup-deadline.txt']),
                         min(start + 5400, start + effective_duration - 1800))
        budget = json.loads(files['receipts/allocation-budget.json'])
        self.assertIn(start + reported_duration, budget.values(),
                      'The unmodified Slurm-reported end must be retained')
        workflow = json.loads(files['workflow_status.json'])
        self.assertEqual(workflow['allocation_end_unix'], start + effective_duration)

    def check_rejected(self, slurm, prior='1260'):
        process, files = self.execute(slurm, prior)
        self.assertNotEqual(process.returncode, 0)
        self.assertNotIn('receipts/deadline.txt', files)

    def test_original_one_second_metadata_difference_is_capped(self):
        self.check_success(RECORDED_FIELDS, '1260', 27540, 27541)

    @unittest.skipUnless(FAILED_RECEIPT.exists(), 'Downloaded original Slurm receipt is optional locally')
    def test_actual_downloaded_failure_receipt(self):
        slurm = json.loads(FAILED_RECEIPT.read_text())['receipts']['receipts/slurm.txt']
        self.check_success(slurm, '1260', 27540, 27541)

    def test_new_retry_accounts_for_all_three_previous_attempts(self):
        slurm = RECORDED_FIELDS.replace('07:39:00', '07:38:00').replace('19:29:22', '19:28:22')
        self.check_success(slurm, '1262', 27480, 27481)

    def test_shorter_reported_allocation_end_is_respected(self):
        self.check_success(RECORDED_FIELDS.replace('19:29:22', '19:20:21'), '1260', 27000, 27000)

    def test_later_reported_end_cannot_extend_the_requested_duration(self):
        self.check_success(RECORDED_FIELDS.replace('19:29:22', '20:29:21'), '1260', 27540, 31140)

    def test_zero_day_slurm_duration_format(self):
        self.check_success(RECORDED_FIELDS.replace('07:39:00', '0-07:39:00'), '1260', 27540, 27541)

    def test_oversized_request_is_rejected_even_if_reported_end_is_shorter(self):
        self.check_rejected(RECORDED_FIELDS.replace('07:39:00', '07:40:00').replace('19:29:22', '19:20:21'))

    def test_invalid_or_exhausted_prior_usage_is_rejected(self):
        for prior in ['nan', 'inf', '-inf', '-1', '28800', '28801']:
            with self.subTest(prior=prior):
                self.check_rejected(RECORDED_FIELDS, prior)

    def test_invalid_or_oversized_duration_is_rejected(self):
        for duration in ['UNLIMITED', 'N/A', 'nan', '07:99:00', '07:39:99', '1-00:00:00', '00:00:00']:
            with self.subTest(duration=duration):
                self.check_rejected(RECORDED_FIELDS.replace('07:39:00', duration))

    def test_nonpositive_reported_allocation_is_rejected(self):
        for end in ['11:50:21', '11:50:20']:
            with self.subTest(end=end):
                self.check_rejected(RECORDED_FIELDS.replace('19:29:22', end))

    def test_existing_shutdown_reserve_cannot_be_spent(self):
        for duration in ['00:01:59', '00:02:00']:
            with self.subTest(duration=duration):
                self.check_rejected(RECORDED_FIELDS.replace('07:39:00', duration))

    def test_missing_duration_is_rejected(self):
        self.check_rejected(RECORDED_FIELDS.replace('TimeLimit=07:39:00', ''))


if __name__ == '__main__':
    unittest.main()
