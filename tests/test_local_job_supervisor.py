import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/local_job_supervisor.py"
SPEC = importlib.util.spec_from_file_location("local_supervisor", SCRIPT)
SUPERVISOR = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SUPERVISOR)


class LocalJobSupervisorTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.status = self.root / "status.json"
        self.log = self.root / "job.log"

    def tearDown(self):
        self.temporary.cleanup()

    def command(self, source, seconds=3):
        return [sys.executable, str(SCRIPT), "--seconds", str(seconds), "--cwd", str(self.root),
                "--status", str(self.status), "--log", str(self.log), "--", sys.executable, "-c", source]

    def run_job(self, source, seconds=3):
        result = subprocess.run(self.command(source, seconds), capture_output=True, text=True, timeout=8)
        return result, json.loads(self.status.read_text())

    def assert_not_running(self, pid):
        # A terminated orphan can briefly remain a zombie until the OS reaps it.
        for _ in range(40):
            state = subprocess.run(["ps", "-p", str(pid), "-o", "stat="], capture_output=True, text=True)
            if state.returncode or not state.stdout.strip() or state.stdout.strip().startswith("Z"):
                return
            time.sleep(.05)
        self.fail(f"Child {pid} is still running: {state.stdout}")

    def forking_source(self, leader_exit):
        return f"""
import os,signal,time
from pathlib import Path
pid=os.fork()
if pid==0:
    signal.signal(signal.SIGTERM,signal.SIG_IGN)
    Path('descendant.pid').write_text(str(os.getpid()))
    while True: time.sleep(1)
while not Path('descendant.pid').exists(): time.sleep(.01)
{leader_exit}
"""

    def test_success_and_log_capture(self):
        result, status = self.run_job("import sys; print('out'); print('err',file=sys.stderr)")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(status["status"], "completed")
        self.assertEqual(status["exit_code"], 0)
        self.assertTrue(status["end_utc"].endswith("Z"))
        self.assertEqual(status["child_pid"], status["child_pgid"])
        self.assertNotEqual(status["child_pgid"], os.getpgrp())
        self.assertEqual(status["cwd"], str(self.root.resolve()))
        self.assertIn("deadline_utc", status)
        self.assertIn("out", self.log.read_text())
        self.assertIn("err", self.log.read_text())

    def test_nonzero_exit(self):
        result, status = self.run_job("raise SystemExit(7)")
        self.assertEqual(result.returncode, 7)
        self.assertEqual(status["status"], "failed")
        self.assertEqual(status["exit_code"], 7)

    def test_deadline_counts_sleep_and_clock_rollback(self):
        with patch.object(SUPERVISOR.time, 'monotonic', return_value=20):
            with patch.object(SUPERVISOR.time, 'time', return_value=200):
                self.assertEqual(SUPERVISOR.remaining_budget(30, 190), -10)
                self.assertEqual(SUPERVISOR.remaining_budget(30, 205), 5)
            with patch.object(SUPERVISOR.time, 'time', return_value=100):
                self.assertEqual(SUPERVISOR.remaining_budget(30, 205), 10)

    def test_deadline_kills_group_after_parent_exits_on_term(self):
        result, status = self.run_job(self.forking_source("while True: time.sleep(1)"), seconds=.8)
        self.assertEqual(result.returncode, 124, result.stderr)
        self.assertEqual(status["status"], "budget_exhausted")
        self.assertTrue(status["group_cleanup"]["term_sent"])
        self.assertTrue(status["group_cleanup"]["kill_sent"])
        self.assertLess(status["elapsed_seconds"], 2.)
        self.assert_not_running(int((self.root / "descendant.pid").read_text()))

    def test_normal_and_failed_exit_clean_surviving_descendants(self):
        for code in (0, 9):
            with self.subTest(code=code):
                pidfile = self.root / "descendant.pid"
                pidfile.unlink(missing_ok=True)
                result, status = self.run_job(self.forking_source(f"raise SystemExit({code})"))
                self.assertEqual(result.returncode, code, result.stderr)
                self.assertEqual(status["status"], "completed" if code == 0 else "failed")
                self.assertTrue(status["group_cleanup"]["kill_sent"])
                self.assert_not_running(int(pidfile.read_text()))

    def test_lock_rejects_second_writer_and_signal_stops_first(self):
        first = subprocess.Popen(self.command("import time; time.sleep(20)", seconds=5),
                                 stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            for _ in range(60):
                if self.status.exists() and json.loads(self.status.read_text())["status"] == "running":
                    break
                time.sleep(.025)
            else:
                self.fail("First supervisor did not start")
            child_pid = json.loads(self.status.read_text())["child_pid"]
            second = subprocess.run(self.command("raise SystemExit(0)"), capture_output=True, text=True, timeout=3)
            self.assertEqual(second.returncode, 73)
            self.assertIn("status lock", second.stderr)
            self.assertEqual(json.loads(self.status.read_text())["child_pid"], child_pid)
            first.send_signal(signal.SIGTERM)
            first.communicate(timeout=4)
            status = json.loads(self.status.read_text())
            self.assertEqual(first.returncode, 128 + signal.SIGTERM)
            self.assertEqual(status["stop_reason"], "supervisor_signal")
            self.assert_not_running(child_pid)
        finally:
            if first.poll() is None:
                first.send_signal(signal.SIGTERM)
                first.communicate(timeout=4)


if __name__ == "__main__":
    unittest.main()
