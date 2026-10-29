#!/usr/bin/env python3
"""Bound one local process group by wall time and preserve a small status receipt.

Descendants must inherit the child's process group. Deliberately daemonized
children that call setsid/setpgid are outside this helper's contract.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import fcntl
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time


def utc_now():
    return datetime.now(timezone.utc)


def stamp(value):
    return value.isoformat(timespec="seconds").replace("+00:00", "Z")


def atomic_json(path, value):
    path = Path(path)
    handle, temporary = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(handle, "w") as stream:
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def group_exists(pgid):
    if pgid <= 0 or pgid == os.getpgrp():
        raise ValueError("Refusing to inspect or signal the supervisor's process group")
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False


def signal_group(pgid, signum):
    if pgid <= 0 or pgid == os.getpgrp():
        raise ValueError("Refusing to signal the supervisor's process group")
    try:
        os.killpg(pgid, signum)
        return True
    except ProcessLookupError:
        return False


def remaining_budget(monotonic_deadline, wall_deadline=None):
    """Wall time catches laptop suspend; monotonic time catches clock rollback."""
    remaining = monotonic_deadline - time.monotonic()
    return min(remaining, wall_deadline - time.time()) if wall_deadline is not None else remaining


def clean_child_group(child, hard_deadline, grace_seconds=2.0, wall_deadline=None):
    """Clean descendants even if their direct parent has already exited."""
    child.poll()  # Reap the leader before testing whether anything else remains.
    if not group_exists(child.pid):
        return {"term_sent": False, "kill_sent": False}
    term_sent = signal_group(child.pid, signal.SIGTERM)
    end = min(hard_deadline, time.monotonic() + grace_seconds)
    while remaining_budget(end, wall_deadline) > 0:
        child.poll()
        if not group_exists(child.pid):
            break
        time.sleep(min(.05, max(0., remaining_budget(end, wall_deadline))))
    child.poll()
    kill_sent = signal_group(child.pid, signal.SIGKILL) if group_exists(child.pid) else False
    # SIGKILL has ended computation by the hard deadline; briefly allow reaping.
    child.wait(timeout=5)
    return {"term_sent": term_sent, "kill_sent": kill_sent}


def supervise(args):
    status_path, log_path = Path(args.status).resolve(), Path(args.log).resolve()
    cwd = Path(args.cwd).resolve()
    status_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(str(status_path) + ".lock", "a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("Another supervisor holds this status lock; no job was launched.", file=sys.stderr)
            return 73
        start_utc, start_mono = utc_now(), time.monotonic()
        hard_deadline = start_mono + args.seconds
        wall_deadline = start_utc.timestamp() + args.seconds
        # Reserve a short TERM grace period inside, rather than after, the budget.
        term_grace = min(2., args.seconds * .1)
        receipt = {
            "status": "starting", "command": args.command, "cwd": str(cwd),
            "start_utc": stamp(start_utc),
            "deadline_utc": stamp(start_utc + timedelta(seconds=args.seconds)),
            "end_utc": None, "budget_seconds": args.seconds,
            "supervisor_pid": os.getpid(), "child_pid": None, "child_pgid": None,
            "exit_code": None, "stop_reason": None, "log": str(log_path),
            "caffeinate_pid": None,
        }
        interrupted = []

        def handle_signal(signum, _frame):
            if not interrupted:
                interrupted.append(signum)

        old_handlers = {s: signal.signal(s, handle_signal) for s in (signal.SIGTERM, signal.SIGINT)}
        child = caffeine = None
        exit_status = 1

        def write_status():
            receipt["updated_utc"] = stamp(utc_now())
            receipt["elapsed_seconds"] = max(0., time.time() - start_utc.timestamp())
            receipt["monotonic_elapsed_seconds"] = time.monotonic() - start_mono
            atomic_json(status_path, receipt)

        write_status()
        try:
            binary = shutil.which("caffeinate") if sys.platform == "darwin" else None
            if binary:
                caffeine = subprocess.Popen(
                    [binary, "-i", "-s", "-w", str(os.getpid())],
                    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL, start_new_session=True,
                )
                receipt["caffeinate_pid"] = caffeine.pid
            with open(log_path, "ab", buffering=0) as log:
                child = subprocess.Popen(args.command, cwd=cwd, stdin=subprocess.DEVNULL,
                                         stdout=log, stderr=subprocess.STDOUT,
                                         start_new_session=True)
                receipt.update(status="running", child_pid=child.pid, child_pgid=child.pid)
                write_status()
                heartbeat = time.monotonic() + 30
                while True:
                    code = child.poll()
                    now = time.monotonic()
                    if interrupted:
                        receipt.update(status="failed", stop_reason="supervisor_signal",
                                       received_signal=interrupted[0])
                        exit_status = 128 + interrupted[0]
                        break
                    if code is not None:
                        receipt.update(status="completed" if code == 0 else "failed",
                                       stop_reason="child_exited", exit_code=code)
                        exit_status = code if 0 <= code <= 125 else 1
                        break
                    remaining = remaining_budget(hard_deadline, wall_deadline)
                    if remaining <= term_grace:
                        receipt.update(status="budget_exhausted", stop_reason="wall_time_limit")
                        exit_status = 124
                        break
                    if now >= heartbeat:
                        write_status()
                        heartbeat = now + 30
                    time.sleep(min(.1, max(0., remaining - term_grace)))
                receipt["group_cleanup"] = clean_child_group(child, hard_deadline, term_grace if receipt["status"] == "budget_exhausted" else 2., wall_deadline)
                receipt["exit_code"] = child.returncode
        except Exception as error:
            receipt.update(status="failed", stop_reason="supervisor_error",
                           error=f"{type(error).__name__}: {error}")
            exit_status = 1
            if child is not None:
                try:
                    receipt["group_cleanup"] = clean_child_group(child, hard_deadline, wall_deadline=wall_deadline)
                    receipt["exit_code"] = child.returncode
                except Exception as cleanup_error:
                    receipt["cleanup_error"] = f"{type(cleanup_error).__name__}: {cleanup_error}"
        finally:
            if caffeine is not None:
                caffeine.terminate()
                try:
                    caffeine.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    caffeine.kill()
                    caffeine.wait(timeout=1)
            receipt["end_utc"] = stamp(utc_now())
            receipt["supervisor_exit_code"] = exit_status
            write_status()
            for signum, handler in old_handlers.items():
                signal.signal(signum, handler)
        return exit_status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=28800)
    parser.add_argument("--cwd", default=str(Path.cwd()))
    parser.add_argument("--status", required=True)
    parser.add_argument("--log", required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.command and args.command[0] == "--":
        args.command = args.command[1:]
    if not args.command:
        parser.error("A command is required after --")
    if not math.isfinite(args.seconds) or args.seconds <= 0:
        parser.error("--seconds must be finite and positive")
    return supervise(args)


if __name__ == "__main__":
    sys.exit(main())
