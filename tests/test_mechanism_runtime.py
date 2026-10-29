"""Simulator-free integrity checks for the bounded mechanism runner."""

from collections import deque
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import random
import sys
import tempfile
import unittest

import numpy as np


_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "src"))
sys.path.insert(0, str(_ROOT / "scripts"))
from run_mechanism_pilot import (  # noqa: E402
    assert_same_tree,
    env_randomness,
    seed_for,
    verify_completed,
)


class SeedIntegrityTests(unittest.TestCase):
    def test_reproducible_and_independent_of_candidate_identity_or_order(self):
        config = {"rng_root": 2718}
        expected = seed_for(config, "environment-python", 17, 0, 8)
        for candidate in ("nominal", "minus_full", "minus_half", "plus_half", "plus_full"):
            with self.subTest(candidate=candidate):
                candidate_config = {
                    **config,
                    "candidate_id": candidate,
                    "candidate_order": [candidate, "nominal"],
                }
                self.assertEqual(
                    seed_for(candidate_config, "environment-python", 17, 0, 8), expected
                )
        self.assertEqual(seed_for(config, "environment-python", 17, 0, 8), expected)

    def test_phase_streams_sources_steps_namespaces_and_roots_are_separate(self):
        config = {"rng_root": 2718}
        phase_seeds = [
            {seed_for(config, "policy-torch", 17, stream, 8) for stream in streams}
            for streams in ([0, 1, 2], [100, 101, 102], [200, 201, 202])
        ]
        self.assertTrue(all(len(seeds) == 3 for seeds in phase_seeds))
        self.assertEqual(len(set.union(*phase_seeds)), 9)
        seeds = {
            seed_for({"rng_root": root}, namespace, source, 100, step)
            for root in (2718, 2719)
            for namespace in ("policy-torch", "environment-python", "environment-numpy")
            for source in (17, 18)
            for step in (8, 16)
        }
        self.assertEqual(len(seeds), 24)


class EnvironmentRandomnessTests(unittest.TestCase):
    def setUp(self):
        self.original_python = random.getstate()
        self.original_numpy = np.random.get_state()
        self.addCleanup(random.setstate, self.original_python)
        self.addCleanup(np.random.set_state, self.original_numpy)
        random.seed(1234)
        np.random.seed(5678)
        self.config = {"rng_root": 2718}

    def assertRandomStatesEqual(self, expected_python, expected_numpy):
        self.assertEqual(random.getstate(), expected_python)
        actual_numpy = np.random.get_state()
        self.assertEqual(actual_numpy[0], expected_numpy[0])
        np.testing.assert_array_equal(actual_numpy[1], expected_numpy[1])
        self.assertEqual(actual_numpy[2:], expected_numpy[2:])

    def test_restores_caller_states_and_reproduces_draws(self):
        draws = []
        for _ in range(2):
            # The two callers enter with different ambient states.
            random.random()
            np.random.random(7)
            before_python, before_numpy = random.getstate(), np.random.get_state()
            with env_randomness(self.config, 17, 100, 8):
                draws.append(([random.random() for _ in range(4)], np.random.random(5)))
            self.assertRandomStatesEqual(before_python, before_numpy)
        self.assertEqual(draws[0][0], draws[1][0])
        np.testing.assert_array_equal(draws[0][1], draws[1][1])

    def test_restores_both_states_after_exception(self):
        before_python, before_numpy = random.getstate(), np.random.get_state()
        with self.assertRaisesRegex(RuntimeError, "interrupted step"):
            with env_randomness(self.config, 17, 200, 8):
                random.random()
                np.random.random(5)
                raise RuntimeError("interrupted step")
        self.assertRandomStatesEqual(before_python, before_numpy)


class SnapshotIntegrityTests(unittest.TestCase):
    def test_copied_controller_buffers_compare_contents_and_detect_mutations(self):
        class DeltaBufferLike:
            def __init__(self):
                self.dim = 3
                self.current = np.array([0.1, 0.2, 0.3])
                self.last = np.array([0.0, 0.1, 0.2])

        class RingBufferLike:
            def __init__(self):
                self.dim = 3
                self.buffer = np.arange(12, dtype=np.float64).reshape(4, 3)
                self.ptr = 2

        class DifferentRingBuffer(RingBufferLike):
            pass

        snapshot = {"controller": {"delta": DeltaBufferLike(), "ring": RingBufferLike()}}
        copied = deepcopy(snapshot)
        self.assertIsNot(copied["controller"]["delta"], snapshot["controller"]["delta"])
        self.assertIsNot(copied["controller"]["ring"], snapshot["controller"]["ring"])
        assert_same_tree(snapshot, copied)

        for component in ("dim", "current", "last", "buffer", "ptr", "type"):
            changed = deepcopy(snapshot)
            if component in ("current", "last"):
                getattr(changed["controller"]["delta"], component)[0] += 0.5
                path = rf"snapshot\.controller\.delta\.{component}"
            elif component == "dim":
                changed["controller"]["delta"].dim = 4
                path = r"snapshot\.controller\.delta\.dim"
            elif component == "buffer":
                changed["controller"]["ring"].buffer[0, 1] += 1
                path = r"snapshot\.controller\.ring\.buffer"
            elif component == "ptr":
                changed["controller"]["ring"].ptr += 1
                path = r"snapshot\.controller\.ring\.ptr"
            else:
                # Identical field values still cannot substitute a different class.
                changed["controller"]["ring"] = DifferentRingBuffer()
                path = r"snapshot\.controller\.ring"
            with self.subTest(component=component), self.assertRaisesRegex(AssertionError, path):
                assert_same_tree(snapshot, changed)

    def test_detects_nested_controller_history_and_rng_mutations(self):
        snapshot = {
            "controller": {"goal_pos": np.array([0.1, 0.2, 0.3], dtype=np.float64)},
            "history": deque([np.array([1, 2], dtype=np.float32)], maxlen=2),
            "rng": {
                "python": random.Random(17).getstate(),
                "numpy": np.random.RandomState(19).get_state(),
            },
        }
        assert_same_tree(snapshot, deepcopy(snapshot))
        for component in ("controller", "history", "python", "numpy"):
            changed = deepcopy(snapshot)
            if component == "controller":
                changed["controller"]["goal_pos"][1] += 0.01
                path = r"snapshot\.controller\.goal_pos"
            elif component == "history":
                changed["history"][0][1] += 1
                path = r"snapshot\.history\[0\]"
            elif component == "python":
                version, state, gaussian = changed["rng"]["python"]
                changed_state = list(state)
                changed_state[4] ^= 1
                changed["rng"]["python"] = (version, tuple(changed_state), gaussian)
                path = r"snapshot\.rng\.python"
            else:
                changed["rng"]["numpy"][1][4] ^= np.uint32(1)
                path = r"snapshot\.rng\.numpy"
            with self.subTest(component=component), self.assertRaisesRegex(AssertionError, path):
                assert_same_tree(snapshot, changed)


class CompletedPreflightIntegrityTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name)
        self.config = {"preflight_future_streams": [200, 201]}
        self.names = ["natural", "replay", "future-200", "future-201"]
        source = self.folder / "source_inputs.npz"
        np.savez_compressed(source, full=np.zeros((10, 10), dtype=np.float32))
        self.write_json("source.json", {
            "eligible": True,
            "seed": 17,
            "files": {source.name: self.digest(source)},
        })
        self.write_json("complete.json", {"eligible": True, "seed": 17, "phase": "preflight"})
        for name in self.names:
            trace = self.folder / f"{name}.npz"
            np.savez_compressed(
                trace,
                observations=np.zeros((2, 3)),
                actions=np.zeros((2, 7)),
                trace=np.arange(10).reshape(2, 5),
            )
            self.write_json(f"{name}.json", {
                "trace_file": trace.name,
                "trace_sha256": self.digest(trace),
            })

    def digest(self, path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def write_json(self, name, value):
        (self.folder / name).write_text(json.dumps(value))

    def test_accepts_intact_completed_preflight(self):
        verify_completed(self.folder, self.config, "preflight")

    def test_rejects_missing_trajectory(self):
        for name in self.names:
            path = self.folder / f"{name}.npz"
            saved = path.read_bytes()
            with self.subTest(name=name):
                path.unlink()
                try:
                    with self.assertRaises(FileNotFoundError):
                        verify_completed(self.folder, self.config, "preflight")
                finally:
                    path.write_bytes(saved)

    def test_rejects_modified_trajectory(self):
        for name in self.names:
            path = self.folder / f"{name}.npz"
            saved = path.read_bytes()
            with self.subTest(name=name):
                path.write_bytes(saved + b"changed")
                try:
                    with self.assertRaisesRegex(AssertionError, "Stored trajectory changed"):
                        verify_completed(self.folder, self.config, "preflight")
                finally:
                    path.write_bytes(saved)

    def test_rejects_missing_run_receipt(self):
        (self.folder / "future-201.json").unlink()
        with self.assertRaisesRegex(AssertionError, "Missing saved run: future-201"):
            verify_completed(self.folder, self.config, "preflight")


if __name__ == "__main__":
    unittest.main()
