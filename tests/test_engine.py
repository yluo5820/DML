"""Collection contract tests using a software fixture, not robot evidence."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from dml_pilot import engine
from dml_pilot.fixture_backend import FixtureBackend


def config():
    return {
        "backend": "fixture",
        "seed": 17,
        "horizon": 30,
        "target_states": 9,
        "max_episodes": 4,
        "source_steps": [5, 10, 15],
        "perturbation_magnitude": 0.4,
        "replay_tolerance": 1e-12,
        "order_check_states": 9,
        "bootstrap_repetitions": 100,
    }


class CorruptRestoreFixture(FixtureBackend):
    def restore(self, snapshot):
        super().restore(snapshot)
        self.x += 0.01
        self.obs[0] = self.x
        return self.obs.copy()


class StatefulQueryFixture(FixtureBackend):
    """A query changes policy memory, as a recurrent policy query would."""

    def reset(self, seed):
        obs = super().reset(seed)
        self.pending = False
        self.query_count = 0
        return obs

    def propose(self):
        if self.pending:
            raise RuntimeError("Policy queried twice before execution")
        self.pending = True
        self.query_count += 1
        action = super().propose()
        action[0, 1] = self.query_count / 100
        return action

    def step(self, action):
        if not self.pending:
            raise RuntimeError("Action executed without a pending policy query")
        self.pending = False
        return super().step(action)


class EngineTest(unittest.TestCase):
    def run_collection(self, directory, backend=None, settings=None, resume=False):
        with contextlib.redirect_stdout(io.StringIO()):
            return engine.collect(backend or FixtureBackend(), settings or config(), directory, resume=resume)

    def test_complete_run_and_resume_preserve_all_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            result = self.run_collection(directory)
            self.assertTrue(result["complete"])
            self.assertEqual(result["evidence_kind"], "software_fixture_only")
            self.assertEqual(result["n_states"], 9)
            self.assertEqual(result["n_branch_outcomes"], 36)
            self.assertEqual(result["n_source_episodes"], 3)
            self.assertFalse(result["pilot_gates"]["research_hypotheses_tested"])
            root = Path(directory)
            before = {str(path.relative_to(root)): path.read_bytes() for path in root.rglob("*") if path.is_file()}
            resumed = self.run_collection(directory, resume=True)
            after = {str(path.relative_to(root)): path.read_bytes() for path in root.rglob("*") if path.is_file()}
            self.assertEqual(result, resumed)
            self.assertEqual(before, after)

    def test_resume_refuses_changed_configuration(self):
        with tempfile.TemporaryDirectory() as directory:
            self.run_collection(directory)
            changed = config()
            changed["perturbation_magnitude"] = 0.2
            with self.assertRaisesRegex(ValueError, "Cannot resume"):
                self.run_collection(directory, settings=changed, resume=True)
            with self.assertRaisesRegex(ValueError, "Output exists"):
                self.run_collection(directory)

    def test_replay_corruption_stops_without_committing_invalid_outcomes(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(RuntimeError, "Snapshot validation failed"):
                self.run_collection(directory, backend=CorruptRestoreFixture())
            records, ledgers = engine.load_records(directory)
            self.assertEqual(records, [])
            self.assertEqual(sum(ledger.get("rejected_states", 0) for ledger in ledgers), 1)
            self.assertTrue((Path(directory) / "replay_failure.json").exists())
            result = engine.analyze(directory)
            self.assertFalse(result["complete"])
            self.assertFalse(result["pilot_gates"]["snapshot_integrity"])
            self.assertEqual(result["collection_ledger"]["rejected_states"], 1)
            self.assertTrue(result["collection_cost_is_lower_bound"])

    def test_deadlines_order_and_episode_grouping(self):
        with tempfile.TemporaryDirectory() as directory:
            self.run_collection(directory)
            root = Path(directory)
            records, _ = engine.load_records(directory)
            self.assertEqual({row["source_step"] for row in records}, {5, 10, 15})
            deadlines = 0
            for row in records:
                remaining = 30 - row["source_step"]
                self.assertLessEqual(row["elapsed_steps"], remaining)
                if row["termination_reason"] == "deadline":
                    deadlines += 1
                    self.assertEqual(row["elapsed_steps"], remaining)
                self.assertTrue(row["state_id"].startswith(row["source_episode_id"]))
                self.assertEqual(row["split"], "pilot_development")
                source_dir = root / "episodes" / row["source_episode_id"] / row["state_id"]
                source = json.loads((source_dir / "source.json").read_text())
                self.assertEqual(source["remaining_horizon"], remaining)
                with np.load(source_dir / f"{row['candidate_id']}.npz") as trace:
                    self.assertEqual(len(trace["actions"]), row["elapsed_steps"])
                    self.assertAlmostEqual(trace["observations"][-1, 2] * 30,
                                           row["source_step"] + row["elapsed_steps"])
            self.assertGreater(deadlines, 0)
            for episode in sorted((root / "episodes").glob("episode-*")):
                data = json.loads((episode / "episode.json").read_text())
                self.assertEqual(len(data["checks"]), 3)
                for check in data["checks"]:
                    self.assertTrue(check["nominal_replay"]["passed"])
                    self.assertEqual(check["nominal_replay"]["maximum_error"], 0)
                    self.assertTrue(check["candidate_order"]["checked"])
                    self.assertTrue(check["candidate_order"]["passed"])
                    self.assertEqual(len(check["candidate_order"]["comparisons"]), 4)
                # The factual episode must remain identical to an unbranched run.
                factual = FixtureBackend()
                observation = factual.reset(data["seed"])
                expected_observations, expected_actions = [], []
                for _ in range(data["natural_steps"]):
                    action = factual.propose()[0]
                    expected_observations.append(observation.copy())
                    expected_actions.append(action.copy())
                    observation, _, _ = factual.step(action)
                with np.load(episode / "natural.npz") as natural:
                    np.testing.assert_array_equal(natural["observations"], expected_observations)
                    np.testing.assert_array_equal(natural["actions"], expected_actions)

    def test_snapshot_occurs_after_exactly_one_stateful_policy_query(self):
        with tempfile.TemporaryDirectory() as directory:
            result = self.run_collection(directory, backend=StatefulQueryFixture())
            self.assertTrue(result["complete"])
            self.assertTrue(result["pilot_gates"]["snapshot_integrity"])

    def test_interrupted_attempt_cost_survives_resume(self):
        original_branch = engine.branch
        calls = 0

        def interrupted_branch(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 3:
                raise RuntimeError("simulated interruption")
            return original_branch(*args, **kwargs)

        with tempfile.TemporaryDirectory() as directory:
            with patch("dml_pilot.engine.branch", side_effect=interrupted_branch):
                with self.assertRaisesRegex(RuntimeError, "simulated interruption"):
                    self.run_collection(directory)
            records, ledgers = engine.load_records(directory)
            self.assertEqual(records, [])
            self.assertEqual(len(ledgers), 1)
            attempted_branch_steps = ledgers[0]["branch_transitions"]
            self.assertGreater(attempted_branch_steps, 0)
            result = self.run_collection(directory, resume=True)
            self.assertTrue(result["complete"])
            self.assertEqual(result["n_branch_outcomes"], 36)
            self.assertEqual(result["incomplete_collection_attempts"], 1)
            self.assertTrue(result["collection_cost_is_lower_bound"])
            self.assertEqual(len(list((Path(directory) / "abandoned_attempts").iterdir())), 1)
            committed_records, _ = engine.load_records(directory)
            self.assertEqual(result["collection_ledger"]["branch_transitions"],
                             sum(row["elapsed_steps"] for row in committed_records) + attempted_branch_steps)

    def test_orphan_shards_are_rejected_even_without_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "episodes" / "episode-00000").mkdir(parents=True)
            with self.assertRaisesRegex(ValueError, "orphan"):
                self.run_collection(directory)

    def test_replay_observation_shape_mismatch_cannot_broadcast(self):
        first = {"trace": np.zeros((2, 3)), "actions": np.zeros((2, 7)),
                 "observations": np.zeros((2, 3)), "success": False, "termination_reason": "deadline"}
        second = {**first, "observations": np.zeros((2, 1))}
        self.assertFalse(engine.compare_replays(first, second, 1e-9)["passed"])

    def test_nonfinite_replay_values_are_rejected(self):
        first = {"trace": np.zeros((2, 3)), "actions": np.zeros((2, 7)),
                 "observations": np.zeros((2, 3)), "success": False, "termination_reason": "deadline"}
        second = {**first, "actions": np.full((2, 7), np.nan)}
        result = engine.compare_replays(first, second, 1e-9)
        self.assertFalse(result["passed"])
        self.assertEqual(result["reason"], "nonfinite_trajectory")

    def test_source_steps_must_match_execution_boundaries(self):
        backend = FixtureBackend()
        backend.action_horizon = 2
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "chunk boundaries"):
                self.run_collection(directory, backend=backend)


if __name__ == "__main__":
    unittest.main()
