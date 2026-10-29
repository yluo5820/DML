"""Synthetic-only checks for allocation integrity and locked fresh evaluation."""
import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import prepare_constructive_data as prep
from dml_pilot.diffusion_backend import to_sim_actions
from dml_pilot.engine import atomic_json, digest, source_hash
from evaluate_constructive_critic import evaluate, summarize_predictions, verify_models
from train_advantage_critic import train


def protocol_small():
    p = json.loads((ROOT / "configs/constructive_critic_2026-10-28.json").read_text())
    p["data"].update(cached_train_ranges=[[7000, 7000]], cached_validation_ranges=[[7032, 7032]],
                     new_train_range=[10000, 10001], new_validation_range=[11000, 11000],
                     train_ranges=[[7000, 7000], [10000, 10001]],
                     validation_ranges=[[7032, 7032], [11000, 11000]], test_range=[9000, 9001])
    p["execution"]["shards"] = 1
    p["model"].update(hidden=[4, 4], updates=2, batch_states=2)
    return p


def cohort_fixture(path, protocol, seeds, role="train", selection_hash=None):
    path.mkdir(parents=True)
    config = {**protocol["collection"], "split": prep.SPLITS[role], "seed": min(seeds),
              "target_states": len(seeds), "max_episodes": len(seeds)}
    if selection_hash:
        config["selection_receipt_sha256"] = selection_hash
    identity = {"schema_version": 1, "config": config, "provenance": {}, "source_hash": source_hash()}
    atomic_json(path / "manifest.json", {**identity, "fingerprint": digest(identity)})
    summary = {k: len(seeds) for k in ("n_states", "n_source_episodes", "accepted_states", "requested_states", "source_episodes")}
    summary.update(n_candidates_per_state=3, n_branch_outcomes=3 * len(seeds), complete=True,
                   collection_ledger={"rejected_states": 0})
    atomic_json(path / "summary.json", summary)
    for i, seed in enumerate(seeds):
        eid, sid = f"episode-{seed:05d}", f"episode-{seed:05d}-step-0040"
        folder = path / "episodes" / eid
        source_folder = folder / sid
        source_folder.mkdir(parents=True)
        blob = b"synthetic snapshot; never unpickle"
        (source_folder / "snapshot.pkl").write_bytes(blob)
        prediction = np.zeros((10, 10), dtype=np.float32)
        prediction[:, 3] = 1
        prediction[:, 7] = 1
        action = to_sim_actions(prediction[1:9]).tolist()
        source = {"state_id": sid, "source_episode_id": eid, "source_seed": seed, "source_step": 40,
            "split": prep.SPLITS[role], "executed_slice": [1, 9], "prediction_horizon": 10,
            "snapshot_phase": "after_nominal_policy_query_before_execution",
            "policy_action_representation": "absolute_xyz_rotation6d_gripper", "remaining_horizon": 360,
            "snapshot_sha256": hashlib.sha256(blob).hexdigest(), "observation_history": np.zeros((2, 23)).tolist(),
            "nominal_full_prediction": prediction.tolist(), "nominal_action": action}
        atomic_json(source_folder / "source.json", source)
        records = [{"state_id": sid, "source_episode_id": eid, "source_step": 40, "split": prep.SPLITS[role],
                    "candidate_id": cid, "family": "nominal" if j == 0 else "policy_sample",
                    "success": bool((i + j) % 2), "full_prediction": prediction.tolist(), "action": action}
                   for j, cid in enumerate(prep.CANDIDATES)]
        replay = {"passed": True, "maximum_error": 0}
        order = {"passed": True, "checked": i < config["order_check_states"]}
        if order["checked"]:
            order["comparisons"] = [replay] * 3
        atomic_json(folder / "episode.json", {"episode_id": eid, "seed": seed, "natural_success": records[0]["success"],
            "ledger": {"rejected_states": 0}, "records": records,
            "checks": [{"state_id": sid, "nominal_replay": replay, "candidate_order": order}]})
        np.savez(folder / "natural.npz", success=records[0]["success"])


class ConstructiveDataTests(unittest.TestCase):
    def test_frozen_full_allocation_and_overlap_rejection(self):
        p = prep.read(ROOT / "configs/constructive_critic_2026-10-28.json")
        roles = prep.allocations(p)
        self.assertEqual({k: len(v) for k, v in roles.items()}, {"train": 256, "validation": 64, "test": 128})
        p["data"]["test_range"] = [7000, 7001]
        with self.assertRaisesRegex(ValueError, "overlap"):
            prep.allocations(p)

    def test_full_tensor_assembly_preserves_all_states(self):
        p = prep.read(ROOT / "configs/constructive_critic_2026-10-28.json")
        def row(seed):
            return {"seed": seed, "x": np.full((3, 126), seed, dtype=np.float32), "y": np.array([0, 0, 0], dtype=np.float32)}
        cached = {s: row(s) for s in list(range(7000, 7064)) + list(range(8000, 8128))}
        def fake_audit(path, protocol, seeds, role):
            return [row(s) for s in seeds], {"status": "synthetic"}, {}
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            atomic_json(folder / "protocol.json", p)
            with patch.object(prep, "load_cached", return_value=(cached, {})), patch.object(prep, "audit_cohort", side_effect=fake_audit):
                receipt = prep.prepare(folder / "protocol.json", "unused", "unused", "unused", "unused", folder / "data.npz")
                repeated = prep.prepare(folder / "protocol.json", "unused", "unused", "unused", "unused", folder / "data.npz")
                self.assertEqual(receipt, repeated)
            with np.load(folder / "data.npz") as data:
                self.assertEqual(data["train_x"].shape, (256, 3, 126))
                self.assertEqual(data["validation_x"].shape, (64, 3, 126))
                np.testing.assert_array_equal(data["train_seeds"], prep.allocations(p)["train"])
                self.assertEqual(data["train_y"].sum(), 0)  # No all-failure source gets filtered.
                self.assertFalse(any(k.startswith("test") for k in data.files))
            self.assertEqual(receipt["data_sha256"], prep.file_sha256(folder / "data.npz"))
            with np.load(folder / "data.npz") as original:
                tampered = {k: original[k] for k in original.files}
            tampered["train_y"][0, 0] = 1
            np.savez_compressed(folder / "data.npz", **tampered)
            with patch.object(prep, "load_cached", return_value=(cached, {})), patch.object(prep, "audit_cohort", side_effect=fake_audit):
                with self.assertRaisesRegex(ValueError, "Existing NPZ differs"):
                    prep.prepare(folder / "protocol.json", "unused", "unused", "unused", "unused", folder / "data.npz")

    def test_complete_sources_and_feature_boundary(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cohort"
            p = protocol_small()
            cohort_fixture(path, p, [10000, 10001])
            rows, audit, _ = prep.audit_cohort(path, p, [10000, 10001], "train")
            self.assertEqual(audit["exact_replays"], 2)
            self.assertEqual(audit["reversed_banks"], 1)
            source, bank = copy.deepcopy(rows[0]["source"]), copy.deepcopy(rows[0]["bank"])
            bank[0]["full_prediction"][0][0] += 100
            bank[0]["full_prediction"][9][0] += 100
            source["nominal_full_prediction"] = bank[0]["full_prediction"]
            source["future_observation"] = [999] * 23
            x, _, _ = prep.source_features(source, bank, 10000, prep.SPLITS["train"])
            np.testing.assert_array_equal(x, rows[0]["x"])

    def test_rejects_corruption_missing_and_wrong_replays(self):
        for corruption in ("missing", "duplicate", "snapshot", "replay", "reverse", "source_step"):
            with self.subTest(corruption=corruption), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "cohort"
                p = protocol_small()
                cohort_fixture(path, p, [10000, 10001])
                folder = path / "episodes/episode-10000"
                ep = prep.read(folder / "episode.json")
                if corruption == "missing":
                    folder.rename(path / "omitted-episode")
                elif corruption == "snapshot":
                    (folder / "episode-10000-step-0040/snapshot.pkl").write_bytes(b"wrong")
                else:
                    if corruption == "duplicate":
                        ep["records"][1]["candidate_id"] = "nominal"
                    elif corruption == "replay":
                        ep["checks"][0]["nominal_replay"]["maximum_error"] = 1e-9
                    elif corruption == "reverse":
                        ep["checks"][0]["candidate_order"]["comparisons"] = []
                    else:
                        ep["records"][0]["source_step"] = 41
                    atomic_json(folder / "episode.json", ep)
                with self.assertRaises(ValueError):
                    prep.audit_cohort(path, p, [10000, 10001], "train")

    def test_random_expectation_and_paired_rescue_accounting(self):
        y = np.array([[0, 1, 0], [1, 0, 1], [1, 1, 1], [0, 0, 0]])
        logits = np.tile(np.array([[0, 2, 0]] * 4), (3, 1, 1))
        selection = {k: {"threshold": "never" if k == "bce" else 0, "penalty": 1} for k in ("bce", "pairwise")}
        result = summarize_predictions(y, {"bce": logits, "pairwise": logits}, np.zeros_like(y), selection)
        self.assertEqual(result["methods"]["uniform_random_expected"]["success_rate"], .5)
        method = result["methods"]["pairwise_gated"]
        self.assertEqual(method["rescued_nominal_failures"], 1)
        self.assertEqual(method["lost_nominal_successes"], 1)
        self.assertEqual(method["replacement_rate"], 1)
        self.assertEqual(result["paired_comparisons"]["bce_gated"]["nominal"]["episode_bootstrap_95pct"], [0, 0])

    def test_frozen_fit_reload_evaluation_and_tamper(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            p = protocol_small()
            atomic_json(path / "protocol.json", p)
            roles = prep.allocations(p)
            rng = np.random.default_rng(1)
            np.savez(path / "data.npz", train_x=rng.normal(size=(3, 3, 126)).astype(np.float32),
                     train_y=np.array([[0, 1, 0], [1, 0, 1], [0, 0, 0]], dtype=np.float32),
                     validation_x=rng.normal(size=(2, 3, 126)).astype(np.float32),
                     validation_y=np.array([[0, 1, 0], [1, 0, 0]], dtype=np.float32),
                     train_seeds=roles["train"], validation_seeds=roles["validation"])
            train(path / "data.npz", path / "protocol.json", path / "models")
            _, _, audit = verify_models(path / "protocol.json", path / "models")
            cohort_fixture(path / "test", p, roles["test"], "test", audit["selection_sha256"])
            with patch("evaluate_constructive_critic.score_diffusion", return_value=(np.zeros((2, 3)), {"synthetic": True})):
                result = evaluate(path / "protocol.json", path / "test", path / "models", path / "report")
            self.assertEqual(result["status"], "complete")
            self.assertEqual(result["states"], 2)
            self.assertTrue((path / "report/output_manifest.json").exists())
            selection = prep.read(path / "models/selection.json")
            selection["pairwise"]["threshold"] = "never"
            selection["tampered"] = True
            atomic_json(path / "models/selection.json", selection)
            with self.assertRaisesRegex(ValueError, "receipt hash"):
                verify_models(path / "protocol.json", path / "models")


if __name__ == "__main__":
    unittest.main()
