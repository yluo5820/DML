#!/usr/bin/env python3
"""Audit the frozen source allocation and materialize pre-action critic features."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from advantage_critic import file_sha256
from dml_pilot.engine import atomic_json, digest, source_hash
from run_branch_supervision_pilot import dataset as cached_dataset

CANDIDATES = ("nominal", "policy_sample", "policy_sample_2")
SPLITS = {"train": "constructive_critic_train", "validation": "constructive_critic_validation",
          "test": "constructive_critic_fresh_test"}
ANCHOR = Path("reports/branch-supervision-pilot-2026-10-28/inputs.json")
OLD_AUDITS = Path("reports/ice-first-experiment-2026-10-19/cluster-results/comparison")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def record_file(path, files):
    path = Path(path)
    files[str(path.resolve())] = file_sha256(path)


def expand(ranges):
    seeds = []
    for first, last in ranges:
        require(isinstance(first, int) and isinstance(last, int) and first <= last, "Invalid seed range")
        seeds.extend(range(first, last + 1))
    require(len(seeds) == len(set(seeds)), "Duplicate allocated seed")
    return sorted(seeds)


def allocations(protocol):
    data = protocol["data"]
    for name in ("training_candidate_ids", "primary_candidate_ids", "secondary_candidate_ids"):
        require(tuple(data[name]) == CANDIDATES, "Candidate order differs from the three-policy protocol")
    roles = {name: expand(data[name + "_ranges"]) for name in ("train", "validation")}
    roles["test"] = expand([data["test_range"]])
    for name in ("train", "validation"):
        require(roles[name] == expand(data["cached_" + name + "_ranges"] + [data["new_" + name + "_range"]]),
                "Cached and new allocation does not match declared allocation")
    require(all(roles.values()), "Empty allocation")
    require(len(set(sum(roles.values(), []))) == sum(map(len, roles.values())), "Train/validation/test overlap")
    require(protocol["collection"]["source_steps"] == [40], "Expected one source at step 40")
    require(protocol["collection"]["candidate_bank"] == "policy_only_v1", "Unexpected candidate bank")
    require(protocol["collection"]["replay_tolerance"] == 0, "Replay must be exact")
    return roles


def source_features(source, bank, seed, split):
    """Only the two pre-action observations and eight executed policy slots enter x."""
    eid, sid = f"episode-{seed:05d}", f"episode-{seed:05d}-step-0040"
    require(source["source_episode_id"] == eid and source["state_id"] == sid
            and source["source_seed"] == seed and source["source_step"] == 40, "Source identity mismatch")
    require(source["split"] == split and source["executed_slice"] == [1, 9]
            and source["prediction_horizon"] == 10, "Source semantics mismatch")
    require(source["snapshot_phase"] == "after_nominal_policy_query_before_execution", "Source is not pre-action")
    require(source["policy_action_representation"] == "absolute_xyz_rotation6d_gripper", "Wrong action representation")
    require([row["candidate_id"] for row in bank] == list(CANDIDATES), "Wrong or duplicate candidate IDs")
    history = np.asarray(source["observation_history"], dtype=np.float32)
    require(history.shape == (2, 23) and np.isfinite(history).all(), "Invalid observation history")
    xs, ys, full = [], [], []
    for i, row in enumerate(bank):
        require(row["source_episode_id"] == eid and row["state_id"] == sid
                and row["source_step"] == 40 and row["split"] == split, "Candidate source mismatch")
        require(row["family"] == ("nominal" if i == 0 else "policy_sample"), "Candidate family mismatch")
        require(type(row["success"]) is bool, "Nonbinary outcome")
        prediction = np.asarray(row["full_prediction"], dtype=np.float32)
        action = np.asarray(row["action"], dtype=float)
        require(prediction.shape == (10, 10) and np.isfinite(prediction).all(), "Invalid full prediction")
        require(action.shape == (8, 7) and np.isfinite(action).all(), "Invalid executed action")
        # Rotation conversion may differ at roundoff across historical platforms.
        from dml_pilot.diffusion_backend import to_sim_actions
        require(np.allclose(action, to_sim_actions(prediction[1:9]), rtol=0, atol=1e-6), "Action/prediction mismatch")
        xs.append(np.concatenate((history.ravel(), prediction[1:9].ravel())))
        ys.append(float(row["success"]))
        full.append(prediction)
    require(np.array_equal(source["nominal_full_prediction"], bank[0]["full_prediction"]), "Nominal prediction mismatch")
    require(np.array_equal(source["nominal_action"], bank[0]["action"]), "Nominal action mismatch")
    return np.asarray(xs), np.asarray(ys, dtype=np.float32), np.asarray(full)


def _manifest(path, protocol, split, seeds, files, selection_hash=None):
    path = Path(path)
    m = read(path / "manifest.json")
    record_file(path / "manifest.json", files)
    expected_identity = {k: m[k] for k in ("schema_version", "config", "provenance", "source_hash")}
    if "composition" in m:
        expected_identity.update(cohort_kind=m["cohort_kind"], composition=m["composition"])
    require(m["fingerprint"] == digest(expected_identity), "Manifest fingerprint mismatch")
    require(m["source_hash"] == source_hash(), "Collection source code differs from audited runtime")
    config = m["config"]
    for key, expected in protocol["collection"].items():
        if key == "split":
            expected = split
        value = config.get(key)
        if key in ("checkpoint", "upstream", "env_metadata"):
            require(value is not None and Path(value).resolve() == Path(expected).resolve(), "Collection path differs: " + key)
        else:
            require(value == expected, "Collection config differs: " + key)
    require(config["seed"] == min(seeds) and config["target_states"] == len(seeds)
            and config["max_episodes"] == len(seeds), "Cohort seed/count allocation mismatch")
    if selection_hash is not None:
        require(config.get("selection_receipt_sha256") == selection_hash, "Collection predates/differs from frozen gate receipt")
    else:
        require("selection_receipt_sha256" not in config, "Development cohort has a test gate receipt")
    summary = read(path / "summary.json")
    record_file(path / "summary.json", files)
    require(summary.get("complete") is True, "Incomplete cohort")
    for key in ("n_states", "n_source_episodes", "accepted_states", "requested_states", "source_episodes"):
        require(summary[key] == len(seeds), "Summary count mismatch: " + key)
    require(summary["n_candidates_per_state"] == 3 and summary["n_branch_outcomes"] == 3 * len(seeds), "Summary bank count mismatch")
    require(summary["collection_ledger"]["rejected_states"] == 0, "Cohort contains rejected replay states")
    require(not list((path / "episodes").glob(".partial-*")), "Uncommitted episode exists")
    return m, summary


def audit_cohort(path, protocol, seeds, role, *, selection_hash=None):
    """Read complete sources only; incomplete/invalid episodes are never label-filtered."""
    path, seeds = Path(path), list(seeds)
    files = {}
    split = SPLITS[role]
    manifest, summary = _manifest(path, protocol, split, seeds, files, selection_hash)
    expected_reverse = set()
    if "composition" in manifest:
        composition = manifest["composition"]
        require(len(composition) == protocol["execution"]["shards"], "Unexpected shard count")
        shard_seeds, shard_paths = [], set()
        for item in composition:
            shard = (path / item["path"]).resolve()
            require(shard not in shard_paths, "Repeated composition shard")
            shard_paths.add(shard)
            require(file_sha256(shard / "manifest.json") == item["manifest_sha256"], "Shard manifest hash mismatch")
            sm = read(shard / "manifest.json")
            ss = list(range(sm["config"]["seed"], sm["config"]["seed"] + sm["config"]["target_states"]))
            sm, _ = _manifest(shard, protocol, split, ss, files, selection_hash)
            require(sm["fingerprint"] == item["fingerprint"] and sm["provenance"] == manifest["provenance"], "Shard provenance mismatch")
            require("composition" not in sm, "Nested cohort composition unsupported")
            actual = sorted(read(p / "episode.json")["seed"] for p in (shard / "episodes").glob("episode-*"))
            require(actual == ss, "Shard episodes differ from allocated seeds")
            for seed in ss:
                require((path / "episodes" / f"episode-{seed:05d}").resolve()
                        == (shard / "episodes" / f"episode-{seed:05d}").resolve(), "Composition episode link mismatch")
            shard_seeds.extend(ss)
            expected_reverse.update(ss[:sm["config"]["order_check_states"]])
        require(sorted(shard_seeds) == seeds, "Shard seeds do not exactly cover allocation")
    else:
        require(protocol["execution"]["shards"] == 1, "Expected a combined sharded cohort")
        expected_reverse.update(seeds[:manifest["config"]["order_check_states"]])
    rows, seen, reversed_seeds = [], [], set()
    for folder in sorted((path / "episodes").glob("episode-*")):
        episode_path = folder / "episode.json"
        episode = read(episode_path)
        record_file(episode_path, files)
        seed = episode["seed"]
        eid, sid = f"episode-{seed:05d}", f"episode-{seed:05d}-step-0040"
        require(folder.name == episode["episode_id"] == eid and seed not in seen, "Duplicate/mismatched episode")
        seen.append(seed)
        require(episode["ledger"]["rejected_states"] == 0, "Rejected state in episode")
        bank = episode["records"]
        require(len(bank) == 3 and len({r["candidate_id"] for r in bank}) == 3, "Incomplete/duplicate candidate bank")
        by_id = {r["candidate_id"]: r for r in bank}
        require(set(by_id) == set(CANDIDATES), "Unexpected candidate IDs")
        bank = [by_id[c] for c in CANDIDATES]
        require(type(episode["natural_success"]) is bool and episode["natural_success"] == bank[0]["success"], "Nominal/natural outcome mismatch")
        checks = episode["checks"]
        require(len(checks) == 1 and checks[0]["state_id"] == sid, "Wrong source checks")
        replay, order = checks[0]["nominal_replay"], checks[0]["candidate_order"]
        require(replay["passed"] is True and replay["maximum_error"] == 0, "Nominal replay is not exact")
        require(order["passed"] is True and type(order["checked"]) is bool, "Candidate order check failed")
        if order["checked"]:
            comparisons = order["comparisons"]
            require(len(comparisons) == 3 and all(c["passed"] is True and c["maximum_error"] == 0 for c in comparisons), "Reverse replay is not exact for all three candidates")
            reversed_seeds.add(seed)
        source_path = folder / sid / "source.json"
        source = read(source_path)
        record_file(source_path, files)
        snapshot_path = source_path.parent / "snapshot.pkl"
        record_file(snapshot_path, files)
        require(source["snapshot_sha256"] == file_sha256(snapshot_path), "Snapshot hash mismatch")
        require(source["remaining_horizon"] == protocol["collection"]["horizon"] - 40, "Wrong continuation budget")
        natural_path = folder / "natural.npz"
        record_file(natural_path, files)
        with np.load(natural_path, allow_pickle=False) as natural:
            require(bool(natural["success"].item()) == episode["natural_success"], "Natural trace outcome mismatch")
        x, y, full = source_features(source, bank, seed, split)
        rows.append({"seed": seed, "source": source, "bank": bank, "x": x, "y": y, "full": full})
    require(seen == seeds, "Missing, duplicate, or unallocated episode; no outcome filtering allowed")
    require(reversed_seeds == expected_reverse, "Reverse checks do not match shard allocation")
    audit = {"status": "passed", "episodes": len(rows), "branches": 3 * len(rows), "exact_replays": len(rows),
             "reversed_banks": len(reversed_seeds), "reversed_seeds": sorted(reversed_seeds), "split": split,
             "source_hash": manifest["source_hash"], "manifest_sha256": file_sha256(path / "manifest.json"),
             "collection_ledger": summary["collection_ledger"], "files": files}
    return rows, audit, manifest


def load_cached(scores, contexts_path, protocol):
    """Legacy snapshots remain authenticated by their previously saved audit receipts."""
    scores, contexts_path = Path(scores), Path(contexts_path)
    anchor = read(ANCHOR)
    files = {}
    record_file(ANCHOR, files)
    paths = {"contexts": contexts_path, **{s: scores / (s + "-scores-600") / "raw_scores.json" for s in ("validation", "test")}}
    for name, path in paths.items():
        suffix = "runs/ice-cached-contexts/source_contexts.json" if name == "contexts" else f"runs/ice-cached-scores/{name}-scores-600/raw_scores.json"
        expected = anchor["files"][suffix]
        if isinstance(expected, dict):
            expected = expected["sha256"]
        require(file_sha256(path) == expected, "Cached input differs from prior pilot receipt: " + suffix)
        record_file(path, files)
    contexts = read(contexts_path)
    all_rows, audits = {}, {}
    for name, expected_seeds in (("validation", list(range(7000, 7064))), ("test", list(range(8000, 8128)))):
        audit_path = OLD_AUDITS / (name + "-audit.json")
        audit = read(audit_path)
        record_file(audit_path, files)
        require(audit == {"episodes": len(expected_seeds), "branches": 6 * len(expected_seeds), "exact_replays": len(expected_seeds), "reversed_banks": 4, "status": "passed"}, "Historical replay audit differs")
        raw = read(paths[name])
        require(len(raw["branch_records"]) == 6 * len(expected_seeds), "Historical bank count mismatch")
        ids = [(r["state_id"], r["candidate_id"]) for r in raw["branch_records"]]
        require(len(ids) == len(set(ids)), "Duplicate cached candidate record")
        require(set(contexts[name]) == {f"episode-{s:05d}" for s in expected_seeds}, "Cached context allocation mismatch")
        values = cached_dataset(raw, contexts[name], expected_seeds)
        for i, seed in enumerate(expected_seeds):
            source = contexts[name][f"episode-{seed:05d}"]["data"]
            x, y, full = source_features(source, values["rows"][i], seed, source["split"])
            require(np.array_equal(x, values["x"][i]) and np.array_equal(y, values["y"][i]), "Legacy feature extraction changed")
            all_rows[seed] = {"seed": seed, "x": x, "y": y, "full": full}
        audits[name] = audit
    return all_rows, {"status": "passed", "historical_audits": audits, "files": files,
                      "scope": "Cached bytes authenticated by prior pilot input hashes; original exact replay/snapshot audit receipts retained. Original snapshot files are not reloaded."}


def prepare(protocol_path, cached_scores, cached_contexts, new_train, new_validation, output):
    protocol_path, output = Path(protocol_path), Path(output)
    protocol = read(protocol_path)
    roles = allocations(protocol)
    receipt_path = Path(str(output) + ".receipt.json")
    require(output.exists() or not receipt_path.exists(), "Preparation receipt exists without its data file")
    cached, old_audit = load_cached(cached_scores, cached_contexts, protocol)
    arrays, audits = {}, {"cached": old_audit}
    for role, path in (("train", new_train), ("validation", new_validation)):
        old_seeds = expand(protocol["data"]["cached_" + role + "_ranges"])
        new_seeds = expand([protocol["data"]["new_" + role + "_range"]])
        new_rows, audits[role], _ = audit_cohort(path, protocol, new_seeds, role)
        rows = sorted([cached[s] for s in old_seeds] + new_rows, key=lambda r: r["seed"])
        require([r["seed"] for r in rows] == roles[role], "Materialized role differs from allocation")
        arrays[role + "_x"] = np.asarray([r["x"] for r in rows], dtype=np.float32)
        arrays[role + "_y"] = np.asarray([r["y"] for r in rows], dtype=np.float32)
        arrays[role + "_seeds"] = np.asarray(roles[role], dtype=np.int64)
        require(arrays[role + "_x"].shape == (len(roles[role]), 3, 126), "Wrong feature tensor dimensions")
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        with np.load(output, allow_pickle=False) as existing:
            require(set(existing.files) == set(arrays), "Existing NPZ fields differ from audited allocation")
            for name, values in arrays.items():
                require(existing[name].dtype == values.dtype and np.array_equal(existing[name], values),
                        "Existing NPZ differs from newly audited sources: " + name)
    else:
        temporary = Path(str(output) + ".tmp")
        with temporary.open("wb") as handle:
            np.savez_compressed(handle, **arrays)
        temporary.replace(output)
    receipt = {"status": "complete", "protocol_sha256": file_sha256(protocol_path),
               "preparation_script_sha256": file_sha256(__file__), "data_sha256": file_sha256(output),
               "candidate_ids": list(CANDIDATES), "train_seeds": roles["train"], "validation_seeds": roles["validation"],
               "heldout_test_seeds_not_loaded": roles["test"], "shapes": {k: list(v.shape) for k, v in arrays.items()},
               "features": protocol["data"]["features"], "outcome_filtering": "none", "audits": audits}
    if receipt_path.exists():
        require(read(receipt_path) == receipt, "Existing preparation receipt differs from audited inputs or code")
    else:
        atomic_json(receipt_path, receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("protocol", "cached-scores", "cached-contexts", "new-train", "new-validation", "output"):
        parser.add_argument("--" + name, required=True)
    args = parser.parse_args()
    receipt = prepare(args.protocol, args.cached_scores, args.cached_contexts, args.new_train, args.new_validation, args.output)
    print(json.dumps({"status": receipt["status"], "shapes": receipt["shapes"], "receipt": args.output + ".receipt.json"}))


if __name__ == "__main__":
    main()
