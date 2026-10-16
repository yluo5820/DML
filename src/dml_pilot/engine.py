"""Collection, replay validation, durable episode shards, and decision analysis."""
from __future__ import annotations

import hashlib
import json
import os
import pickle
import time
from pathlib import Path

import numpy as np

from .metrics import summarize


def atomic_json(path, data):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def source_hash():
    h = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        h.update(path.name.encode())
        h.update(path.read_bytes())
    return h.hexdigest()


def candidates(nominal, low, high, magnitude):
    """Fixed bank: nominal, equal opposite x changes, and gripper sign reversal.

    Magnitude is in normalized controller input units, NOT centimeters.
    Actual distances are measured after clipping to the controller bounds.
    """
    bank = [("nominal", "nominal", nominal.copy())]
    for sign, label in [(-1, "translation_x_negative"), (1, "translation_x_positive")]:
        a = nominal.copy()
        a[:, 0] += sign * magnitude
        bank.append((label, "translation_x", a))
    a = nominal.copy()
    a[:, -1] = np.where(a[:, -1] >= 0, -1, 1)
    bank.append(("gripper_flip", "gripper_flip", a))
    span = np.asarray(high) - np.asarray(low)
    if np.any(span <= 0):
        raise ValueError("Action bounds must have positive range")
    output = []
    for cid, family, raw in bank:
        action = np.clip(raw, low, high)
        output.append({"candidate_id": cid, "family": family, "action": action,
                       "clipped": bool(np.any(raw != action)),
                       "action_distance": float(np.linalg.norm((action - nominal) / span))})
    return output


def branch(backend, action, remaining):
    if remaining < len(action):
        raise ValueError("Candidate exceeds common remaining horizon")
    obs, actions, trace = [], [], []
    success = done = False
    executed = 0
    started = time.perf_counter()
    pending = action
    while executed < remaining and not (success or done):
        for a in pending[:remaining - executed]:
            ob, success, done = backend.step(a)
            executed += 1
            obs.append(ob.copy())
            actions.append(a.copy())
            trace.append(backend.state_vector().copy())
            if success or done:
                break
        if executed < remaining and not (success or done):
            pending = backend.propose()
    return {"success": bool(success), "elapsed_steps": executed,
            "termination_reason": "success" if success else "environment_done" if done else "deadline",
            "seconds": time.perf_counter() - started,
            "observations": np.asarray(obs), "actions": np.asarray(actions), "trace": np.asarray(trace)}


def compare_replays(a, b, tolerance):
    if any(a[key].shape != b[key].shape for key in ("trace", "actions", "observations")):
        return {"passed": False, "maximum_error": None, "reason": "trajectory_length"}
    if any(not np.isfinite(run[key]).all() for run in (a, b) for key in ("trace", "actions", "observations")):
        return {"passed": False, "maximum_error": None, "reason": "nonfinite_trajectory"}
    error = max(float(np.max(np.abs(a[k] - b[k]), initial=0)) for k in ("trace", "actions", "observations"))
    passed = error <= tolerance and a["success"] == b["success"] and a["termination_reason"] == b["termination_reason"]
    return {"passed": bool(passed), "maximum_error": error, "reason": "matched" if passed else "replay_divergence"}


def load_records(output):
    records, ledgers = [], []
    output = Path(output)
    for episode in sorted((output / "episodes").glob("episode-*")):
        data = json.loads((episode / "episode.json").read_text())
        records.extend(data["records"])
        ledgers.append(data["ledger"])
    # Failed/interrupted work costs resources even though its records were never
    # committed. Preserve that cost separately from the accepted dataset.
    incomplete = list((output / "episodes").glob(".partial-episode-*"))
    incomplete += list((output / "abandoned_attempts").glob("episode-*"))
    for attempt in sorted(incomplete):
        path = attempt / "attempt.json"
        data = json.loads(path.read_text()) if path.exists() else {"ledger": {}}
        ledgers.append({**data["ledger"], "incomplete": True})
    return records, ledgers


def analyze(output, config=None):
    output = Path(output)
    manifest = json.loads((output / "manifest.json").read_text())
    config = config or manifest["config"]
    records, ledgers = load_records(output)
    result = summarize(records, bootstrap_repetitions=config.get("bootstrap_repetitions", 500), seed=config["seed"]) if records else {"states": 0}
    states = len({r["state_id"] for r in records})
    grouped = {}
    for r in records:
        grouped.setdefault(r["state_id"], []).append(r)
    informative = sum(len({r["success"] for r in rows}) > 1 for rows in grouped.values())
    headroom = sum(not next(r["success"] for r in rows if r["family"] == "nominal") and any(r["success"] for r in rows) for rows in grouped.values())
    result.update({"evidence_kind": manifest["provenance"]["evidence_kind"], "complete": states >= config["target_states"],
                   "accepted_states": states, "requested_states": config["target_states"],
                   "source_episodes": sum(not x.get("incomplete", False) for x in ledgers),
                   "incomplete_collection_attempts": sum(x.get("incomplete", False) for x in ledgers),
                   "collection_cost_is_lower_bound": any(x.get("incomplete", False) for x in ledgers),
                   "collection_ledger": {k: sum(x.get(k, 0) for x in ledgers) for k in
                      ["natural_transitions", "branch_transitions", "validation_transitions", "rejected_states", "seconds"]},
                   "pilot_gates": {"snapshot_integrity": states > 0 and all(x.get("rejected_states", 0) == 0 for x in ledgers),
                       "mixed_outcome_states": informative, "nominal_failure_with_successful_alternative": headroom,
                       "exploratory_target_mixed_states": 10, "exploratory_target_headroom_states": 5,
                       "research_hypotheses_tested": False},
                   "split": config.get("split", "pilot_development"),
                   "limitations": ["Interpret according to the recorded episode split; never retune a protocol on held-out outcomes.",
                       "This collection summary contains negative controls only; fitted-score comparisons are separate artifacts.",
                       "Hindsight best is based on single realized outcomes, not expected success probabilities.",
                       "Outcomes depend on the recorded policy, action semantics, execution horizon and continuation."]})
    atomic_json(output / "summary.json", result)
    return result


def collect(backend, config, output, resume=False):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "episodes").mkdir(exist_ok=True)
    if config["horizon"] <= 0 or config["target_states"] <= 0 or config["max_episodes"] <= 0:
        raise ValueError("Positive horizon, target_states and max_episodes are required")
    if not config["source_steps"] or any(t < 0 or t + backend.action_horizon > config["horizon"] for t in config["source_steps"]):
        raise ValueError("Invalid source_steps")
    if len(set(config["source_steps"])) != len(config["source_steps"]):
        raise ValueError("Duplicate source steps")
    if any(t % backend.action_horizon != 0 for t in config["source_steps"]):
        raise ValueError("Source steps must align with policy execution chunk boundaries")
    provenance = backend.provenance()
    identity = {"schema_version": 1, "config": config, "provenance": provenance, "source_hash": source_hash()}
    fingerprint = digest(identity)
    path = output / "manifest.json"
    if path.exists():
        old = json.loads(path.read_text())
        if not resume:
            raise ValueError("Output exists; use --resume with identical settings or a new directory")
        if old["fingerprint"] != fingerprint:
            raise ValueError("Cannot resume: code, configuration, checkpoint or environment changed")
    else:
        if any((output / "episodes").iterdir()):
            raise ValueError("Cannot use orphan episode shards without their manifest")
        atomic_json(path, {**identity, "fingerprint": fingerprint, "created_unix": time.time(),
                          "snapshot_warning": "Pickle snapshots are trusted local artifacts; never load untrusted files."})
    records, _ = load_records(output)
    accepted = len({r["state_id"] for r in records})
    for episode_index in range(config["max_episodes"]):
        if accepted >= config["target_states"]:
            break
        episode_seed = config["seed"] + episode_index
        identifier = episode_seed if config.get("episode_id_from_seed", False) else episode_index
        eid = f"episode-{identifier:05d}"
        target = output / "episodes" / eid
        if target.exists():
            continue
        stage = output / "episodes" / (".partial-" + eid)
        if stage.exists():
            abandoned = output / "abandoned_attempts"
            abandoned.mkdir(exist_ok=True)
            attempt_index = 0
            archive = abandoned / f"{eid}-attempt-{attempt_index:05d}"
            while archive.exists():
                attempt_index += 1
                archive = abandoned / f"{eid}-attempt-{attempt_index:05d}"
            stage.replace(archive)
        stage.mkdir()
        started = time.perf_counter()
        observation = backend.reset(episode_seed)
        ledger = dict(natural_transitions=0, branch_transitions=0, validation_transitions=0, rejected_states=0)
        def persist_attempt():
            ledger["seconds"] = time.perf_counter() - started
            atomic_json(stage / "attempt.json", {"episode_id": eid, "ledger": ledger,
                        "status": "incomplete", "cost_is_lower_bound": True})
        persist_attempt()
        rows, checks, natural_obs, natural_actions, natural_steps = [], [], [], [], []
        proposal_steps, proposal_history, proposal_full = [], [], []
        natural_success = False
        t = 0
        while t < config["horizon"]:
            nominal = backend.propose()
            if nominal.shape != (backend.action_horizon, backend.action_dim) or not np.all(np.isfinite(nominal)):
                raise ValueError("Policy returned invalid action chunk")
            if hasattr(backend, "source_context"):
                context = backend.source_context()
                proposal_steps.append(t)
                proposal_history.append(context["observation_history"])
                proposal_full.append(context["nominal_full_prediction"])
            if t in config["source_steps"] and accepted < config["target_states"]:
                sid = f"{eid}-step-{t:04d}"
                snapshot = backend.snapshot()
                source_observation = observation.copy()
                bank = (backend.candidate_bank(nominal, config) if hasattr(backend, "candidate_bank") else
                        candidates(nominal, backend.action_low, backend.action_high, config["perturbation_magnitude"]))
                source_context = backend.source_context() if hasattr(backend, "source_context") else {}
                state_dir = stage / sid
                state_dir.mkdir()
                # The original, uninterrupted branch is the reference. Restore is tested against it.
                reference = branch(backend, nominal, config["horizon"] - t)
                ledger["validation_transitions"] += reference["elapsed_steps"]
                persist_attempt()
                outcomes = {}
                for candidate in bank:
                    backend.restore(snapshot)
                    outcome = branch(backend, candidate["action"], config["horizon"] - t)
                    outcomes[candidate["candidate_id"]] = outcome
                    ledger["branch_transitions"] += outcome["elapsed_steps"]
                    persist_attempt()
                replay = compare_replays(reference, outcomes["nominal"], config["replay_tolerance"])
                order_check = {"passed": True, "checked": False}
                if accepted < config["order_check_states"]:
                    errors = []
                    for candidate in reversed(bank):
                        backend.restore(snapshot)
                        repeated = branch(backend, candidate["action"], config["horizon"] - t)
                        ledger["validation_transitions"] += repeated["elapsed_steps"]
                        persist_attempt()
                        errors.append(compare_replays(outcomes[candidate["candidate_id"]], repeated, config["replay_tolerance"]))
                    order_check = {"passed": all(e["passed"] for e in errors), "checked": True, "comparisons": errors}
                checks.append({"state_id": sid, "nominal_replay": replay, "candidate_order": order_check})
                backend.restore(snapshot)
                if not replay["passed"] or not order_check["passed"]:
                    ledger["rejected_states"] += 1
                    persist_attempt()
                    atomic_json(output / "replay_failure.json", {"state_id": sid, "checks": checks[-1], "ledger": ledger})
                    raise RuntimeError("Snapshot validation failed; collection stopped without treating invalid branches as failures")
                snapshot_bytes = pickle.dumps(snapshot, protocol=5)
                (state_dir / "snapshot.pkl").write_bytes(snapshot_bytes)
                atomic_json(state_dir / "source.json", {"state_id": sid, "source_episode_id": eid, "source_seed": episode_seed,
                    "source_step": t, "remaining_horizon": config["horizon"] - t, "split": config.get("split", "pilot_development"),
                    "snapshot_sha256": hashlib.sha256(snapshot_bytes).hexdigest(), "observation": source_observation.tolist(),
                    "nominal_action": nominal.tolist(), "snapshot_phase": "after_nominal_policy_query_before_execution",
                    **source_context})
                for candidate in bank:
                    cid = candidate["candidate_id"]
                    outcome = outcomes[cid]
                    np.savez_compressed(state_dir / (cid + ".npz"), observations=outcome["observations"], actions=outcome["actions"])
                    rows.append({"state_id": sid, "source_episode_id": eid, "source_step": t, "split": config.get("split", "pilot_development"),
                        "candidate_id": cid, "family": candidate["family"], "action": candidate["action"].tolist(),
                        "clipped": candidate["clipped"], "action_distance": candidate["action_distance"],
                        "success": outcome["success"], "elapsed_steps": outcome["elapsed_steps"],
                        "collection_transition_cost": outcome["elapsed_steps"], "termination_reason": outcome["termination_reason"],
                        "seconds": outcome["seconds"],
                        **{k: candidate[k] for k in ("full_prediction", "action_distance_units") if k in candidate},
                        "scores": {"constant": 0.0, "negative_action_distance": -candidate["action_distance"]}})
                accepted += 1
                print(json.dumps({"state": sid, "accepted": accepted, "outcomes": {k: v["success"] for k,v in outcomes.items()},
                                  "replay_max_error": replay["maximum_error"]}), flush=True)
            # Branch work leaves the post-query source restored. Continue the factual episode.
            for a in nominal[:config["horizon"] - t]:
                natural_obs.append(observation.copy())
                natural_actions.append(a.copy())
                natural_steps.append(t)
                observation, natural_success, done = backend.step(a)
                t += 1
                ledger["natural_transitions"] += 1
                persist_attempt()
                if natural_success or done:
                    break
            if natural_success or done:
                break
        np.savez_compressed(stage / "natural.npz", observations=np.asarray(natural_obs), actions=np.asarray(natural_actions),
                            steps=np.asarray(natural_steps), success=natural_success)
        if proposal_steps:
            np.savez_compressed(stage / "proposals.npz", steps=np.asarray(proposal_steps),
                                observation_history=np.asarray(proposal_history),
                                full_prediction=np.asarray(proposal_full))
        ledger["seconds"] = time.perf_counter() - started
        atomic_json(stage / "episode.json", {"episode_id": eid, "seed": episode_seed, "natural_success": bool(natural_success),
                    "natural_steps": t, "ledger": ledger, "checks": checks, "records": rows})
        stage.replace(target)
        analyze(output, config)
    return analyze(output, config)
