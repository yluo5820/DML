"""Replay cost-capped H2 data acquisition, freeze fits, then collect new Can test episodes."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

from advantage_critic import file_sha256
from dml_pilot.engine import atomic_json
from prepare_constructive_data import audit_cohort
from run_branch_supervision_pilot import bootstrap, dataset, evaluate, fit_model, read

ARMS = ("one_per_state", "paired_branches")
ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/h2_matched_budget_2026-12-06.json"


def allocation(costs, arm, cap, prefix, horizon, rng_seed):
    """Reserve the worst-case cost for one group before reading its actual cost."""
    costs = np.asarray(costs)
    if costs.ndim != 2 or costs.shape[1] != 3 or np.any((costs < 1) | (costs > horizon)):
        raise ValueError("Invalid recorded continuation costs")
    if arm not in ARMS:
        raise ValueError(f"Unknown arm {arm}")
    rng = np.random.default_rng(rng_seed)
    order = rng.permutation(len(costs))
    # Randomize the one-per-state slot assignments in three-state blocks.
    single_slots = np.concatenate([rng.permutation(3) for _ in range((len(costs) + 2) // 3)])
    width = 1 if arm == "one_per_state" else 3
    reserve = prefix + horizon * width
    spent, pairs, groups = 0, [], []
    for position, state in enumerate(order):
        if cap - spent < reserve:
            break
        slots = [int(single_slots[position])] if width == 1 else [0, 1, 2]
        continuation = int(costs[state, slots].sum())
        spent += prefix + continuation
        groups.append({"state_index": int(state), "candidate_indices": slots,
                       "prefix_transitions": prefix, "continuation_transitions": continuation})
        pairs.extend((int(state), slot) for slot in slots)
    if not groups or cap - spent >= reserve:
        raise ValueError("The archive did not support the frozen acquisition cap")
    return np.asarray(pairs, dtype=int), {"transition_cap": cap, "transitions_charged": spent,
        "unused_transitions": cap - spent, "source_count": len(groups), "label_count": len(pairs), "groups": groups}


def development(assets, protocol):
    cached = assets / "runs/ice-cached-scores"
    relative = [Path("runs/ice-cached-contexts/source_contexts.json"),
                *(Path("runs/ice-cached-scores") / f"{split}-scores-600/raw_scores.json"
                  for split in ("validation", "test"))]
    anchor = read(assets / "reports/branch-supervision-pilot-2026-10-28/inputs.json")["files"]
    hashes = {}
    for path in relative:
        key = path.as_posix()
        expected = anchor[key]
        hashes[key] = file_sha256(assets / path)
        if hashes[key] != (expected["sha256"] if isinstance(expected, dict) else expected):
            raise ValueError(f"Archive differs from the training receipt: {key}")
    contexts = read(assets / relative[0])
    selected = [seed for start, end in protocol["archived_development_ranges"] for seed in range(start, end + 1)]
    blocks = []
    for split, span in (("validation", range(7000, 7064)), ("test", range(8000, 8128))):
        seeds = [seed for seed in selected if seed in span]
        blocks.append(dataset(read(cached / f"{split}-scores-600/raw_scores.json"), contexts[split], seeds))
    if sorted(seed for block in blocks for seed in block["seeds"]) != sorted(selected):
        raise ValueError("Archived seed roles differ from the frozen protocol")
    return {name: np.concatenate([block[name] for block in blocks]) for name in ("x", "y", "cost", "seeds")}, hashes


def fit(assets, output, protocol):
    train, hashes = development(assets, protocol)
    records = {}
    torch.set_num_threads(1)
    for arm in ARMS:
        members = []
        for data_seed, model_seed in zip(protocol["allocation_seeds"], protocol["initialization_seeds"], strict=True):
            pairs, ledger = allocation(train["cost"], arm, protocol["transition_cap_per_fit"],
                protocol["source_step"], protocol["terminal_step"] - protocol["source_step"], data_seed)
            model, checkpoint = fit_model(train, pairs, model_seed, protocol)
            path = output / f"{arm}-{model_seed}.npz"
            arrays = {name: value.cpu().numpy() for name, value in model.state_dict().items()}
            np.savez_compressed(path, mean=checkpoint["mean"], scale=checkpoint["scale"], **arrays)
            for group in ledger["groups"]:
                group["source_seed"] = int(train["seeds"][group["state_index"]])
            members.append({"file": path.name, "sha256": file_sha256(path),
                            "initialization_seed": model_seed, "allocation_seed": data_seed, "budget": ledger})
            print(f"{arm} seed {model_seed}: {ledger['source_count']} states, {ledger['label_count']} labels, "
                  f"{ledger['transitions_charged']} charged transitions", flush=True)
        records[arm] = members
    receipt = {"protocol_sha256": file_sha256(CONFIG), "archived_inputs_sha256": hashes, "members": records}
    atomic_json(output / "model-freeze.json", receipt)
    return receipt


def predict(model_path, features, protocol):
    with np.load(model_path, allow_pickle=False) as values:
        x = (features - values["mean"]) / values["scale"]
        for layer in range(len(protocol["network_hidden"]) + 1):
            name = str(2 * layer)
            x = x @ values[f"{name}.weight"].T + values[f"{name}.bias"]
            if layer < len(protocol["network_hidden"]):
                x = np.maximum(x, 0)
    return x[..., 0]


def collect(assets, policy_source, output, first_seed, count, receipt_hash, deadline):
    base = read(ROOT / "configs/constructive_critic_2026-10-28.json")
    collection = {**base["collection"],
        "checkpoint": str(assets / base["collection"]["checkpoint"]),
        "upstream": str(policy_source),
        "env_metadata": str(ROOT / "configs/can_diffusion_env.json")}
    config = {**collection, "seed": first_seed, "target_states": count, "max_episodes": count,
              "selection_receipt_sha256": receipt_hash}
    config_path = output / f"shard-{first_seed}.json"
    atomic_json(config_path, config)
    bank = output / f"bank-{first_seed}"
    print(f"Collecting {count} new episodes starting at seed {first_seed}.", flush=True)
    with (output / f"shard-{first_seed}.log").open("w") as log:
        subprocess.run([sys.executable, "-m", "dml_pilot", "collect", "--config", str(config_path),
                        "--output", str(bank)], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True,
                       timeout=max(1, deadline - time.monotonic()))
    rows, audit, _ = audit_cohort(bank, {**base, "collection": collection, "execution": {"shards": 1}},
        range(first_seed, first_seed + count), "test", selection_hash=receipt_hash)
    atomic_json(output / f"audit-{first_seed}.json", audit)
    print(f"Verified {len(rows)} episodes in shard {first_seed}.", flush=True)
    return rows


def report(rows, models, receipt, protocol):
    x = np.stack([row["x"] for row in rows])
    y = np.stack([row["y"] for row in rows])
    methods = {}
    for arm in ARMS:
        logits = []
        for member in receipt["members"][arm]:
            path = models / member["file"]
            if file_sha256(path) != member["sha256"]:
                raise ValueError("Frozen model changed after fitting")
            logits.append(predict(path, x, protocol))
        methods[arm] = evaluate(y, np.mean(logits, axis=0))
    delta = np.subtract(methods[ARMS[1]]["episode_success"], methods[ARMS[0]]["episode_success"])
    primary = bootstrap(delta, protocol)
    primary["scope"] = "Fresh episode-pair bootstrap conditional on these frozen fits and archived acquisition rules"
    return {"n_fresh_sources": len(rows), "fresh_source_seeds": [row["seed"] for row in rows],
            "primary_paired_minus_one": primary, "methods": methods,
            "native_success": float(y[:, 0].mean()), "uniform_expected": float(y.mean())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--policy-source", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fit-only", action="store_true")
    parser.add_argument("--budget-hours", type=float, default=4)
    args = parser.parse_args()
    if not args.fit_only and (args.policy_source is None or args.budget_hours <= 0):
        parser.error("Fresh collection requires --policy-source and a positive time budget")
    assets, output = args.assets.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    protocol = read(CONFIG)
    atomic_json(output / "protocol.json", protocol)
    models = output / "models"
    models.mkdir()
    receipt = fit(assets, models, protocol)
    if args.fit_only:
        return
    selection_hash = file_sha256(models / "model-freeze.json")
    deadline = time.monotonic() + args.budget_hours * 3600
    start = time.monotonic()
    policy_source = args.policy_source.resolve()
    collect(assets, policy_source, output, protocol["excluded_engineering_start"], 2, selection_hash, deadline)
    seconds = time.monotonic() - start
    total, shards = protocol["fresh_test_episodes"], protocol["test_shards"]
    if total % shards:
        raise ValueError("Each fixed test shard needs the same number of seeds")
    estimate = seconds * (total // shards) / 2 * 2 + 120
    atomic_json(output / "engineering.json", {"excluded_episodes": 2, "seconds": seconds,
                "estimated_seconds_with_margin": estimate, "parallel_shards": shards})
    print(f"Measured test projection with margin: {estimate / 60:.1f} minutes.", flush=True)
    if estimate >= deadline - time.monotonic():
        raise TimeoutError("Measured engineering throughput did not fit the available budget")
    size = total // shards
    first = protocol["fresh_test_start"]
    with ThreadPoolExecutor(max_workers=shards) as pool:
        jobs = [pool.submit(collect, assets, policy_source, output, seed, size, selection_hash, deadline)
                for seed in range(first, first + total, size)]
        rows = [row for job in jobs for row in job.result()]
    if [row["seed"] for row in rows] != list(range(first, first + total)):
        raise ValueError("Evaluation seeds differ from the frozen fresh cohort")
    result = report(rows, models, receipt, protocol)
    atomic_json(output / "results.json", result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
