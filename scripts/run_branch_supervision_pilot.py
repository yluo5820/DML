#!/usr/bin/env python3
"""Small, fixed-protocol data-allocation experiment on cached Can branches."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

CANDIDATES = ("nominal", "policy_sample", "policy_sample_2")
ARMS = ("natural_only", "one_per_state", "paired_branches")


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def allocation(arm, n, seed):
    """Allocate without inspecting labels; B and C have identical marginals."""
    if n % 3:
        raise ValueError("Training state count must be divisible by three")
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    if arm == "natural_only":
        pairs = [(i, 0) for i in range(n)]
    elif arm == "one_per_state":
        candidates = np.tile(np.arange(3), n // 3)
        rng.shuffle(candidates)
        pairs = list(zip(order, candidates))
    elif arm == "paired_branches":
        pairs = [(i, j) for i in order[:n // 3] for j in range(3)]
    else:
        raise ValueError(arm)
    return np.asarray(sorted(pairs), dtype=int)


def feature(source, row):
    history = np.asarray(source["observation_history"], dtype=np.float32)
    prediction = np.asarray(row["full_prediction"], dtype=np.float32)
    if history.shape != (2, 23) or prediction.shape != (10, 10):
        raise ValueError("Unexpected policy dimensions")
    values = np.concatenate((history.ravel(), prediction[1:9].ravel()))
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite feature")
    return values


def dataset(raw, contexts, seeds):
    rows = raw["branch_records"]
    groups = {}
    for row in rows:
        groups.setdefault(row["source_episode_id"], {})[row["candidate_id"]] = row
    natural = {r["seed"]: r for r in raw["natural"]}
    xs, ys, costs, ordered_rows = [], [], [], []
    for seed in seeds:
        eid = f"episode-{seed:05d}"
        bank = groups[eid]
        if len(bank) != 6:
            raise ValueError("Incomplete six-action source bank")
        source = contexts[eid]["data"]
        if (source["source_episode_id"] != eid or source["source_step"] != 40
                or source["source_seed"] != seed or source["executed_slice"] != [1, 9]):
            raise ValueError("Mismatched pre-action source")
        if bool(bank["nominal"]["success"]) == bool(natural[seed]["failure"]):
            raise ValueError("Nominal continuation differs from natural outcome")
        if not np.array_equal(source["nominal_full_prediction"], bank["nominal"]["full_prediction"]):
            raise ValueError("Source and candidate action differ")
        ordered = [bank[cid] for cid in CANDIDATES]
        xs.append([feature(source, row) for row in ordered])
        ys.append([float(row["success"]) for row in ordered])
        costs.append([int(row["collection_transition_cost"]) for row in ordered])
        ordered_rows.append(ordered)
    return {"x": np.asarray(xs), "y": np.asarray(ys), "cost": np.asarray(costs),
            "rows": ordered_rows, "seeds": list(seeds)}


def auc(labels, scores):
    labels = np.asarray(labels, bool)
    positive, negative = np.asarray(scores)[labels], np.asarray(scores)[~labels]
    if not len(positive) or not len(negative):
        return None
    differences = positive[:, None] - negative[None, :]
    return float(np.mean((differences > 0) + 0.5 * (differences == 0)))


def evaluate(y, scores):
    if y.shape != scores.shape or not np.isfinite(scores).all():
        raise ValueError("Invalid predictions")
    # Candidate order places nominal first, so exact ties retain it.
    choice = scores.argmax(axis=1)
    selected = y[np.arange(len(y)), choice]
    pair_accuracy = []
    for outcome, score in zip(y, scores):
        if outcome.min() == outcome.max():
            continue
        differences = score[outcome == 1][:, None] - score[outcome == 0][None, :]
        pair_accuracy.append(float(np.mean((differences > 0) + .5 * (differences == 0))))
    return {"failure_AUROC": auc(1 - y[:, 0], -scores[:, 0]),
            "selection_success": float(selected.mean()),
            "informative_pair_accuracy": float(np.mean(pair_accuracy)) if pair_accuracy else None,
            "rescued_nominal_failures": int(np.sum((y[:, 0] == 0) & (selected == 1))),
            "lost_nominal_successes": int(np.sum((y[:, 0] == 1) & (selected == 0))),
            "choice_indices": choice.tolist(), "episode_success": selected.tolist()}


def bootstrap(delta, protocol):
    rng = np.random.default_rng(protocol["bootstrap_seed"])
    indices = rng.integers(0, len(delta), (protocol["bootstrap_repetitions"], len(delta)))
    values = np.asarray(delta)[indices].mean(axis=1)
    return {"difference": float(np.mean(delta)),
            "episode_bootstrap_95pct": np.quantile(values, [.025, .975]).tolist(),
            "scope": "Episode uncertainty conditional on these fits and allocations; exploratory, not a fresh-test confirmation"}


def fit_model(train, pairs, seed, protocol):
    torch.manual_seed(seed)
    x = train["x"][pairs[:, 0], pairs[:, 1]]
    y = train["y"][pairs[:, 0], pairs[:, 1]]
    mean = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0), .01)
    xt = torch.tensor((x - mean) / scale, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.float32)
    sizes = [x.shape[-1], *protocol["network_hidden"], 1]
    layers = []
    for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
        layers.append(torch.nn.Linear(a, b))
        if i < len(sizes) - 2:
            layers.append(torch.nn.ReLU())
    model = torch.nn.Sequential(*layers)
    optimizer = torch.optim.AdamW(model.parameters(), lr=protocol["learning_rate"],
                                 weight_decay=protocol["weight_decay"])
    generator = torch.Generator().manual_seed(seed + 10000)
    model.train()
    for _ in range(protocol["updates"]):
        index = torch.randint(len(x), (protocol["batch_size"],), generator=generator)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(model(xt[index]).squeeze(-1), yt[index])
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite training loss")
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    model.eval()
    checkpoint = {"model": model.state_dict(), "mean": mean, "scale": scale,
                  "protocol": protocol, "pairs": pairs, "initialization_seed": seed}
    return model, checkpoint


def fit_predict(train, validation, test, pairs, seed, protocol):
    model, checkpoint = fit_model(train, pairs, seed, protocol)
    mean, scale = checkpoint["mean"], checkpoint["scale"]
    with torch.inference_mode():
        predictions = [model(torch.tensor((data["x"] - mean) / scale)).squeeze(-1).numpy()
                       for data in (validation, test)]
    return predictions, checkpoint


def aggregate(fits, split):
    metrics = [fit[split] for fit in fits]
    result = {key: float(np.mean([m[key] for m in metrics]))
              for key in ("failure_AUROC", "selection_success", "informative_pair_accuracy",
                          "rescued_nominal_failures", "lost_nominal_successes")}
    result["success_by_fit"] = [m["selection_success"] for m in metrics]
    result["episode_success"] = np.mean([m["episode_success"] for m in metrics], axis=0).tolist()
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", default="configs/branch_supervision_pilot.json")
    parser.add_argument("--scores", default="runs/ice-cached-scores")
    parser.add_argument("--contexts", default="runs/ice-cached-contexts/source_contexts.json")
    parser.add_argument("--output", default="reports/branch-supervision-pilot-2026-10-28")
    parser.add_argument("--checkpoints", default="runs/branch-supervision-pilot-2026-10-28")
    args = parser.parse_args()
    protocol = read(args.protocol)
    if tuple(protocol["candidate_ids"]) != CANDIDATES or tuple(protocol["arms"]) != ARMS:
        raise ValueError("Changed experiment interface")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "result.json").exists():
        raise ValueError("Completed result already exists; do not overwrite an experiment")
    protocol_hash = digest(args.protocol)
    paths = [Path(args.scores) / f"{split}-scores-{b}" / "raw_scores.json"
             for split in ("validation", "test") for b in (600, 3000, 10000)]
    for path in paths:
        # Original held-out test receipts were saved before this follow-up.
        if path.parent.name.startswith("test-"):
            receipt = read(Path("reports/ice-first-experiment-2026-10-19/cluster-results/comparison") / path.parent.name / "receipt.json")
            if digest(path) != receipt["outputs"]["raw_scores.json"]:
                raise ValueError("Cached test scores fail original receipt hash")
    input_hashes = {str(p): digest(p) for p in [*paths, Path(args.contexts)]}
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    (output / "inputs.json").write_text(json.dumps({"protocol_sha256": protocol_hash,
        "script_sha256": digest(__file__), "files": input_hashes}, indent=2) + "\n")
    contexts = read(args.contexts)
    cached_validation = read(paths[0])
    cached_test = read(paths[3])
    ranges = {key: list(range(bounds[0], bounds[1] + 1)) for key, bounds in protocol.items()
              if key in ("fit_seeds", "selection_seeds", "evaluation_seeds")}
    if any(set(ranges[a]) & set(ranges[b]) for a, b in
           (("fit_seeds", "selection_seeds"), ("fit_seeds", "evaluation_seeds"), ("selection_seeds", "evaluation_seeds"))):
        raise ValueError("Episode leakage")
    train = dataset(cached_validation, contexts["validation"], ranges["fit_seeds"])
    validation = dataset(cached_validation, contexts["validation"], ranges["selection_seeds"])
    test = dataset(cached_test, contexts["test"], ranges["evaluation_seeds"])
    if len(train["y"]) != protocol["labels_per_fit"]:
        raise ValueError("Unexpected fitting budget")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    checkpoints = Path(args.checkpoints)
    checkpoints.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    all_fits, summaries = {}, {}
    for arm in ARMS:
        fits = []
        for data_seed in protocol["allocation_seeds"]:
            pairs = allocation(arm, len(train["y"]), data_seed)
            for seed in protocol["initialization_seeds"]:
                predictions, checkpoint = fit_predict(train, validation, test, pairs, seed, protocol)
                name = f"{arm}-allocation{data_seed}-init{seed}"
                torch.save(checkpoint, checkpoints / f"{name}.pt")
                fit = {"allocation_seed": data_seed, "initialization_seed": seed,
                       "label_count": len(pairs), "labeled_source_states": len(set(pairs[:, 0])),
                       "continuation_transitions": int(train["cost"][pairs[:, 0], pairs[:, 1]].sum()),
                       "allocated_rows": [[train["seeds"][i], CANDIDATES[j]] for i, j in pairs],
                       "validation": evaluate(validation["y"], predictions[0]),
                       "_test_scores": predictions[1]}
                fits.append(fit)
                print(name + " complete", flush=True)
        all_fits[arm] = fits
        summaries[arm] = {"validation": aggregate(fits, "validation")}
    by_monitoring = max(ARMS, key=lambda arm: summaries[arm]["validation"]["failure_AUROC"])
    by_utility = max(ARMS, key=lambda arm: summaries[arm]["validation"]["selection_success"])
    (output / "selection.json").write_text(json.dumps({"protocol_sha256": protocol_hash,
        "by_monitoring": by_monitoring, "by_utility": by_utility,
        "validation_summaries": summaries}, indent=2) + "\n")
    for arm in ARMS:
        for fit in all_fits[arm]:
            fit["test"] = evaluate(test["y"], fit.pop("_test_scores"))
        summaries[arm]["test"] = aggregate(all_fits[arm], "test")
    comparisons = {}
    for label, a, b in (("paired_minus_one_per_state", "paired_branches", "one_per_state"),
                         ("paired_minus_natural", "paired_branches", "natural_only"),
                         ("utility_minus_monitoring", by_utility, by_monitoring)):
        delta = np.asarray(summaries[a]["test"]["episode_success"]) - summaries[b]["test"]["episode_success"]
        comparisons[label] = bootstrap(delta, protocol)
    baselines = {"nominal": float(test["y"][:, 0].mean()), "random_expected": float(test["y"].mean()),
                 "hindsight": float(test["y"].max(axis=1).mean()),
                 "recoverable_nominal_failures": int(np.sum((test["y"][:, 0] == 0) & (test["y"].max(axis=1) == 1))),
                 "mixed_outcome_states": int(np.sum(test["y"].min(axis=1) != test["y"].max(axis=1)))}
    for budget in (600, 3000, 10000):
        data = dataset(read(Path(args.scores) / f"test-scores-{budget}" / "raw_scores.json"), contexts["test"], ranges["evaluation_seeds"])
        if not np.array_equal(data["x"], test["x"]) or not np.array_equal(data["y"], test["y"]):
            raise ValueError("Budget cohorts differ")
        names = [f"RND_{s}" for s in (11, 22, 33)] + (["diffusion_loss"] if budget == 600 else [])
        for name in names:
            scores = np.asarray([[row["scores"][name] for row in bank] for bank in data["rows"]])
            baselines[f"{name}-{budget}" if name.startswith("RND") else name] = evaluate(test["y"], scores)
    result = {"status": "complete", "evidence_kind": protocol["evidence_kind"],
              "protocol_sha256": protocol_hash, "elapsed_seconds": time.perf_counter() - started,
              "torch_version": torch.__version__, "numpy_version": np.__version__, "device": "cpu",
              "fit_episodes": train["seeds"], "selection_episodes": validation["seeds"],
              "test_episodes": test["seeds"], "summaries": summaries, "comparisons": comparisons,
              "selected_by_monitoring": by_monitoring, "selected_by_utility": by_utility,
              "policy_only_baselines": baselines, "fits": all_fits, "limitations": protocol["limitations"]}
    (output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"summaries": {arm: {split: {k: v for k, v in metrics.items() if k not in ("episode_success", "success_by_fit")}
        for split, metrics in splits.items()} for arm, splits in summaries.items()}, "comparisons": comparisons,
        "selected_by_monitoring": by_monitoring, "selected_by_utility": by_utility,
        "elapsed_seconds": result["elapsed_seconds"]}, indent=2))


if __name__ == "__main__":
    main()
