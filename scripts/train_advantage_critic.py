#!/usr/bin/env python3
"""Fit and validation-select two matched critics; accepts no final-test arrays."""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from advantage_critic import (ActionCritic, METHODS, file_sha256, pairwise_loss,
    pointwise_loss, predict_ensemble, select_gate, validate_features,
    validate_outcomes, validate_threshold)


MODEL_KEYS = ("hidden", "seeds", "updates", "batch_states", "lr", "weight_decay",
              "pair_weight", "gate_penalty", "gate_thresholds", "std_floor")


def atomic_json(path, data):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def read_model_config(protocol):
    source = protocol.get("model", protocol)
    missing = set(MODEL_KEYS) - set(source)
    if missing:
        raise ValueError(f"Missing model keys: {sorted(missing)}")
    model = {key: source[key] for key in MODEL_KEYS}
    if (not isinstance(model["hidden"], list) or not model["hidden"]
            or any(type(width) is not int or width < 1 for width in model["hidden"])):
        raise ValueError("Hidden widths must be positive integers")
    if (not isinstance(model["seeds"], list) or len(model["seeds"]) != 3
            or len(set(model["seeds"])) != 3
            or any(type(seed) is not int or seed < 0 for seed in model["seeds"])):
        raise ValueError("Expected three distinct nonnegative initialization seeds")
    for key in ("updates", "batch_states"):
        if type(model[key]) is not int or model[key] < 1:
            raise ValueError(f"Invalid {key}")
    for key in ("lr", "weight_decay", "pair_weight", "gate_penalty", "std_floor"):
        value = model[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
            raise ValueError(f"Invalid {key}")
        if value < 0 or (key in ("lr", "std_floor") and value == 0):
            raise ValueError(f"Invalid {key}")
    model["gate_thresholds"] = [validate_threshold(t) for t in model["gate_thresholds"]]
    if "never" not in model["gate_thresholds"] or len(set(model["gate_thresholds"])) != len(model["gate_thresholds"]):
        raise ValueError("Gate grid must be unique and include never")
    return model


def load_data(path):
    required = {"train_x", "train_y", "validation_x", "validation_y", "train_seeds", "validation_seeds"}
    with np.load(path, allow_pickle=False) as source:
        if not required.issubset(source.files):
            raise ValueError("Input NPZ lacks required training/validation fields")
        if any(key.startswith("test") for key in source.files):
            raise ValueError("Training input must not contain final-test arrays")
        result = {key: np.asarray(source[key]).copy() for key in required}
    for split in ("train", "validation"):
        x = validate_features(result[f"{split}_x"], candidates=3)
        y = validate_outcomes(result[f"{split}_y"], x.shape[:2])
        seeds = result[f"{split}_seeds"]
        if (seeds.shape != (len(x),) or not np.issubdtype(seeds.dtype, np.integer)
                or len(np.unique(seeds)) != len(seeds)):
            raise ValueError("Source episodes must have unique integer seeds")
        result.update({f"{split}_x": x, f"{split}_y": y})
    if set(result["train_seeds"]) & set(result["validation_seeds"]):
        raise ValueError("Training and validation source episodes overlap")
    return result


def fit_one(x, y, mean, scale, method, seed, config):
    torch.manual_seed(seed)
    model = ActionCritic(config["hidden"], mean, scale)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    generator = torch.Generator().manual_seed(seed + 10000)
    inputs, targets = torch.from_numpy(x), torch.from_numpy(y)
    weight = config["pair_weight"] if method == "pairwise" else 0.0
    model.train()
    started = time.perf_counter()
    for _ in range(config["updates"]):
        indices = torch.randint(len(x), (config["batch_states"],), generator=generator)
        logits = model(inputs[indices])
        bce = pointwise_loss(logits, targets[indices])
        ranking = pairwise_loss(logits, targets[indices])
        loss = bce + weight * ranking
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite training objective")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    model.eval()
    with torch.inference_mode():
        all_logits = model(inputs)
        final_bce = float(pointwise_loss(all_logits, targets))
        final_pair = float(pairwise_loss(all_logits, targets))
    return model, {"seed": seed, "updates": config["updates"], "seconds": time.perf_counter() - started,
                   "train_BCE": final_bce, "train_pairwise": final_pair,
                   "train_objective": final_bce + weight * final_pair, "pair_weight": weight}


def train(data_path, protocol_path, output):
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError("Refusing nonempty output directory; choose a new experiment output")
    protocol = json.loads(Path(protocol_path).read_text())
    config = read_model_config(protocol)
    data = load_data(data_path)
    x, y = data["train_x"], data["train_y"]
    mean = x.mean(axis=(0, 1), dtype=np.float64).astype(np.float32)
    scale = np.maximum(x.std(axis=(0, 1), dtype=np.float64), config["std_floor"]).astype(np.float32)
    input_hashes = {"data_npz": file_sha256(data_path), "protocol": file_sha256(protocol_path),
                    "trainer_script": file_sha256(__file__),
                    "critic_script": file_sha256(Path(__file__).with_name("advantage_critic.py"))}
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    started = time.perf_counter()
    atomic_json(output / "run_identity.json", {"input_hashes": input_hashes, "model": config,
        "device": "cpu", "torch": str(torch.__version__), "numpy": np.__version__,
        "train_seeds": data["train_seeds"].tolist(), "validation_seeds": data["validation_seeds"].tolist()})
    methods, selections = {}, {}
    for method in METHODS:
        models, fits, checkpoints = [], [], []
        for seed in config["seeds"]:
            model, metrics = fit_one(x, y, mean, scale, method, seed, config)
            name = f"{method}-seed{seed}.pt"
            temporary = output / (name + ".tmp")
            torch.save({"method": method, "seed": seed, "hidden": config["hidden"],
                        "input_hashes": input_hashes, "state_dict": model.state_dict()}, temporary)
            temporary.replace(output / name)
            checkpoints.append({"seed": seed, "path": name, "sha256": file_sha256(output / name)})
            fits.append(metrics)
            models.append(model)
            print(f"{method} seed {seed} complete", flush=True)
        validation_scores = predict_ensemble(models, data["validation_x"])
        selected = select_gate(validation_scores, data["validation_y"], config["gate_thresholds"], config["gate_penalty"])
        selections[method] = selected
        methods[method] = {"fits": fits, "checkpoints": checkpoints,
                           "parameter_count_per_member": sum(p.numel() for p in models[0].parameters())}
    selection = {"status": "locked", "selection_data": "validation only; no final-test arrays accepted",
                 "input_hashes": input_hashes, "validation_seeds": data["validation_seeds"].tolist(),
                 "threshold_units": "Raw logit advantage over nominal; population standard deviation across members",
                 "ensemble_members_are_seeds": config["seeds"], **selections}
    atomic_json(output / "selection.json", selection)
    summary = {"status": "complete", "input_hashes": input_hashes, "model": config,
               "device": "cpu", "torch": str(torch.__version__), "numpy": np.__version__,
               "deterministic_algorithms": True, "torch_threads": 1,
               "train_states": len(x), "train_outcome_labels": int(y.size),
               "train_mixed_states": int(np.sum(y.min(axis=1) != y.max(axis=1))),
               "validation_states": len(data["validation_x"]),
               "train_seeds": data["train_seeds"].tolist(), "validation_seeds": data["validation_seeds"].tolist(),
               "normalizer": "Shared across methods and seeds; fitted on training inputs only",
               "sampling": "Uniform source-state minibatches with replacement; all three candidates kept; no label stratification",
               "methods": methods, "selection_sha256": file_sha256(output / "selection.json"),
               "elapsed_seconds": time.perf_counter() - started,
               "limitations": ["Ensemble spread is heuristic, not calibrated confidence.",
                               "Pairwise objective uses realized binary branch outcomes, not repeated success-probability estimates."]}
    atomic_json(output / "fit_summary.json", summary)
    print(json.dumps({"status": "complete", "elapsed_seconds": summary["elapsed_seconds"],
                      "selected_thresholds": {method: row["threshold"] for method, row in selections.items()}}, indent=2), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    train(args.data, args.protocol, args.output)


if __name__ == "__main__":
    main()
