#!/usr/bin/env python3
"""Inspect or reproduce only the original natural-rollout GRU training.

Default operation is read-only. Fitting requires --train and a new --output.
This helper never loads calibration or test outcomes and does not train on
paired branches. It deliberately avoids the all-seven-method wrapper.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import numpy as np
import torch
import presentation_detector as detector

PROTOCOL_SHA256 = "3842c97195799b02dac0232ea46089519ca354ca94301ec22110592b38ba687e"
FREEZE_SHA256 = "318099cf3a30fcab4326cb1a7b47e47b0d727e5e04aed2682e0a3eb0b03e7aba"
CHECKPOINTS = {
    11: "eb89d7b0830d17e53a3aa36a2a04af81a7d855c393eaa4b137827ef0f6f6a9de",
    22: "6ab1ba268e2f30410024593fd0f790d6c075ee99cb34bab7ccad288e3e8791ed",
    33: "63acfafffaaa87695487a5b27abeb12ab2f5726e6fdc807d8995b895d2047c9e",
}
ROLES = {"train": (20000, 1024), "selection": (22000, 128)}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def check(run):
    """Authenticate original inputs and exercise finite inference, without fit."""
    protocol = run / "protocol.json"
    freeze_path = run / "frozen_models.json"
    require(sha(protocol) == PROTOCOL_SHA256, "Expected unchanged original natural protocol")
    require(sha(freeze_path) == FREEZE_SHA256, "Original freeze receipt changed")
    cfg = json.loads(protocol.read_text())
    freeze = json.loads(freeze_path.read_text())
    require(freeze["complete"] is True and freeze["test_seen"] is False,
            "Expected completed pre-test model freeze")
    require(cfg["models"]["seeds"] == list(CHECKPOINTS), "Expected all three original seeds")
    expected = {}
    for recorded, digest in freeze["development_inputs_sha256"].items():
        require("/data/" in recorded, "Unexpected data hash path in freeze receipt")
        suffix = recorded.split("/data/", 1)[1]
        if suffix.split("/", 1)[0] in ROLES:
            key = "data/" + suffix
            require(key not in expected, "Duplicate data identity")
            expected[key] = digest
    datasets, actual = {}, {}
    for role, (first, count) in ROLES.items():
        require(cfg["splits"][role] == {"seed": first, "episodes": count},
                "Refusing changed train/selection allocation")
        data = detector.load_split(run, role, cfg)
        require(np.array_equal(data["seeds"], np.arange(first, first + count)),
                "Refusing unallocated, heldout, or reordered episodes")
        require(data["x"].shape == (count, 16, 127) and data["y"].shape == (count,),
                "Unexpected natural-history or label dimensions")
        require(np.isin(data["y"], [0., 1.]).all(), "Nonbinary failure targets")
        require(np.isfinite(data["x"]).all() and np.isfinite(data["delta"]).all(),
                "Nonfinite input or auxiliary target")
        for name, digest in data["hashes"].items():
            key = str(Path(name).resolve().relative_to(run))
            require(key not in actual, "Overlapping train and selection paths")
            actual[key] = digest
        datasets[role] = data
    require(actual == expected, "Training/selection files differ from original freeze")
    norm = detector.normalizers(datasets["train"], cfg["models"]["feature_std_floor"])
    smoke = []
    for seed, digest in CHECKPOINTS.items():
        path = run / "models" / f"action_gru-{seed}.pt"
        require(sha(path) == digest, "Original GRU checkpoint changed")
        model = detector.load_model(path)
        require(model.method == "action_gru", "Unexpected detector type")
        for buffer, value in zip((model.mean, model.scale, model.delta_scale), norm):
            require(np.array_equal(buffer.detach().cpu().numpy(), value),
                    "Training-only normalizers differ from original checkpoint")
        with torch.inference_mode():
            logits, prediction = model(torch.from_numpy(datasets["selection"]["x"][:2, :6]))
        require(logits.shape == (2, 6) and prediction.shape == (2, 6, 23),
                "Unexpected model output dimensions")
        require(bool(torch.isfinite(logits).all() and torch.isfinite(prediction).all()),
                "Nonfinite frozen-model inference")
        smoke.append({"seed": seed, "checkpoint_sha256": digest,
                      "logits_shape": list(logits.shape), "prediction_shape": list(prediction.shape)})
    receipt = {
        "status": "passed", "mode": "read_only_input_and_inference_check",
        "roles_loaded": list(ROLES), "calibration_or_test_outcomes_loaded": False,
        "paired_branch_outcomes_loaded": False, "training_performed": False,
        "protocol_sha256": PROTOCOL_SHA256, "freeze_receipt_sha256": FREEZE_SHA256,
        "input_file_count": len(actual), "input_hashes_relative_to_run": actual,
        "datasets": {role: {"episodes": len(d["y"]), "x_shape": list(d["x"].shape),
                            "first_seed": int(d["seeds"][0]), "last_seed": int(d["seeds"][-1])}
                     for role, d in datasets.items()},
        "frozen_model_smoke": smoke,
        "implementation_sha256": {"helper": sha(__file__),
                                   "presentation_detector.py": sha(detector.__file__)},
        "versions": {"torch": str(torch.__version__), "numpy": np.__version__},
    }
    return cfg, datasets, norm, receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path,
                        default=ROOT / "runs/presentation-detector-2026-10-29")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-only", action="store_true", help="Default: authenticate and smoke-test only")
    mode.add_argument("--train", action="store_true", help="Explicitly fit all three original natural GRUs")
    parser.add_argument("--output", type=Path, help="Required with --train; directory must not exist")
    args = parser.parse_args()
    if args.train != (args.output is not None):
        parser.error("--train requires --output; --output is not accepted in check-only mode")
    run = args.run.resolve()
    output = args.output.resolve() if args.output else None
    if output is not None:
        require(not output.exists(), "Refusing existing output directory")
        require(output != run and run not in output.parents,
                "New output must be outside the immutable input run")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cfg, data, norm, receipt = check(run)
    summary = {k: v for k, v in receipt.items() if k != "input_hashes_relative_to_run"}
    if not args.train:
        print(json.dumps(summary, indent=2, allow_nan=False))
        return
    output.mkdir(parents=True, exist_ok=False)
    receipt.update(mode="natural_gru_reproduction", training_performed=True,
                   original_run=str(run), output=str(output), started_unix=time.time(),
                   status="running", selection_rule=cfg["models"]["selection"])
    write_json(output / "input_receipt.json", receipt)
    fits = []
    for seed in CHECKPOINTS:
        model, metrics = detector.fit("action_gru", seed, data["train"], data["selection"], cfg, norm)
        path = output / f"action_gru-{seed}.pt"
        torch.save({"method": "action_gru", "hidden": cfg["models"]["hidden"],
                    "norm": norm, "state": model.state_dict(),
                    "protocol_sha256": PROTOCOL_SHA256}, path)
        metrics.update(protocol_sha256=PROTOCOL_SHA256, checkpoint_sha256=sha(path))
        write_json(path.with_suffix(".json"), metrics)
        fits.append(metrics)
        print(json.dumps({"seed": seed, "best_epoch": metrics["best_epoch"],
                          "checkpoint": str(path)}), flush=True)
    write_json(output / "completion.json", {
        "status": "complete", "finished_unix": time.time(), "fits": fits,
        "input_receipt_sha256": sha(output / "input_receipt.json"),
        "heldout_outcomes_loaded": False,
        "scope": "Original natural-rollout GRU reproduction; not a paired-supervision H2 experiment",
        "note": "Numerical results can vary across platforms; no byte-identical retrained-weight claim.",
    })


if __name__ == "__main__":
    main()
