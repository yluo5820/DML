#!/usr/bin/env python3
"""Evaluate locked critics on the entire fresh cohort, with no fitting or tuning."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

import advantage_critic
from advantage_critic import (choose_actions, conservative_advantages, decision_metrics, file_sha256,
                              load_ensemble, predict_ensemble, ungated_actions, validation_diagnostics)
from dml_pilot.engine import atomic_json
from prepare_constructive_data import CANDIDATES, allocations, audit_cohort, read, record_file, require


def verify_models(protocol_path, folder):
    """This must finish before reading any fresh outcome."""
    protocol_path, folder = Path(protocol_path), Path(folder)
    protocol = read(protocol_path)
    roles = allocations(protocol)
    summary, selection = read(folder / "fit_summary.json"), read(folder / "selection.json")
    require(summary["status"] == "complete" and selection["status"] == "locked", "Models or gates are incomplete")
    selection_hash = file_sha256(folder / "selection.json")
    require(summary["selection_sha256"] == selection_hash, "Gate receipt hash differs from completed fit")
    require(summary["input_hashes"] == selection["input_hashes"], "Gate and model input hashes differ")
    hashes = summary["input_hashes"]
    require(hashes["protocol"] == file_sha256(protocol_path), "Protocol changed after fitting")
    require(len(hashes["data_npz"]) == 64, "Missing training data identity")
    require(hashes["critic_script"] == file_sha256(advantage_critic.__file__), "Critic implementation changed after fitting")
    require(hashes["trainer_script"] == file_sha256(Path(__file__).with_name("train_advantage_critic.py")), "Training implementation changed after fitting")
    require(summary["model"] == protocol["model"], "Fit configuration differs from frozen protocol")
    require(summary["train_seeds"] == roles["train"] and summary["validation_seeds"] == roles["validation"], "Fit seeds differ from declared NPZ allocation")
    require(selection["validation_seeds"] == roles["validation"] and selection["ensemble_members_are_seeds"] == protocol["model"]["seeds"], "Gate allocation differs from fitted allocation")
    require(summary["train_states"] == len(roles["train"]) and summary["validation_states"] == len(roles["validation"]), "Fit allocation count mismatch")
    files = {}
    for path in (protocol_path, folder / "fit_summary.json", folder / "selection.json",
                 Path(__file__), Path(__file__).with_name("prepare_constructive_data.py"),
                 Path(advantage_critic.__file__), Path(__file__).with_name("train_advantage_critic.py")):
        record_file(path, files)
    models = {}
    for method in ("bce", "pairwise"):
        gate = selection[method]
        require(gate["threshold"] in protocol["model"]["gate_thresholds"]
                and gate["penalty"] == protocol["model"]["gate_penalty"], "Unregistered gate configuration")
        models[method] = load_ensemble(folder, method)
        require(len(models[method]) == len(protocol["model"]["seeds"]), "Ensemble size mismatch")
        for item in summary["methods"][method]["checkpoints"]:
            record_file(folder / item["path"], files)
    return models, selection, {"status": "passed", "selection_sha256": selection_hash,
                               "data_sha256": hashes["data_npz"], "protocol_sha256": hashes["protocol"],
                               "train_seeds": roles["train"], "validation_seeds": roles["validation"], "files": files}


def score_diffusion(rows, protocol):
    from dml_pilot.baseline_scores import diffusion_loss_samples
    from dml_pilot.diffusion_backend import load_policy
    config = protocol["collection"]
    policy, _ = load_policy(config["checkpoint"], config["upstream"], device="cpu")
    draws = protocol["execution"]["diffusion_score_draws"]
    # This exactly preserves the existing Can baseline's complete timestep sweep.
    require(draws == 100 and policy.noise_scheduler.config.num_train_timesteps == 100,
            "Frozen diffusion scoring requires the existing 100-timestep schedule")
    risks = []
    started = time.perf_counter()
    for i, row in enumerate(rows):
        generator = torch.Generator(device="cpu").manual_seed(protocol["execution"]["diffusion_score_seed"] + row["seed"])
        noise = torch.randn((draws, 10, 10), generator=generator)
        values = diffusion_loss_samples(policy, row["source"]["observation_history"], row["full"], noise, torch.arange(100)).mean(axis=1)
        require(values.shape == (3,) and np.isfinite(values).all(), "Invalid diffusion scores")
        risks.append(values)
        print(json.dumps({"stage": "diffusion_scoring", "completed": i + 1, "total": len(rows)}), flush=True)
    return np.asarray(risks), {"seconds": time.perf_counter() - started, "draws_per_state": draws,
                              "noise_seed": "protocol.execution.diffusion_score_seed + source_seed",
                              "timesteps": list(range(100)), "common_noise_across_candidates": True,
                              "action_slots": "All 10 predicted slots, preserving the existing diffusion-loss baseline"}


def ranking_metrics(scores, y):
    diagnostics = validation_diagnostics(np.asarray(scores)[None], y)
    return {key: diagnostics[key] for key in ("natural_failure_AUROC", "informative_states", "informative_pair_accuracy")}


def summarize_predictions(y, logits, diffusion_risks, selection, *, bootstrap_repetitions=2000, bootstrap_seed=20261028):
    """All comparisons share the same source-episode bootstrap resamples."""
    y = np.asarray(y, dtype=float)
    require(y.ndim == 2 and y.shape[1] == 3 and np.isin(y, (0, 1)).all(), "Invalid evaluation outcomes")
    n = len(y)
    require(n > 0 and np.asarray(diffusion_risks).shape == y.shape and np.isfinite(diffusion_risks).all(), "Invalid diffusion risk shape")
    actions = {"nominal": np.zeros(n, dtype=int), "hindsight_observed": y.argmax(axis=1),
               "diffusion_loss": (-np.asarray(diffusion_risks)).argmax(axis=1)}
    diagnostics = {"diffusion_loss": ranking_metrics(-np.asarray(diffusion_risks), y)}
    for method in ("bce", "pairwise"):
        require(np.asarray(logits[method]).shape[1:] == y.shape, "Critic predictions do not match outcomes")
        actions[method + "_ungated"] = ungated_actions(logits[method])
        gate = selection[method]
        actions[method + "_gated"] = choose_actions(logits[method], gate["threshold"], gate["penalty"])
        for suffix in ("_gated", "_ungated"):
            diagnostics[method + suffix] = ranking_metrics(np.asarray(logits[method]).mean(axis=0), y)
    methods = {}
    for name, choice in actions.items():
        metrics = decision_metrics(y, choice)
        methods[name] = {**metrics, "replacement_rate": metrics["interventions"] / n, **diagnostics.get(name, {})}
    random_success = y.mean(axis=1)
    methods["uniform_random_expected"] = {"states": n, "success_rate": float(random_success.mean()),
        "expected_successes": float(random_success.sum()), "replacement_rate": 2 / 3,
        "expected_rescued_nominal_failures": float(((1 - y[:, 0]) * random_success).sum()),
        "expected_lost_nominal_successes": float((y[:, 0] * (1 - random_success)).sum()),
        "episode_success": random_success.tolist(), "interpretation": "Exact mean over the three recorded outcomes; no extra sampling noise"}
    require(bootstrap_repetitions == 2000, "Frozen evaluation uses 2000 bootstrap repetitions")
    resamples = np.random.default_rng(bootstrap_seed).integers(0, n, size=(bootstrap_repetitions, n))
    comparisons = {}
    for name, method in methods.items():
        if name == "hindsight_observed":
            continue
        comparisons[name] = {}
        for reference in ("nominal", "uniform_random_expected", "diffusion_loss", "bce_gated"):
            if reference == name:
                continue
            delta = np.asarray(method["episode_success"]) - np.asarray(methods[reference]["episode_success"])
            interval = np.quantile(delta[resamples].mean(axis=1), [.025, .975])
            comparisons[name][reference] = {"difference": float(delta.mean()), "episode_bootstrap_95pct": interval.tolist()}
    return {"states": n, "candidate_ids": list(CANDIDATES), "methods": methods, "paired_comparisons": comparisons,
            "nominal_failures": int((1 - y[:, 0]).sum()),
            "recoverable_nominal_failures": int(((y[:, 0] == 0) & (y[:, 1:].max(axis=1) == 1)).sum()),
            "mixed_outcome_states": int((y.min(axis=1) != y.max(axis=1)).sum()),
            "bootstrap": {"repetitions": bootstrap_repetitions, "seed": bootstrap_seed, "cluster": "source_episode",
                          "scope": "Paired percentile intervals over all allocated source episodes, conditional on these fixed fits and realized continuations; no training uncertainty"},
            "ranking_diagnostic_scope": "Raw ensemble mean-logit ranking; the same diagnostic is shown for gated and ungated decisions"}


def write_readme(output, result):
    n = result["states"]
    lines = ["# Constructive critic: fresh-cohort result", "",
             f"All {n} allocated source episodes are included. Gates and model weights were locked before fresh collection.", "",
             "| Method | Success | Replacement | Rescued / lost | Gain vs nominal (95% paired interval) |",
             "|---|---:|---:|---:|---:|"]
    for name in ("nominal", "uniform_random_expected", "diffusion_loss", "bce_ungated", "bce_gated", "pairwise_ungated", "pairwise_gated", "hindsight_observed"):
        m = result["methods"][name]
        expected = name == "uniform_random_expected"
        rescue = m.get("rescued_nominal_failures", m.get("expected_rescued_nominal_failures"))
        lost = m.get("lost_nominal_successes", m.get("expected_lost_nominal_successes"))
        comparison = result["paired_comparisons"].get(name, {}).get("nominal")
        difference = "—"
        if comparison:
            low, high = comparison["episode_bootstrap_95pct"]
            difference = f"{100 * comparison['difference']:+.1f} pp [{100 * low:+.1f}, {100 * high:+.1f}]"
        label = name + (" (expected)" if expected else "")
        lines.append(f"| {label} | {100 * m['success_rate']:.1f}% | {100 * m['replacement_rate']:.1f}% | {rescue:g} / {lost:g} | {difference} |")
    lines.extend(["", "Primary comparison: gated pairwise critic versus nominal. Comparisons versus random choice, diffusion loss and matched BCE, plus ranking diagnostics, are in `result.json`.", "",
        f"There are {result['nominal_failures']} nominal failures, {result['recoverable_nominal_failures']} with a successful alternative, and {result['mixed_outcome_states']} mixed-outcome candidate banks.", "",
        "Uniform random is the exact expected result under the observed three-candidate bank. Hindsight uses outcome labels and is an opportunity bound, not an executable method.", "",
        "Intervals describe uncertainty across source episodes for these fixed fits and single realized candidate continuations. Ensemble spread is a heuristic penalty, not calibrated confidence. The experiment tests a constructive prototype on one policy/task/condition; it does not establish algorithmic originality, equal-cost data efficiency or transfer to unseen candidate families.", ""])
    (output / "README.md").write_text("\n".join(lines))


def evaluate(protocol_path, cohort, models_path, output):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    protocol_path, output = Path(protocol_path), Path(output)
    protocol = read(protocol_path)
    require(not output.exists() or not any(output.iterdir()), "Evaluation output is not empty")
    models, selection, model_audit = verify_models(protocol_path, models_path)
    # Model/gate verification deliberately precedes any fresh-cohort read.
    output.mkdir(parents=True, exist_ok=True)
    atomic_json(output / "frozen_inputs.json", model_audit)
    seeds = allocations(protocol)["test"]
    rows, cohort_audit, manifest = audit_cohort(cohort, protocol, seeds, "test", selection_hash=model_audit["selection_sha256"])
    atomic_json(output / "cohort_audit.json", cohort_audit)
    x = np.asarray([r["x"] for r in rows], dtype=np.float32)
    y = np.asarray([r["y"] for r in rows], dtype=np.float32)
    logits = {name: predict_ensemble(ensemble, x) for name, ensemble in models.items()}
    diffusion_risks, timing = score_diffusion(rows, protocol)
    result = summarize_predictions(y, logits, diffusion_risks, selection,
                                   bootstrap_repetitions=protocol["collection"]["bootstrap_repetitions"],
                                   bootstrap_seed=protocol["execution"]["bootstrap_seed"])
    result.update(status="complete", seeds=seeds, selection_sha256=model_audit["selection_sha256"],
                  protocol_sha256=file_sha256(protocol_path), diffusion_scoring=timing,
                  locked_gates={name: {k: selection[name][k] for k in ("threshold", "penalty")} for name in models},
                  limitations=protocol["limitations"])
    np.savez_compressed(output / "raw_predictions.npz", x=x, y=y, seeds=np.asarray(seeds),
                        bce_logits=logits["bce"], pairwise_logits=logits["pairwise"], diffusion_risks=diffusion_risks)
    raw = {"candidate_ids": list(CANDIDATES), "seeds": seeds, "outcomes": y.tolist(),
           "raw_logits": {k: v.tolist() for k, v in logits.items()}, "diffusion_risks": diffusion_risks.tolist(),
           "conservative_advantages": {k: conservative_advantages(v, selection[k]["penalty"]).tolist() for k, v in logits.items()},
           "choices": {k: v["choices"] for k, v in result["methods"].items() if "choices" in v}}
    atomic_json(output / "raw_predictions.json", raw)
    atomic_json(output / "result.json", result)
    atomic_json(output / "input_manifest.json", {"model_audit": model_audit, "cohort_audit": cohort_audit,
                                                "collection_manifest": manifest, "protocol": protocol})
    write_readme(output, result)
    atomic_json(output / "output_manifest.json", {"status": "complete", "files": {p.name: file_sha256(p) for p in sorted(output.iterdir()) if p.is_file()}})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("protocol", "cohort", "models", "output"):
        parser.add_argument("--" + name, required=True)
    args = parser.parse_args()
    result = evaluate(args.protocol, args.cohort, args.models, args.output)
    print(json.dumps({"status": result["status"], "states": result["states"], "output": args.output}))


if __name__ == "__main__":
    main()
