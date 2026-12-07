"""Evaluate the frozen Can geometry selectors on seen and held-out action banks."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

import geometry_fresh as geometry
import run_mechanism_pilot as base
from dml_pilot.diffusion_backend import to_sim_actions
from dml_pilot.engine import compare_replays
from dml_pilot.mechanism_actions import geometric_probe

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/h3_held_out_bend_2026-12-06.json"
FAMILIES = {"seen": (0, 1, 2, 3, 4), "held_out": (0, 5, 6, 7, 8)}
ARMS = ("absolute", "object_centered")


def banks(full, limit):
    seen = np.stack([row["full_prediction"] for row in geometric_probe(full, "x", np.full(3, limit))])
    bend = np.sin(2 * np.pi * np.linspace(0, 1, 8))
    bend[[0, -1]] = 0
    envelope = np.sin(np.pi * np.arange(1, 9) / 9) ** 2
    bend *= np.linalg.norm(envelope) / np.linalg.norm(bend)
    held = np.repeat(full[None], 5, axis=0)
    held[:, 1:9, 0] += np.array([0, -1, -.5, .5, 1])[:, None] * limit * bend
    np.testing.assert_array_equal(held[:, [0, 1, 8, 9]], np.repeat(full[None, [0, 1, 8, 9]], 5, axis=0))
    np.testing.assert_array_equal(held[:, :, 1:], np.repeat(full[None, :, 1:], 5, axis=0))
    if np.max(np.abs(held[:, :, 0] - full[:, 0])) > limit:
        raise ValueError("Held-out command exceeded the displacement limit")
    return {"seen": seen, "held_out": held}


def bank_scores(history, candidate_banks, model_paths):
    result = {}
    for family, bank in candidate_banks.items():
        features = np.repeat(history[None], 5, axis=0)
        features[:, -1, 46:126] = bank[:, 1:9].reshape(5, 80)
        result[family] = geometry.scores(model_paths, features)
    return result


def trajectory(folder, name):
    record = base.existing_run(folder, name)
    with np.load(folder / record["trace_file"], allow_pickle=False) as data:
        return {**record, **dict(data)}


def collect_episode(backend, folder, seed, cfg, model_paths, audit_order):
    folder.mkdir(exist_ok=True)
    snapshot, source = base.source_state(backend, cfg, seed, folder)
    if not source["eligible"]:
        if not backend._raw._check_success():
            _, _, early = base.advance_source(backend, cfg)
            assert early and backend._raw._check_success(), "Unexpected early failure"
        return {"seed": seed, "early_success": True}

    with np.load(folder / "source_inputs.npz", allow_pickle=False) as data:
        candidate_banks = banks(data["full"], cfg["translation_limit_m"])
        scores = bank_scores(data["x"], candidate_banks, model_paths)
    commands = np.stack([to_sim_actions(chunk[1:9]) for chunk in
                         np.concatenate([candidate_banks["seen"], candidate_banks["held_out"][1:]])])
    assert len({command.tobytes() for command in commands}) == 9
    choice_path = folder / "choices.json"
    payload = {"scores": scores, "source_receipt_sha256": base.sha(folder / "source.json"),
               "sha256_by_candidate": [hashlib.sha256(command.tobytes()).hexdigest() for command in commands]}
    if choice_path.exists():
        choices = base.read(choice_path)
        assert choices["payload"] == payload, "Previously frozen choices differ"
    else:
        assert not list(folder.glob("attempt-*.json")), "Rollout attempt predates frozen choices"
        choices = {"payload": payload, "locked_unix": time.time()}
        base.atomic_json(choice_path, choices)

    outcomes, elapsed, hashes = [], [], {}
    for slot, command in enumerate(commands):
        outcomes.append([])
        for stream in cfg["evaluation_streams"]:
            name = f"branch-{stream}-{slot}"
            record = base.run_once(backend, snapshot, cfg, seed, command, folder, name, stream)
            assert record["stream"] == stream and record["maximum_controller_position_error"] <= 1e-12
            for query in record["queries"]:
                assert query["seed"] == base.seed_for(cfg, "policy-torch", seed, stream, query["step"])
            with np.load(folder / record["trace_file"], allow_pickle=False) as data:
                n = min(8, record["elapsed_steps"])
                np.testing.assert_array_equal(data["actions"][:n], command[:n])
            outcomes[slot].append(int(record["success"]))
            elapsed.append(record["seconds"])
            hashes[f"{name}.json"] = base.sha(folder / f"{name}.json")
            hashes[record["trace_file"]] = record["trace_sha256"]

    if audit_order:
        stream = cfg["evaluation_streams"][0]
        for slot in (8, 0):
            name = f"reverse-{stream}-{slot}"
            base.run_once(backend, snapshot, cfg, seed, commands[slot], folder, name, stream)
            original = trajectory(folder, f"branch-{stream}-{slot}")
            replay = trajectory(folder, name)
            assert compare_replays(original, replay, 0.)["passed"], f"Replay mismatch seed {seed} slot {slot}"
            hashes[f"{name}.json"] = base.sha(folder / f"{name}.json")
            hashes[replay["trace_file"]] = replay["trace_sha256"]
    for attempt in folder.glob("attempt-*.json"):
        # The collector replaces the start record on completion, retaining its timestamp in the filename.
        started_ns = int(attempt.stem.rsplit("-", 1)[-1])
        assert started_ns >= round(choices["locked_unix"] * 1e9), "Execution predates choice freeze"
    return {"seed": seed, "early_success": False, "outcomes": outcomes,
            "choices_sha256": base.sha(choice_path), "order_audit_passed": audit_order,
            "continuation_seconds": sum(elapsed), "files": hashes}


def load_verified(folder):
    row = base.read(folder / "complete.json")
    if not row["early_success"]:
        assert base.sha(folder / "choices.json") == row["choices_sha256"]
        for name, digest in row["files"].items():
            assert base.sha(folder / name) == digest, f"Saved rollout changed at {folder / name}"
    return row


def worker(output, start):
    cfg = base.read(output / "run.json")["protocol"]
    shard = output / f"shard-{start}"
    shard.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    model_paths = {arm: [Path(cfg["model_bundle"]) / f"{arm}-{seed}.pt" for seed in geometry.SEEDS] for arm in ARMS}
    size = cfg["test_count"] // cfg["workers"]
    seeds = range(start, start + size)
    verified = 0
    audited = False
    backend = base.make_backend(cfg)
    try:
        for seed in seeds:
            folder = shard / f"episode-{seed}"
            marker = folder / "complete.json"
            if marker.exists():
                row = load_verified(folder)
            else:
                row = collect_episode(backend, folder, seed, cfg, model_paths, not audited)
                base.atomic_json(marker, row)
            audited = audited or row.get("order_audit_passed", False)
            verified += 1
            base.atomic_json(shard / "progress.json", {"verified": verified, "total": size, "updated_unix": time.time()})
            print(f"{seed}: verified {verified}/{size}", flush=True)
    finally:
        backend.close()
    assert audited, f"Shard {start} has no valid reversed-order audit"


def analyze(output, cfg, starts):
    size = cfg["test_count"] // cfg["workers"]
    rows = []
    for start in starts:
        for seed in range(start, start + size):
            folder = output / f"shard-{start}" / f"episode-{seed}"
            row = load_verified(folder)
            assert row["seed"] == seed
            if row["early_success"]:
                row["outcomes"] = np.ones((9, len(cfg["evaluation_streams"])), dtype=int).tolist()
                row["choices"] = {family: {arm: 0 for arm in ARMS} for family in FAMILIES}
            else:
                scores = base.read(folder / "choices.json")["payload"]["scores"]
                row["choices"] = {family: {arm: scores[family][arm]["choice"] for arm in ARMS} for family in FAMILIES}
            rows.append(row)

    draws = np.random.default_rng(cfg["bootstrap_seed"]).integers(len(rows),
                size=(cfg["bootstrap_repetitions"], len(rows)))

    def interval(values):
        return {"difference": float(np.mean(values)),
                "episode_bootstrap_95pct": np.quantile(values[draws].mean(axis=1), [.025, .975]).tolist()}

    outcomes = np.asarray([row["outcomes"] for row in rows]).mean(axis=-1)
    results, deltas = {}, {}
    for family, slots in FAMILIES.items():
        bank = outcomes[:, slots]
        chosen = {arm: bank[np.arange(len(rows)), [row["choices"][family][arm] for row in rows]] for arm in ARMS}
        deltas[family] = chosen["object_centered"] - chosen["absolute"]
        results[family] = {"native_success": float(bank[:, 0].mean()), "uniform_expected": float(bank.mean()),
            "success": {arm: float(value.mean()) for arm, value in chosen.items()},
            "object_centered_minus_absolute": interval(deltas[family]),
            "object_centered_minus_native": interval(chosen["object_centered"] - bank[:, 0]),
            "mixed_outcome_sources": int((np.ptp(bank, axis=1) > 0).sum()),
            "sources_with_empirically_better_candidate": int((bank.max(axis=1) > bank[:, 0]).sum())}
    return {"test_sources": len(rows), "early_successes": sum(row["early_success"] for row in rows),
        "order_audit_sources": [row["seed"] for row in rows if row.get("order_audit_passed")],
        "primary": results["held_out"]["object_centered_minus_absolute"], "families": results,
        "held_out_minus_seen_advantage": interval(deltas["held_out"] - deltas["seen"]),
        "sources": [{key: row[key] for key in ("seed", "early_success", "outcomes", "choices")} for row in rows]}


def workflow(args):
    cfg = base.read(args.protocol)
    assert cfg["test_count"] % cfg["workers"] == 0
    assert not set(cfg["engineering_seeds"]).intersection(range(cfg["test_start"], cfg["test_start"] + cfg["test_count"]))
    bundle, assets, policy = (path.resolve() for path in (args.geometry_bundle, args.assets, args.policy_source))
    geometry.verify_bundle(bundle, cfg["geometry_manifest_sha256"])
    policy_identity = base.read(ROOT / "configs/diffusion_assets.json")
    prior = base.read(ROOT / "reports/geometry-fresh-2026-11-01/receipts/protocol.json")
    checkpoint = assets / policy_identity["checkpoint"]["path"]
    assert base.sha(checkpoint) == policy_identity["checkpoint"]["sha256"]
    revision = subprocess.check_output(["git", "-C", str(policy), "rev-parse", "HEAD"], text=True).strip()
    assert revision == policy_identity["policy_source"]["revision"]
    assert not subprocess.check_output(["git", "-C", str(policy), "status", "--porcelain", "--untracked-files=no"], text=True).strip()
    cfg["collection"] = {**prior["collection"], "checkpoint": str(checkpoint), "upstream": str(policy),
                         "env_metadata": str(ROOT / "configs/can_diffusion_env.json")}
    cfg.update(source_step=cfg["decision_step"], model_bundle=str(bundle))
    identity = {"protocol": cfg, "code_revision": subprocess.check_output(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(), "script_sha256": base.sha(__file__)}
    output = args.output.resolve()
    output.mkdir(exist_ok=True)
    if (output / "run.json").exists():
        assert base.read(output / "run.json") == identity, "Resume inputs differ"
    else:
        assert not list(output.iterdir()), "Expected a new output directory"
        base.atomic_json(output / "run.json", identity)
        base.atomic_json(output / "started.json", {"started_unix": time.time()})
    starts = list(range(cfg["test_start"], cfg["test_start"] + cfg["test_count"], cfg["test_count"] // cfg["workers"]))

    def launch(start):
        with (output / f"shard-{start}.log").open("a", encoding="utf-8") as log:
            subprocess.run([sys.executable, "-u", __file__, "--output", str(output), "--worker", str(start)],
                           stdout=log, stderr=subprocess.STDOUT, check=True)

    last_seed = cfg["test_start"] + cfg["test_count"] - 1
    print(f"Frozen H3 protocol. Starting {cfg['workers']} workers on seeds {cfg['test_start']}–{last_seed}.", flush=True)
    with ThreadPoolExecutor(max_workers=cfg["workers"]) as pool:
        list(pool.map(launch, starts))
    result = analyze(output, cfg, starts)
    base.atomic_json(output / "results.json", result)
    print(result["primary"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=CONFIG)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--geometry-bundle", type=Path)
    parser.add_argument("--assets", type=Path)
    parser.add_argument("--policy-source", type=Path)
    parser.add_argument("--worker", type=int)
    args = parser.parse_args()
    if args.worker is not None:
        worker(args.output, args.worker)
    else:
        if any(path is None for path in (args.geometry_bundle, args.assets, args.policy_source)):
            parser.error("--geometry-bundle, --assets and --policy-source are required")
        workflow(args)
