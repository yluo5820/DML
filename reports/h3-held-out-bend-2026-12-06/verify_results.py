"""Independently recompute the H3 summary from saved rollouts and model logits."""

import argparse
import json
from pathlib import Path

import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("run", type=Path, help="Completed H3 run directory")
run = parser.parse_args().run
cfg = json.loads((run / "run.json").read_text())["protocol"]
results = json.loads((run / "results.json").read_text())
arm_names = ("absolute", "object_centered")
seeds = list(range(cfg["test_start"], cfg["test_start"] + cfg["test_count"]))
size = cfg["test_count"] // cfg["workers"]
assert [row["seed"] for row in results["sources"]] == seeds
assert results["test_sources"] == len(seeds)
assert len(results["order_audit_sources"]) == cfg["workers"]
assert len({(seed - seeds[0]) // size for seed in results["order_audit_sources"]}) == cfg["workers"]
counts = {}
early_count = 0
successes = np.empty((2, 2, len(seeds)))
native = np.empty(len(seeds))
for i, seed in enumerate(seeds):
    shard_start = seeds[0] + size * (i // size)
    folder = run / f"shard-{shard_start}" / f"episode-{seed}"
    report = results["sources"][i]
    source = json.loads((folder / "source.json").read_text())
    assert source["seed"] == seed
    outcomes = np.ones((9, 2), dtype=int)
    selected = np.zeros((2, 2), dtype=int)
    if source["eligible"]:
        score = json.loads((folder / "choices.json").read_text())["payload"]["scores"]
        for slot in range(9):
            for j, stream in enumerate(cfg["evaluation_streams"]):
                record = json.loads((folder / f"branch-{stream}-{slot}.json").read_text())
                assert record["stream"] == stream
                outcomes[slot, j] = record["success"]
        for bank_index, family in enumerate(("seen", "held_out")):
            for arm_index, arm in enumerate(arm_names):
                choice = np.argmax(np.asarray(score[family][arm]["member_success_logits"]).mean(axis=0))
                assert report["choices"][family][arm] == choice
                selected[bank_index, arm_index] = (choice + 4) if bank_index and choice else choice
    else:
        early_count += 1
    assert report["early_success"] == (not source["eligible"])
    np.testing.assert_array_equal(report["outcomes"], outcomes)
    mean_outcomes = outcomes.mean(axis=1)
    native[i] = mean_outcomes[0]
    successes[:, :, i] = mean_outcomes[selected]
assert results["early_successes"] == early_count
draws = np.random.default_rng(cfg["bootstrap_seed"]).integers(len(seeds),
    size=(cfg["bootstrap_repetitions"], len(seeds)))
for index, family in enumerate(("seen", "held_out")):
    computed = successes[index]
    tally = results["families"][family]
    for j, arm in enumerate(arm_names):
        np.testing.assert_allclose(tally["success"][arm], computed[j].mean())
    delta = computed[1] - computed[0]
    np.testing.assert_allclose(tally["object_centered_minus_absolute"]["difference"], delta.mean())
    np.testing.assert_allclose(tally["object_centered_minus_absolute"]["episode_bootstrap_95pct"],
        np.quantile(delta[draws].mean(axis=1), [.025, .975]))
    np.testing.assert_allclose(tally["native_success"], native.mean())
    counts[family] = {"centered_better": int((delta > 0).sum()),
        "absolute_better": int((delta < 0).sum()), "tied": int((delta == 0).sum())}
assert results["primary"] == results["families"]["held_out"]["object_centered_minus_absolute"]
print(json.dumps({"verified_sources": len(seeds), "early_successes": early_count,
    "main_rollouts": (len(seeds) - early_count) * 9 * len(cfg["evaluation_streams"]),
    "comparison_counts": counts, "primary": results["primary"]}, indent=2))
