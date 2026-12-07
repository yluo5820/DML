"""Reproduce the H3 replication estimates from the saved paired outcomes."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np


def reproduce(protocol, result):
    rows = result["sources"]
    n = protocol["test_count"]
    first = protocol["test_start"]
    assert result["test_sources"] == n == len(rows)
    assert [row["seed"] for row in rows] == list(range(first, first + n))
    outcomes = np.array([row["outcomes"] for row in rows])
    assert outcomes.shape == (n, 9, 4)
    assert np.isin(outcomes, [0, 1]).all()
    assert not any(row["early_success"] for row in rows)
    draws = np.random.default_rng(protocol["bootstrap_seed"]).integers(
        n, size=(protocol["bootstrap_repetitions"], n)
    )

    def estimate(values):
        return float(values.mean()), np.quantile(values[draws].mean(axis=1), [.025, .975]).tolist()

    def check(values, receipt, field):
        mean, interval = estimate(values)
        np.testing.assert_allclose(mean, receipt[field], rtol=0, atol=1e-12)
        np.testing.assert_allclose(interval, receipt["episode_bootstrap_95pct"], rtol=0, atol=1e-12)

    advantages, opportunities, opportunity_receipts = {}, {}, {}
    for family, slots in {"seen": [0, 1, 2, 3, 4], "held_out": [0, 5, 6, 7, 8]}.items():
        bank = outcomes[:, slots]
        chosen = {}
        for arm in ("absolute", "object_centered"):
            choices = np.array([row["choices"][family][arm] for row in rows])
            assert ((0 <= choices) & (choices < len(slots))).all()
            chosen[arm] = bank[np.arange(n), choices].mean(axis=1)
            np.testing.assert_allclose(chosen[arm].mean(), result["families"][family]["success"][arm])
        advantages[family] = chosen["object_centered"] - chosen["absolute"]
        check(advantages[family], result["families"][family]["object_centered_minus_absolute"], "difference")
        check(chosen["object_centered"] - bank[:, 0].mean(axis=1),
              result["families"][family]["object_centered_minus_native"], "difference")
        gain = np.zeros(n)
        for selection in combinations(range(4), 2):
            evaluation = [idx for idx in range(4) if idx not in selection]
            winner = bank[:, :, selection].sum(axis=2).argmax(axis=1)
            selected = bank[np.arange(n), winner][:, evaluation].mean(axis=1)
            gain += (selected - bank[:, 0, evaluation].mean(axis=1)) / 6
        opportunities[family] = gain
        mean, interval = estimate(gain)
        opportunity_receipts[family] = {"gain_over_native": mean, "episode_bootstrap_95pct": interval}

    interaction_key = "held_out_minus_seen_advantage"
    check(advantages["held_out"] - advantages["seen"], result[interaction_key], "difference")
    finalized = {**result, "primary": result[interaction_key],
                 "primary_contrast": interaction_key, "split_half_simulator_opportunity": opportunity_receipts}
    delta, interval = estimate(opportunities["held_out"] - opportunities["seen"])
    verification = {"sources": n, "main_rollouts": int(outcomes.size),
            "primary_contrast": finalized["primary"],
            "held_out_minus_seen_simulator_opportunity": {
                "difference": delta, "episode_bootstrap_95pct": interval}}
    return finalized, verification


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocol", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("--write-results", type=Path, help="Build the replication report from the runner's results")
    args = parser.parse_args()
    source = json.loads(args.results.read_text(encoding="utf-8"))
    finalized, verification = reproduce(json.loads(args.protocol.read_text(encoding="utf-8")), source)
    if args.write_results:
        with args.write_results.open("x", encoding="utf-8") as output:
            json.dump(finalized, output, indent=2)
            output.write("\n")
    elif finalized != source:
        parser.error("Replication results differ from recomputed values. Use --write-results with the raw runner output.")
    print(json.dumps(verification, indent=2))
