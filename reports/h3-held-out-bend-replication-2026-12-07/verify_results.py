"""Reproduce the H3 replication estimates from the saved paired outcomes."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np


def verify(protocol, result):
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

    advantages, opportunities = {}, {}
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
        gains = []
        for selection in combinations(range(4), 2):
            evaluation = [idx for idx in range(4) if idx not in selection]
            winner = bank[:, :, selection].sum(axis=2).argmax(axis=1)
            gains.append((bank[np.arange(n), winner][:, evaluation] - bank[:, 0, evaluation]).mean(axis=1))
        opportunities[family] = np.mean(gains, axis=0)
        check(opportunities[family], result["split_half_simulator_opportunity"][family], "gain_over_native")

    assert result["primary_contrast"] == "held_out_minus_seen_advantage"
    assert result["primary"] == result["held_out_minus_seen_advantage"]
    check(advantages["held_out"] - advantages["seen"], result["primary"], "difference")
    delta, interval = estimate(opportunities["held_out"] - opportunities["seen"])
    return {"sources": n, "main_rollouts": int(outcomes.size),
            "primary_contrast": result["primary"],
            "held_out_minus_seen_simulator_opportunity": {
                "difference": delta, "episode_bootstrap_95pct": interval}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocol", type=Path)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(json.loads(args.protocol.read_text()), json.loads(args.results.read_text())), indent=2))
