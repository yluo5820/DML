"""Decision metrics for fixed-size banks of executed candidate actions.

Scores are predicted success: larger values are always preferred. States have
equal weight in utility estimates; resampling operates on whole source episodes.
The hindsight baseline uses realized outcomes and is not a success-probability
oracle when continuations are stochastic.
"""

from __future__ import annotations

from collections import defaultdict
from numbers import Integral, Real

import numpy as np


def _finite_number(value: object, field: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{field} must be a finite number")
    result = float(value)
    if not np.isfinite(result):
        raise ValueError(f"{field} must be a finite number")
    return result


def _nonnegative_integer(value: object, field: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < 0:
        raise ValueError(f"{field} must be a nonnegative integer")
    return int(value)


def summarize(
    records: list[dict], bootstrap_repetitions: int = 1000, seed: int = 0
) -> dict:
    """Validate branch rows and summarize their decision utility.

    Every state must have the same candidate count and exactly one candidate
    whose ``family`` is ``nominal``. All rows must expose the same scorer keys.
    Score ties select nominal when available, then the smallest candidate ID.
    Pair accuracy gives ties half credit and averages informative states equally;
    the separately named pooled estimate weights all informative pairs equally.

    Confidence intervals are paired percentile bootstrap intervals. Each draw
    resamples source episodes and includes all their states, preserving equal
    state weights in the resulting sample. With fewer than two episodes, or
    ``bootstrap_repetitions=0``, intervals are unavailable rather than zero width.
    """
    repetitions = _nonnegative_integer(bootstrap_repetitions, "bootstrap_repetitions")
    bootstrap_seed = _nonnegative_integer(seed, "seed")
    if not isinstance(records, list) or not records:
        raise ValueError("records must be a nonempty list")

    banks: dict[str, list[dict]] = defaultdict(list)
    episode_by_state: dict[str, str] = {}
    candidate_ids: dict[str, set[str]] = defaultdict(set)
    scorer_names: set[str] | None = None
    elapsed_steps = 0
    collection_cost = 0

    for index, row in enumerate(records):
        if not isinstance(row, dict):
            raise ValueError(f"record {index} must be a dictionary")
        for field in ("source_episode_id", "state_id", "candidate_id", "family"):
            if not isinstance(row.get(field), str) or not row[field].strip():
                raise ValueError(f"record {index}: {field} must be a nonempty string")
        state_id = row["state_id"]
        episode_id = row["source_episode_id"]
        if state_id in episode_by_state and episode_by_state[state_id] != episode_id:
            raise ValueError(f"state_id {state_id!r} occurs in different source episodes")
        episode_by_state[state_id] = episode_id
        if row["candidate_id"] in candidate_ids[state_id]:
            raise ValueError(f"duplicate candidate_id in state {state_id!r}")
        candidate_ids[state_id].add(row["candidate_id"])
        if not isinstance(row.get("success"), (bool, np.bool_)):
            raise ValueError(f"record {index}: success must be Boolean")
        distance = _finite_number(row.get("action_distance"), "action_distance")
        if distance < 0:
            raise ValueError("action_distance must be nonnegative")
        steps = _nonnegative_integer(row.get("elapsed_steps"), "elapsed_steps")
        cost = _nonnegative_integer(
            row.get("collection_transition_cost", steps), "collection_transition_cost"
        )
        if cost < steps:
            raise ValueError("collection_transition_cost cannot be less than elapsed_steps")
        elapsed_steps += steps
        collection_cost += cost

        scores = row.get("scores")
        if not isinstance(scores, dict):
            raise ValueError(f"record {index}: scores must be a dictionary")
        if any(not isinstance(name, str) or not name.strip() for name in scores):
            raise ValueError("scorer names must be nonempty strings")
        names = set(scores)
        if scorer_names is None:
            scorer_names = names
        elif names != scorer_names:
            raise ValueError("inconsistent score keys across branch records")
        for name, score in scores.items():
            _finite_number(score, f"score {name!r}")
        banks[state_id].append(row)

    sizes = {len(rows) for rows in banks.values()}
    if len(sizes) != 1:
        raise ValueError("candidate bank sizes must be consistent across states")
    for state_id, rows in banks.items():
        if sum(row["family"] == "nominal" for row in rows) != 1:
            raise ValueError(f"state {state_id!r} must contain exactly one nominal candidate")

    names = sorted(scorer_names or ())
    state_ids = sorted(banks)
    episode_ids = sorted(set(episode_by_state.values()))
    episode_index = {episode_id: index for index, episode_id in enumerate(episode_ids)}
    clusters = np.array([episode_index[episode_by_state[state_id]] for state_id in state_ids])
    n_states = len(state_ids)
    nominal = np.zeros(n_states)
    random = np.zeros(n_states)
    hindsight = np.zeros(n_states)
    selected = {name: np.zeros(n_states) for name in names}
    pair_accuracy = {name: [] for name in names}
    pair_credit = {name: 0.0 for name in names}
    informative_states = 0
    informative_pairs = 0

    for state_index, state_id in enumerate(state_ids):
        rows = banks[state_id]
        outcomes = np.array([row["success"] for row in rows], dtype=bool)
        nominal[state_index] = next(row["success"] for row in rows if row["family"] == "nominal")
        random[state_index] = outcomes.mean()
        hindsight[state_index] = outcomes.max()
        pairs = int(outcomes.sum() * (~outcomes).sum())
        informative_pairs += pairs
        informative_states += int(pairs > 0)
        for name in names:
            chosen = min(
                rows,
                key=lambda row: (
                    -float(row["scores"][name]),
                    row["family"] != "nominal",
                    row["candidate_id"],
                ),
            )
            selected[name][state_index] = chosen["success"]
            if pairs:
                values = np.array([row["scores"][name] for row in rows], dtype=float)
                successful = values[outcomes, None]
                unsuccessful = values[~outcomes][None, :]
                credit = float(
                    np.count_nonzero(successful > unsuccessful)
                    + 0.5 * np.count_nonzero(successful == unsuccessful)
                )
                pair_accuracy[name].append(credit / pairs)
                pair_credit[name] += credit

    differences = {
        (name, baseline_name): selected[name] - baseline
        for name in names
        for baseline_name, baseline in (("nominal", nominal), ("random", random))
    }
    intervals: dict[tuple[str, str], list[float] | None] = {
        key: None for key in differences
    }
    interval_reason = None
    if repetitions == 0:
        interval_reason = "bootstrap disabled"
    elif len(episode_ids) < 2:
        interval_reason = "fewer than two independent source episodes"
    elif differences:
        cluster_sizes = np.bincount(clusters, minlength=len(episode_ids))
        cluster_sums = {
            key: np.bincount(clusters, weights=values, minlength=len(episode_ids))
            for key, values in differences.items()
        }
        samples = {key: np.empty(repetitions) for key in differences}
        rng = np.random.default_rng(bootstrap_seed)
        for start in range(0, repetitions, 256):
            end = min(repetitions, start + 256)
            draws = rng.integers(0, len(episode_ids), size=(end - start, len(episode_ids)))
            sampled_state_count = cluster_sizes[draws].sum(axis=1)
            for key, sums in cluster_sums.items():
                samples[key][start:end] = sums[draws].sum(axis=1) / sampled_state_count
        intervals = {
            key: np.quantile(values, [0.025, 0.975]).tolist()
            for key, values in samples.items()
        }

    result = {
        "n_states": n_states,
        "n_source_episodes": len(episode_ids),
        "n_candidates_per_state": next(iter(sizes)),
        "n_branch_outcomes": len(records),
        "n_informative_states": informative_states,
        "n_informative_pairs": informative_pairs,
        "informative_state_fraction": informative_states / n_states,
        "baselines": {
            "nominal": float(nominal.mean()),
            "random": float(random.mean()),
            "hindsight_best": float(hindsight.mean()),
        },
        "cost": {
            "elapsed_steps": elapsed_steps,
            "collection_transition_cost": collection_cost,
        },
        "bootstrap": {
            "repetitions": repetitions,
            "seed": bootstrap_seed,
            "cluster": "source_episode_id",
            "method": "paired percentile; equal state weight",
            "interval_unavailable_reason": interval_reason,
        },
        "scorers": {},
    }
    for name in names:
        result["scorers"][name] = {
            "selection_success": float(selected[name].mean()),
            "empirical_selection_regret": float((hindsight - selected[name]).mean()),
            "informative_pair_accuracy": (
                float(np.mean(pair_accuracy[name])) if informative_states else None
            ),
            "pooled_informative_pair_accuracy": (
                pair_credit[name] / informative_pairs if informative_pairs else None
            ),
            "difference_vs_nominal": float(differences[(name, "nominal")].mean()),
            "difference_vs_nominal_ci95": intervals[(name, "nominal")],
            "difference_vs_random": float(differences[(name, "random")].mean()),
            "difference_vs_random_ci95": intervals[(name, "random")],
        }
    return result
