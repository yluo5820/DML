"""Independent statistical recomputation for the policy-refinement pilot.

This module validates the supplied outcome/score arrays. It does not certify
model identities, choice-lock timing, controller fidelity, or simulator replay.
Those execution and provenance checks belong to the surrounding run auditor.

NPZ contract: outcomes [N,18,F], scores_native/scores_foresight/scores_fierce
[N,18], source_ids [N], allocated_source_ids [N], early_success [N]. Optional
representatives [N,18] maps logical slots to their earliest identical command;
future_ids, when supplied, must be 100..100+F-1. F is four (development) or eight
(fresh pilot). Duplicate slots retain their multiplicity in every comparison.
Native scores are min-Q values (higher is preferred); Foresight and FIERCE
scores are risks (lower is preferred).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


BOOTSTRAP_SEED = 2026120101
BOOTSTRAP_DRAWS = 10000
BANKS = {
    "union": tuple(range(18)),
    "endpoint": (0, 1, *range(2, 10)),
    "path_bend": (0, 1, *range(10, 18)),
}
REQUIRED_FIELDS = (
    "outcomes", "scores_native", "scores_foresight", "scores_fierce",
    "source_ids", "allocated_source_ids", "early_success",
)


def _integer_vector(value, name):
    a = np.asarray(value)
    if a.ndim != 1 or not np.issubdtype(a.dtype, np.integer):
        raise ValueError(f"{name} must be a one-dimensional integer array")
    if len(a) == 0 or len(set(a.tolist())) != len(a):
        raise ValueError(f"{name} must be nonempty and contain unique IDs")
    return a.astype(np.int64, copy=False)


def _binary(value, name):
    a = np.asarray(value)
    if a.dtype.kind not in "biuf" or not np.isin(a, [0, 1]).all():
        raise ValueError(f"{name} must contain only binary values")
    return a.astype(bool)


def validate_arrays(outcomes, scores_native, scores_foresight, scores_fierce,
                    source_ids, allocated_source_ids, early_success,
                    representatives=None, future_ids=None):
    """Reject missing allocations and malformed logical-bank records."""
    ids = _integer_vector(source_ids, "source_ids")
    allocated = _integer_vector(allocated_source_ids, "allocated_source_ids")
    if set(ids.tolist()) != set(allocated.tolist()):
        raise ValueError("source_ids must include exactly all allocated_source_ids")
    y = _binary(outcomes, "outcomes")
    if y.ndim != 3 or y.shape[:2] != (len(ids), 18) or y.shape[2] not in (4, 8):
        raise ValueError("outcomes must have shape [all allocated sources,18,4 or 8]")
    early = _binary(early_success, "early_success")
    if early.shape != (len(ids),):
        raise ValueError("early_success must have one value per source")
    if not y[early].all():
        raise ValueError("early successes must remain successes in every bank slot")
    scores = {}
    for name, value in (("native", scores_native), ("foresight", scores_foresight),
                        ("fierce", scores_fierce)):
        a = np.asarray(value, dtype=float)
        if a.shape != y.shape[:2] or not np.isfinite(a).all():
            raise ValueError(f"scores_{name} must be finite with shape [N,18]")
        scores[name] = a
    if future_ids is not None:
        futures = _integer_vector(future_ids, "future_ids")
        if not np.array_equal(futures, np.arange(100, 100 + y.shape[2])):
            raise ValueError("future_ids must be the ordered contiguous allocated futures")
    if representatives is not None:
        reps = np.asarray(representatives)
        if reps.shape != y.shape[:2] or not np.issubdtype(reps.dtype, np.integer):
            raise ValueError("representatives must have integer shape [N,18]")
        slots = np.arange(18)
        if np.any(reps < 0) or np.any(reps > slots[None]):
            raise ValueError("each representative must be an earlier or identical slot")
        for row in range(len(ids)):
            if not np.array_equal(reps[row, reps[row]], reps[row]):
                raise ValueError("representatives must map directly to canonical slots")
            if not np.array_equal(y[row], y[row, reps[row]]):
                raise ValueError("duplicate logical slots have inconsistent outcomes")
            for name, a in scores.items():
                if not np.array_equal(a[row], a[row, reps[row]]):
                    raise ValueError(f"duplicate logical slots have inconsistent {name} scores")
    return y, scores, ids, allocated, early


def bootstrap_summary(source_values, indices):
    """Bootstrap sources, never treating futures or candidate pairs as samples."""
    v = np.asarray(source_values, dtype=float)
    if v.ndim != 1 or not len(v) or not np.isfinite(v).all():
        raise ValueError("bootstrap source values must be a nonempty finite vector")
    draws = np.asarray(indices)
    if (draws.ndim != 2 or draws.shape[1] != len(v)
            or not np.issubdtype(draws.dtype, np.integer)
            or not len(draws) or np.any(draws < 0) or np.any(draws >= len(v))):
        raise ValueError("bootstrap indices must resample whole sources")
    means = v[draws].mean(axis=1)
    return {"mean": float(v.mean()),
            "interval_95": np.quantile(means, [.025, .975]).tolist(),
            "source_values": v.tolist()}


def conditional_concordance(prediction, outcome_counts, source_ids, eligible,
                            draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED):
    """Higher prediction is better; measured outcome ties leave the denominator."""
    p, q = np.asarray(prediction), np.asarray(outcome_counts)
    left, right = np.triu_indices(p.shape[1], 1)
    rows = []
    for row in np.flatnonzero(eligible):
        dy = q[row, left] - q[row, right]
        ds = p[row, left] - p[row, right]
        mask = dy != 0
        credit = ((np.sign(ds[mask]) == np.sign(dy[mask])).astype(float)
                  + .5 * (ds[mask] == 0))
        rows.append({"source": int(source_ids[row]),
                     "value": float(credit.mean()) if mask.any() else None,
                     "unequal_outcome_pairs": int(mask.sum()),
                     "outcome_ties": int((~mask).sum()),
                     "score_ties_on_unequal_pairs": int(((ds == 0) & mask).sum())})
    values = np.array([r["value"] for r in rows if r["value"] is not None])
    if len(values):
        indices = np.random.default_rng(seed).integers(0, len(values), (draws, len(values)))
        summary = bootstrap_summary(values, indices)
    else:
        summary = {"mean": None, "interval_95": None, "source_values": []}
    return {"summary": summary, "eligible_sources": len(rows),
            "informative_sources": len(values),
            "unequal_outcome_pairs": sum(r["unequal_outcome_pairs"] for r in rows),
            "outcome_ties": sum(r["outcome_ties"] for r in rows),
            "score_ties_on_unequal_pairs": sum(r["score_ties_on_unequal_pairs"] for r in rows),
            "bootstrap_unit": "informative source", "rows": rows}


def _bank_summary(y, scores, ids, early, slots, indices, draws, seed):
    slots = np.asarray(slots)
    ys = y[:, slots].astype(np.int64)
    n, k, futures = ys.shape
    row = np.arange(n)
    counts = ys.sum(axis=2)
    half = futures // 2
    # The selected action is evaluated only on the opposite future half.
    counts_a = ys[:, :, :half].sum(axis=2)
    counts_b = ys[:, :, half:].sum(axis=2)
    choice_a = np.argmax(counts_a, axis=1)
    choice_b = np.argmax(counts_b, axis=1)
    choice_a[early] = choice_b[early] = 0
    cross = np.concatenate((ys[row, choice_b, :half], ys[row, choice_a, half:]), axis=1)
    choices = {
        "nominal": np.zeros(n, dtype=np.int64),
        "neutral_replan": np.ones(n, dtype=np.int64),
        "native": np.argmax(scores["native"][:, slots], axis=1),
        "foresight": np.argmin(scores["foresight"][:, slots], axis=1),
        "fierce": np.argmin(scores["fierce"][:, slots], axis=1),
        "same_bank_hindsight": np.argmax(counts, axis=1),
    }
    # No physical decision is made after early success. Its utility stays one.
    for choice in choices.values():
        choice[early] = 0
    realized = {name: ys[row, c] for name, c in choices.items()}
    realized["opposite_half_selector"] = cross
    # Common integer utility units avoid spurious nonzero signs at rational ties.
    numerators = {name: value.sum(axis=1) * k for name, value in realized.items()}
    numerators["uniform_expected"] = counts.sum(axis=1)
    denominator = k * futures
    nominal = realized["nominal"]

    def contrast(a, b, binary_a=None, binary_b=None):
        delta_n = a - b
        result = bootstrap_summary(delta_n / denominator, indices)
        result.update(sources_improved=int((delta_n > 0).sum()),
                      sources_worsened=int((delta_n < 0).sum()),
                      sources_tied=int((delta_n == 0).sum()))
        if binary_a is not None and binary_b is not None:
            result.update(rescues=int(((binary_a == 1) & (binary_b == 0)).sum()),
                          lost_successes=int(((binary_a == 0) & (binary_b == 1)).sum()),
                          paired_source_future_positions=n * futures)
        return result

    methods = {}
    for name, numerator in numerators.items():
        methods[name] = {
            "success": bootstrap_summary(numerator / denominator, indices),
            "versus_nominal": contrast(numerator, numerators["nominal"],
                                        realized.get(name), nominal),
            "versus_uniform": contrast(numerator, numerators["uniform_expected"]),
            "logical_choices": slots[choices[name]].tolist() if name in choices else None,
            "privileged": name in ("opposite_half_selector", "same_bank_hindsight"),
            "realized_binary_rule": name != "uniform_expected",
        }
    pred = {"native": scores["native"][:, slots],
            "foresight": -scores["foresight"][:, slots],
            "fierce": -scores["fierce"][:, slots]}
    diagnostics = {name: conditional_concordance(value, counts, ids, ~early, draws, seed + j)
                   for j, (name, value) in enumerate(pred.items())}
    diagnostics["half_a_orders_half_b"] = conditional_concordance(
        counts_a, counts_b, ids, ~early, draws, seed + 3)
    diagnostics["half_b_orders_half_a"] = conditional_concordance(
        counts_b, counts_a, ids, ~early, draws, seed + 4)
    return {"logical_slots": slots.tolist(), "logical_candidate_count": k,
            "methods": methods,
            "opposite_half_choices": {
                "selected_using_first_half": slots[choice_a].tolist(),
                "selected_using_second_half": slots[choice_b].tolist(),
                "first_half_uses_second_half_choice": True,
                "evaluated_outcomes": cross.tolist()},
            "diagnostics": diagnostics,
            "candidate_success_counts": counts.tolist(),
            "sources_with_unequal_candidate_counts": int(((counts.max(1) != counts.min(1)) & ~early).sum()),
            "eligible_sources_all_futures_success": int((ys.all(axis=(1, 2)) & ~early).sum()),
            "eligible_sources_all_futures_failure": int(((~ys.astype(bool)).all(axis=(1, 2)) & ~early).sum())}


def summarize(outcomes, scores_native, scores_foresight, scores_fierce,
              source_ids, allocated_source_ids, early_success, *,
              representatives=None, future_ids=None, draws=BOOTSTRAP_DRAWS,
              seed=BOOTSTRAP_SEED):
    """Recompute the proposed pilot estimands without execution-audit claims."""
    if not isinstance(draws, (int, np.integer)) or isinstance(draws, bool) or draws < 1:
        raise ValueError("draws must be a positive integer")
    if not isinstance(seed, (int, np.integer)) or isinstance(seed, bool) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    y, scores, ids, allocated, early = validate_arrays(
        outcomes, scores_native, scores_foresight, scores_fierce,
        source_ids, allocated_source_ids, early_success, representatives, future_ids)
    n = len(ids)
    indices = np.random.default_rng(seed).integers(0, n, (draws, n))
    banks = {name: _bank_summary(y, scores, ids, early, slots, indices, draws, seed + 100 + 10 * i)
             for i, (name, slots) in enumerate(BANKS.items())}
    primary = dict(banks["union"]["methods"]["foresight"]["versus_uniform"])
    primary["comparison"] = "foresight_selection_minus_uniform_expected_union_bank"
    return {
        "statistical_validation_passed": True,
        "scientific_verification_complete": False,
        "scope": "Array consistency and independent statistical recomputation only; execution/provenance checks required separately.",
        "source_ids": ids.tolist(), "allocated_source_ids": allocated.tolist(),
        "allocated_sources": n, "early_successes": int(early.sum()),
        "eligible_sources": int((~early).sum()), "futures_per_candidate": y.shape[2],
        "future_ids": list(range(100, 100 + y.shape[2])),
        "logical_candidate_slots": 18,
        "representative_mapping_checked": representatives is not None,
        "bootstrap_seed": int(seed), "bootstrap_draws": int(draws),
        "bootstrap_unit": "source; paired futures stay nested",
        "interval_units": "success probability or difference in success probability; multiply differences by 100 for percentage points",
        "secondary_comparisons_multiplicity_adjusted": False,
        "ties": "earliest logical slot; exact score ties",
        "primary": primary, "banks": banks,
        "interpretation_limits": [
            "Higher success than uniform need not improve on nominal.",
            "Opposite-half selection uses privileged finite outcomes and is not a true oracle.",
            "Same-bank hindsight selects and evaluates on identical outcomes and is optimistic.",
            "Uncertainty is conditional on frozen models, logical slots, and observed futures.",
            "No model, pre-action lock, source archive, replay, or controller-conversion verification is performed here.",
        ],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--draws", type=int, default=BOOTSTRAP_DRAWS)
    p.add_argument("--seed", type=int, default=BOOTSTRAP_SEED)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Preserve previous statistical audit: {args.output}")
    with np.load(args.input, allow_pickle=False) as data:
        missing = set(REQUIRED_FIELDS) - set(data.files)
        if missing:
            raise ValueError(f"Missing required NPZ arrays: {sorted(missing)}")
        kwargs = {name: data[name] for name in REQUIRED_FIELDS}
        kwargs.update({name: data[name] for name in ("representatives", "future_ids") if name in data.files})
        report = summarize(**kwargs, draws=args.draws, seed=args.seed)
        report["unprocessed_npz_fields"] = sorted(set(data.files) - set(kwargs))
    report["input_sha256"] = hashlib.sha256(args.input.read_bytes()).hexdigest()
    report["statistics_source_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        stream.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"statistical_validation_passed": True,
                      "scientific_verification_complete": False,
                      "allocated_sources": report["allocated_sources"],
                      "primary": report["primary"]["mean"],
                      "output": str(args.output)}))


if __name__ == "__main__":
    main()
