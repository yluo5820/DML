"""Independent fresh64 statistical reconstruction; reads raw data, never imports project code.

Run with one BLAS thread. All outcomes are reconstructed from per-executable
recorded lane-success arrays, then expanded through the logical representatives.
Archived aggregate outcomes, locked choices, and audit JSON are comparison targets.
"""
import os
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import argparse
import hashlib
import itertools
import json
from pathlib import Path
import platform
import sys
import numpy as np

IDS = list(range(69200, 69264))
FUTURES = list(range(100, 108))
BANKS = {"union": list(range(18)), "endpoint": list(range(10)), "path_bend": [0, 1, *range(10, 18)]}
SCORE_METHODS = ("native", "foresight", "fierce", "relative", "absolute")
SEED = 2026120604
DRAWS = 10000
ATOL = 1e-14
checks = []


def check(label, condition):
    if not condition:
        raise AssertionError(label)
    checks.append(label)


def exact(label, actual, expected):
    check(label, actual == expected)


def close(label, actual, expected):
    check(label, np.allclose(actual, expected, rtol=0, atol=ATOL))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def summary(values, seed=SEED):
    x = np.asarray(values, dtype=np.float64)
    draws = np.random.default_rng(seed).integers(len(x), size=(DRAWS, len(x)))
    return {"mean": float(x.mean()), "interval_95": np.percentile(x[draws].mean(axis=1), [2.5, 97.5]).tolist(), "source_values": x.tolist()}


def compare(a, b, binary_a=None, binary_b=None):
    delta = np.asarray(a) - np.asarray(b)
    result = summary(delta)
    result.update(sources_improved=int((delta > 0).sum()), sources_worsened=int((delta < 0).sum()), sources_tied=int((delta == 0).sum()))
    if binary_a is not None and binary_b is not None:
        aa, bb = np.asarray(binary_a), np.asarray(binary_b)
        result.update(rescues=int(((aa == 1) & (bb == 0)).sum()), lost_successes=int(((aa == 0) & (bb == 1)).sum()), paired_source_future_positions=int(aa.size))
    return result


def verify_stat(label, actual, expected, interval=True):
    for key in ("mean", "source_values") + (("interval_95",) if interval else ()):
        close(label + "/" + key, actual[key], expected[key])
    for key in ("rescues", "lost_successes", "sources_improved", "sources_worsened", "sources_tied", "paired_source_future_positions"):
        if key in expected:
            exact(label + "/" + key, actual[key], expected[key])


def concordance(scores, outcome_counts, seed):
    """Macro average of source-level concordance on unequal-outcome pairs.

    Scores have already been signed so that larger is better. Score ties earn
    half-credit; outcome ties are excluded. No pair is resampled independently.
    """
    rows = []
    for sid, sc, yy in zip(IDS, scores, outcome_counts):
        wins = 0.0
        unequal = tied_outcomes = tied_scores = 0
        for a, b in itertools.combinations(range(len(sc)), 2):
            dy = int(yy[a]) - int(yy[b])
            if not dy:
                tied_outcomes += 1
                continue
            unequal += 1
            ds = float(sc[a]) - float(sc[b])
            if ds == 0:
                tied_scores += 1
                wins += 0.5
            elif (ds > 0) == (dy > 0):
                wins += 1
        rows.append({"source": sid, "value": wins / unequal if unequal else None, "unequal_outcome_pairs": unequal, "outcome_ties": tied_outcomes, "score_ties_on_unequal_pairs": tied_scores})
    values = [r["value"] for r in rows if r["value"] is not None]
    return {"summary": summary(values, seed), "eligible_sources": len(IDS), "informative_sources": len(values), "unequal_outcome_pairs": sum(r["unequal_outcome_pairs"] for r in rows), "outcome_ties": sum(r["outcome_ties"] for r in rows), "score_ties_on_unequal_pairs": sum(r["score_ties_on_unequal_pairs"] for r in rows), "bootstrap_unit": "informative source", "bootstrap_seed": seed, "rows": rows}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    check("output must be new", not args.output.exists())
    protocol = json.loads((args.run / "protocol.json").read_text())
    exact("protocol source allocation", protocol["sources"]["fresh"], IDS)
    exact("protocol futures", protocol["futures"]["fresh"], FUTURES)
    exact("protocol bootstrap seed", protocol["bootstrap_seed"], SEED)
    exact("protocol bootstrap draws", protocol["bootstrap_draws"], DRAWS)
    exact("protocol logical slots", protocol["logical_slots"], 18)
    records = []
    raw_hashes = {}
    for sid in IDS:
        folder = args.run / "fresh" / str(sid)
        complete = json.loads((folder / "complete.json").read_text())
        lock = json.loads((folder / "choice-lock.json").read_text())
        exact(f"{sid}/completed", complete["complete"], True)
        exact(f"{sid}/early success", complete["early_success"], False)
        exact(f"{sid}/futures", complete["futures"], FUTURES)
        with np.load(folder / "executable-bank.npz", allow_pickle=False) as z:
            reps = z["representatives"].copy()
            commands = z["commands"].copy()
        exact(f"{sid}/representatives", reps.tolist(), lock["representatives"])
        exact(f"{sid}/command shape", list(commands.shape), [18, 6, 7])
        logical = np.empty((18, 8), dtype=np.int64)
        for representative in sorted(set(reps.tolist())):
            path = folder / f"outcome-{representative:02d}.npz"
            with np.load(path, allow_pickle=False) as z:
                receipt = json.loads(z["receipt_json"].tobytes().decode())
                lane_success = [int(np.asarray(z[f"lane{lane}_success"]).any()) for lane in range(8)]
            exact(f"{sid}/{representative}/raw futures", receipt["futures"], FUTURES)
            exact(f"{sid}/{representative}/lane versus receipt success", lane_success, [int(r["success"]) for r in receipt["rows"]])
            logical[reps == representative] = lane_success
        with np.load(folder / "outcomes.npz", allow_pickle=False) as z:
            exact(f"{sid}/raw versus aggregate outcomes", logical.tolist(), z["success"].astype(int).tolist())
        with np.load(folder / "scores.npz", allow_pickle=False) as z:
            scores = {name: z["scores_" + name].copy() for name in SCORE_METHODS}
        for name, score in scores.items():
            check(f"{sid}/{name}/finite 18 scores", score.shape == (18,) and np.isfinite(score).all())
        records.append((logical, scores, lock, reps))
        raw_hashes[str(sid)] = {name: sha(folder / name) for name in ("complete.json", "choice-lock.json", "outcomes.npz", "scores.npz", "executable-bank.npz")}
    y = np.stack([r[0] for r in records])
    rebuilt = {"source_ids": IDS, "futures": FUTURES, "bootstrap_seed": SEED, "bootstrap_draws": DRAWS, "banks": {}}
    for bank_index, (bank, slots) in enumerate(BANKS.items()):
        by = y[:, slots, :]
        counts = by.sum(axis=2)
        selected = {"nominal": np.zeros(64, dtype=int), "neutral_replan": np.ones(64, dtype=int), "same_bank_hindsight": counts.argmax(axis=1)}
        signed_scores = {}
        for method in SCORE_METHODS:
            sign = -1 if method in ("foresight", "fierce") else 1
            signed_scores[method] = np.stack([r[1][method][slots] * sign for r in records])
            selected[method] = signed_scores[method].argmax(axis=1)
        binaries = {name: by[np.arange(64), ix] for name, ix in selected.items()}
        chosen_a = by[:, :, :4].sum(axis=2).argmax(axis=1)
        chosen_b = by[:, :, 4:].sum(axis=2).argmax(axis=1)
        binaries["opposite_half_selector"] = np.concatenate([by[np.arange(64), chosen_b, :4], by[np.arange(64), chosen_a, 4:]], axis=1)
        # Integer numerators put every method and uniform on an identical scale.
        numerators = {name: b.sum(axis=1) * len(slots) for name, b in binaries.items()}
        numerators["uniform_expected"] = counts.sum(axis=1)
        values = {name: num / (len(slots) * 8) for name, num in numerators.items()}
        methods = {}
        for method in values:
            choices = np.asarray(slots)[selected[method]].tolist() if method in selected else None
            m = {"success": summary(values[method]), "logical_choices": choices, "privileged": method in ("same_bank_hindsight", "opposite_half_selector"), "realized_binary_rule": method != "uniform_expected"}
            for base, key in (("nominal", "versus_nominal"), ("uniform_expected", "versus_uniform")):
                m[key] = compare(numerators[method] / (8 * len(slots)), numerators[base] / (8 * len(slots)), binaries.get(method), binaries.get(base))
                # Use exact integer differences before division, preserving ties.
                m[key].update(summary((numerators[method] - numerators[base]) / (8 * len(slots))))
            if choices is not None:
                m["changed_logical_choice_from_nominal"] = int(np.count_nonzero(choices))
                m["changed_executable_from_nominal"] = sum(int(records[i][3][choice]) != 0 for i, choice in enumerate(choices))
            methods[method] = m
            if method in ("nominal", "neutral_replan", *SCORE_METHODS):
                prefix = "" if bank == "union" or method in ("nominal", "neutral_replan") else ("endpoint_" if bank == "endpoint" else "bend_")
                for i, sid in enumerate(IDS):
                    exact(f"{bank}/{method}/{sid}/locked choice", choices[i], records[i][2]["choices"][prefix + method])
        # Deterministic diagnostic substream schedule, read from seed-spec lines
        # only: audit_policy_refinement.py:205-210,239 and
        # audit_relative_refinement.py:311. No auditor implementation is imported.
        offsets = {"native": 100, "foresight": 101, "fierce": 102, "relative": 200, "absolute": 201}
        diagnostics = {method: concordance(score, counts, SEED + offsets[method] + 10 * bank_index) for method, score in signed_scores.items()}
        diagnostics["half_a_orders_half_b"] = concordance(by[:, :, :4].sum(axis=2), by[:, :, 4:].sum(axis=2), SEED + 103 + 10 * bank_index)
        diagnostics["half_b_orders_half_a"] = concordance(by[:, :, 4:].sum(axis=2), by[:, :, :4].sum(axis=2), SEED + 104 + 10 * bank_index)
        rebuilt["banks"][bank] = {"logical_slots": slots, "logical_candidate_count": len(slots), "methods": methods, "candidate_success_counts": counts.tolist(), "sources_with_unequal_candidate_counts": int((counts.max(axis=1) != counts.min(axis=1)).sum()), "eligible_sources_all_futures_success": int((by == 1).all(axis=(1, 2)).sum()), "eligible_sources_all_futures_failure": int((by == 0).all(axis=(1, 2)).sum()), "opposite_half_choices": {"selected_using_first_half": np.asarray(slots)[chosen_a].tolist(), "selected_using_second_half": np.asarray(slots)[chosen_b].tolist(), "first_half_uses_second_half_choice": True, "evaluated_outcomes": binaries["opposite_half_selector"].tolist()}, "relative_minus_absolute": compare(values["relative"], values["absolute"], binaries["relative"], binaries["absolute"]), "diagnostics": diagnostics}
        rebuilt["banks"][bank]["_binary"] = binaries
    union = rebuilt["banks"]["union"]
    bend = rebuilt["banks"]["path_bend"]
    rebuilt["primary"] = union["methods"]["relative"]["versus_nominal"]
    rebuilt["original_foresight_minus_uniform_secondary"] = union["methods"]["foresight"]["versus_uniform"]
    rebuilt["secondary_paired_selectors"] = {}
    for baseline in ("absolute", "native", "foresight", "fierce"):
        rebuilt["secondary_paired_selectors"]["relative_minus_" + baseline] = compare(union["_binary"]["relative"].mean(axis=1), union["_binary"][baseline].mean(axis=1), union["_binary"]["relative"], union["_binary"][baseline])
    for name, target in (("native_bend_minus_native_union", union["_binary"]["native"]), ("native_bend_minus_nominal", union["_binary"]["nominal"])):
        rebuilt["secondary_paired_selectors"][name] = compare(bend["_binary"]["native"].mean(axis=1), target.mean(axis=1), bend["_binary"]["native"], target)
    # Only now load the audit comparison target. No reconstructed statistic above
    # depends on an audit value, producer module, auditor module, or copied code.
    audit = json.loads(args.audit.read_text())
    exact("audit sha256", sha(args.audit), "dbfedac9a5189f6f8b49a11ede3c8a4957bdda3d492207de5d62e1230b6d2f56")
    exact("audit passed", audit["passed"], True)
    exact("audit scientific verification", audit["scientific_verification_complete"], True)
    target = audit["statistics"]["fresh"]
    exact("audit source IDs", target["source_ids"], IDS)
    exact("audit source denominator", target["allocated_sources"], 64)
    exact("audit future denominator", target["futures_per_candidate"], 8)
    exact("audit early successes", target["early_successes"], 0)
    for bank, actual in rebuilt["banks"].items():
        expected = target["banks"][bank]
        for key in ("logical_slots", "logical_candidate_count", "candidate_success_counts", "sources_with_unequal_candidate_counts", "eligible_sources_all_futures_success", "eligible_sources_all_futures_failure", "opposite_half_choices"):
            exact(f"{bank}/{key}", actual[key], expected[key])
        for method, m in actual["methods"].items():
            e = expected["methods"][method]
            for key in ("logical_choices", "privileged", "realized_binary_rule"):
                exact(f"{bank}/{method}/{key}", m[key], e[key])
            for key in ("success", "versus_nominal", "versus_uniform"):
                verify_stat(f"{bank}/{method}/{key}", m[key], e[key])
        verify_stat(f"{bank}/relative_minus_absolute", actual["relative_minus_absolute"], expected["relative_minus_absolute"])
        for name, diagnostic in actual["diagnostics"].items():
            e = expected["diagnostics"][name]
            for key in ("eligible_sources", "informative_sources", "unequal_outcome_pairs", "outcome_ties", "score_ties_on_unequal_pairs", "bootstrap_unit", "rows"):
                exact(f"{bank}/diagnostics/{name}/{key}", diagnostic[key], e[key])
            verify_stat(f"{bank}/diagnostics/{name}", diagnostic["summary"], e["summary"])
        del actual["_binary"]
    for key in ("primary", "original_foresight_minus_uniform_secondary"):
        verify_stat(key, rebuilt[key], target[key])
    for name, result in rebuilt["secondary_paired_selectors"].items():
        verify_stat(name, result, target["secondary_paired_selectors"][name])
    report = {"passed": True, "checks": len(checks), "scope": "All 64 fresh sources; all three banks and ten methods; raw lane-outcome reconstruction, all utility vectors, locked and audit choices, source-bootstrap success and paired intervals, source changes, rescues/losses, privileged diagnostics, all concordance rows, means and intervals. No training or simulation.", "audit_sha256": sha(args.audit), "script_sha256": sha(__file__), "protocol_sha256": sha(args.run / "protocol.json"), "raw_root": str(args.run.resolve()), "comparison_atol": ATOL, "runtime": {"python": sys.version, "numpy": np.__version__, "platform": platform.platform(), "blas_threads": 1}, "concordance_interval_note": "All 21 concordance diagnostics are independently reconstructed, including source-resampled intervals using the frozen per-bank/method seed offsets documented in the source.", "raw_input_hashes": raw_hashes, "statistics": rebuilt, "checks_passed": checks}
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ("passed", "checks", "scope", "audit_sha256", "script_sha256", "concordance_interval_note")}))
    print(json.dumps({"primary": rebuilt["primary"], "secondary": rebuilt["secondary_paired_selectors"]}))


if __name__ == "__main__":
    main()
