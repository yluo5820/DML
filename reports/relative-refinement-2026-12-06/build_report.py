#!/usr/bin/env python3
"""Extract and render the frozen fresh64 report; never alter experiment inputs.

Requires numpy and matplotlib. All numerical audit statistics are preserved verbatim.
Added retention, cost and absolute-head comparisons are derived from authenticated
records. The independent statistical check is a separate publication prerequisite.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import sys

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"
os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/dml-fresh64-report-matplotlib")
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

EXPECTED_AUDIT_SHA256 = "dbfedac9a5189f6f8b49a11ede3c8a4957bdda3d492207de5d62e1230b6d2f56"
ROOT = Path("/Users/yluo/Downloads/Projects/DML")
DEFAULT_AUDIT_DIR = ROOT / "runs/relative-refinement-2026-12-07-verified-audit-7619371"
DEFAULT_RAW = ROOT / "runs/relative-refinement-2026-12-07-download-7603107/extracted/relative-refinement-2026-12-06"
METHODS = ["nominal", "neutral_replan", "relative", "absolute", "native", "foresight", "fierce", "uniform_expected", "opposite_half_selector", "same_bank_hindsight"]
SCORED_METHODS = ["relative", "absolute", "native", "foresight", "fierce"]
LABELS = {
    "nominal": "Nominal policy", "neutral_replan": "Neutral replan",
    "relative": "Relative-improvement head", "absolute": "Matched absolute head",
    "native": "Native critic", "foresight": "Foresight reconstruction",
    "fierce": "FIERCE-inspired", "uniform_expected": "Uniform expected",
    "opposite_half_selector": "Opposite-half selection*", "same_bank_hindsight": "Same-bank hindsight*",
    "half_a_orders_half_b": "Half A orders half B*", "half_b_orders_half_a": "Half B orders half A*",
}
BANK_LABELS = {"union": "Union", "endpoint": "Endpoint only", "path_bend": "Path-bend only"}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def load_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def numeric_summary(values):
    a = np.asarray(values, dtype=float)
    return {"count": len(a), "sum": float(a.sum()), "mean": float(a.mean()), "median": float(np.median(a)), "min": float(a.min()), "max": float(a.max())}


def percent_interval(row, signed=False):
    fmt = "+.4f" if signed else ".4f"
    mean = format(row["mean"] * 100, fmt)
    lo, hi = [100 * x for x in row["interval_95"]]
    return f"{mean} [{lo:.4f}, {hi:.4f}]"


def check_close(actual, expected, label):
    if not np.allclose(actual, expected, atol=1e-12, rtol=0):
        raise ValueError(f"{label}: {actual!r} != {expected!r}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-run", type=Path, default=DEFAULT_RAW)
    parser.add_argument("--audit", type=Path, default=DEFAULT_AUDIT_DIR / "independent-audit.json")
    parser.add_argument("--download-verification", type=Path, default=DEFAULT_AUDIT_DIR / "local-download-verification.json")
    parser.add_argument("--independent-statistics", type=Path, help="Passed separate local recomputation receipt; required to mark the report ready for publication.")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.output.resolve() == args.raw_run.resolve() or args.raw_run.resolve() in args.output.resolve().parents:
        raise ValueError("Report output must be outside the preserved raw run")
    audit_bytes = args.audit.read_bytes()
    if sha(audit_bytes) != EXPECTED_AUDIT_SHA256:
        raise ValueError("Unexpected parent audit hash")
    audit = json.loads(audit_bytes)
    local = load_json(args.download_verification)
    assert audit["passed"] and audit["scientific_verification_complete"]
    assert local["passed"] and local["exact_all_raw_hashes_match_linux_audit"]
    assert local["exact_recovery_before_after_inventory_match"]
    assert local["independent_audit_sha256"] == EXPECTED_AUDIT_SHA256
    assert local["local_raw_files"] == len(audit["raw_inventory"]) == 3285
    stats = audit["statistics"]["fresh"]
    assert stats["source_ids"] == list(range(69200, 69264))
    assert stats["future_ids"] == list(range(100, 108))
    assert stats["allocated_sources"] == 64 and stats["early_successes"] == 0
    assert stats["pooled_with_other_cohort"] is False
    inputs = {}

    def raw_bytes(relative):
        data = (args.raw_run / relative).read_bytes()
        digest = sha(data)
        if digest != audit["raw_inventory"][relative]:
            raise ValueError(f"Raw input hash differs from passed audit: {relative}")
        inputs[relative] = digest
        return data

    def raw_json(relative):
        return json.loads(raw_bytes(relative))

    def raw_npz(relative, keys):
        with np.load(io.BytesIO(raw_bytes(relative)), allow_pickle=False) as data:
            return {k: data[k] for k in keys}

    protocol = raw_json("protocol.json")
    original_failure = raw_json("failure-status.json")
    collection = raw_json("collection-complete.json")
    assert original_failure["passed"] is False
    evidence = {x["source"]: x for x in audit["source_evidence"]["fresh"]}
    records, slot_specs = [], None
    for source in stats["source_ids"]:
        prefix = f"fresh/{source}/"
        choices = raw_json(prefix + "choice-lock.json")
        complete = raw_json(prefix + "complete.json")
        scores = raw_npz(prefix + "scores.npz", ["scores_" + m for m in SCORED_METHODS])
        outcomes = raw_npz(prefix + "outcomes.npz", ["success"])["success"]
        reps = raw_npz(prefix + "executable-bank.npz", ["representatives"])["representatives"]
        construction = raw_json(prefix + "construction-receipts.json")
        queries = raw_json(prefix + "prefix/policy_queries.json")
        specs = [x["receipt"]["spec"] for x in construction]
        if slot_specs is None:
            slot_specs = specs
        else:
            assert slot_specs == specs
        assert outcomes.shape == (18, 8)
        assert choices["choices"] == evidence[source]["choices"]
        assert choices["post_decision_outcomes_started"] is False
        assert complete["early_success"] is False and complete["complete"]
        assert np.array_equal(reps, choices["representatives"])
        assert np.array_equal(outcomes, outcomes[reps])
        for method in SCORED_METHODS:
            assert scores["scores_" + method].shape == (18,)
        assert scores["scores_relative"][0] == 0
        records.append({
            "source": source, "allocated": True, "early_success": False,
            "future_ids": stats["future_ids"], "representatives": reps.tolist(),
            "pre_action_choices": choices["choices"],
            "pre_action_choice_lock_created_unix": choices["created_unix"],
            "scores": {m: scores["scores_" + m].tolist() for m in SCORED_METHODS},
            "terminal_success_by_logical_slot_and_future": outcomes.astype(int).tolist(),
            "success_counts_by_logical_slot": outcomes.sum(1).astype(int).tolist(),
            "unique_executable_chunks": complete["unique_executable_chunks"],
            "construction_fallback_slots": evidence[source]["fallback_slots"],
            "timings_seconds": complete["timings"], "source_elapsed_seconds": complete["elapsed_seconds"],
            "prefix_policy_queries_including_decision": len(queries),
            "recorded_native_continuation_queries": evidence[source]["native_continuation_queries"],
            "construction_model_predictor_calls": sum(x["receipt"].get("predictor_calls", 0) for x in construction),
            "bank_methods": {},
        })

    rng = np.random.default_rng(stats["bootstrap_seed"])
    resamples = rng.integers(0, 64, size=(stats["bootstrap_draws"], 64))
    retention, added_comparisons = {}, {}
    outcomes_by_method = {}
    for bank_name, bank in stats["banks"].items():
        assert set(bank["methods"]) == set(METHODS)
        retention[bank_name] = {}
        outcomes_by_method[bank_name] = {}
        slots = bank["logical_slots"]
        for method in METHODS:
            audited = bank["methods"][method]
            evaluated = []
            nominal_slot_count = nominal_executable_count = 0
            for i, record in enumerate(records):
                y = np.asarray(record["terminal_success_by_logical_slot_and_future"])
                entry = {"privileged": audited["privileged"], "realized_binary_rule": audited["realized_binary_rule"]}
                if method == "uniform_expected":
                    values = y[slots].mean(0)
                    entry["selection"] = "Uniform expectation over logical slots; no realized random draw"
                elif method == "opposite_half_selector":
                    half = bank["opposite_half_choices"]
                    ca = half["selected_using_first_half"][i]
                    cb = half["selected_using_second_half"][i]
                    values = np.concatenate([y[cb, :4], y[ca, 4:]])
                    check_close(values, half["evaluated_outcomes"][i], "opposite-half outcomes")
                    entry.update(selected_using_first_half=ca, selected_using_second_half=cb, first_half_uses_second_half_choice=True)
                else:
                    choice = audited["logical_choices"][i]
                    assert choice in slots
                    values = y[choice]
                    entry.update(logical_choice=choice, executable_representative=record["representatives"][choice])
                    nominal_slot_count += choice == 0
                    nominal_executable_count += record["representatives"][choice] == 0
                    if method in SCORED_METHODS:
                        key = ("" if bank_name == "union" else "endpoint_" if bank_name == "endpoint" else "bend_") + method
                        assert choice == record["pre_action_choices"][key]
                        score = np.array(record["scores"][method])[slots]
                        actual = slots[int(np.argmin(score) if method in ("foresight", "fierce") else np.argmax(score))]
                        assert actual == choice
                        entry["selected_score"] = record["scores"][method][choice]
                entry["evaluated_outcomes_or_expectations"] = values.tolist()
                entry["source_mean_success"] = float(values.mean())
                check_close(values.mean(), audited["success"]["source_values"][i], "source success")
                record["bank_methods"].setdefault(bank_name, {})[method] = entry
                evaluated.append(values)
            evaluated = np.array(evaluated)
            outcomes_by_method[bank_name][method] = evaluated
            check_close(evaluated.mean(), audited["success"]["mean"], "method mean")
            if method not in ("uniform_expected", "opposite_half_selector"):
                retention[bank_name][method] = {"source_count": 64, "logical_nominal_sources": int(nominal_slot_count), "nominal_executable_sources": int(nominal_executable_count), "logical_nominal_fraction": nominal_slot_count / 64, "nominal_executable_fraction": nominal_executable_count / 64}
        added_comparisons[bank_name] = {}
        for left in ("relative", "absolute"):
            for right in ("native", "foresight", "fierce"):
                a, b = outcomes_by_method[bank_name][left], outcomes_by_method[bank_name][right]
                diff = (a - b).mean(1)
                added_comparisons[bank_name][f"{left}_minus_{right}"] = {
                    "mean": float(diff.mean()), "interval_95": np.quantile(diff[resamples].mean(1), [.025, .975]).tolist(),
                    "source_values": diff.tolist(), "rescues": int(((a == 1) & (b == 0)).sum()),
                    "lost_successes": int(((a == 0) & (b == 1)).sum()),
                    "sources_improved": int((diff > 0).sum()), "sources_worsened": int((diff < 0).sum()), "sources_tied": int((diff == 0).sum()), "paired_source_future_positions": 512,
                }
    check_close(np.quantile(np.array(stats["primary"]["source_values"])[resamples].mean(1), [.025, .975]), stats["primary"]["interval_95"], "primary bootstrap")
    score_ranges = {}
    for method, valid_range in (("relative", (-1, 1)), ("absolute", (0, 1))):
        scores = np.array([r["scores"][method] for r in records])
        outside = (scores < valid_range[0]) | (scores > valid_range[1])
        score_ranges[method] = {"logical_scores": int(scores.size), "min": float(scores.min()), "max": float(scores.max()), "natural_outcome_range": list(valid_range), "outside_natural_outcome_range_count": int(outside.sum()), "sources_with_outside_range_scores": int(outside.any(1).sum()), "clipping_applied": False, "probability_calibration_claimed": False}
    costs = {
        "scope": "Observed complete-bank experiment costs; not isolated deployable method latencies. Construction/scoring is combined. Offline replay/order checks contribute to recorded outcome time.",
        "logical_slots_per_union": 18, "logical_slots_per_family_restriction": 10,
        "actor_candidates_per_policy_query": protocol["candidates"],
        "canonical_scoring_batch_size": 1,
        "candidate_score_evaluations_per_head_per_source": 18,
        "fresh_source_elapsed_seconds": numeric_summary([r["source_elapsed_seconds"] for r in records]),
        "prefix_seconds": numeric_summary([r["timings_seconds"]["prefix_seconds"] for r in records]),
        "construction_and_scoring_seconds": numeric_summary([r["timings_seconds"]["construction_scoring_seconds"] for r in records]),
        "outcome_evaluation_seconds": numeric_summary([r["timings_seconds"]["outcome_seconds"] for r in records]),
        "prefix_policy_queries_including_decision": numeric_summary([r["prefix_policy_queries_including_decision"] for r in records]),
        "recorded_native_continuation_queries": numeric_summary([r["recorded_native_continuation_queries"] for r in records]),
        "construction_model_predictor_calls": numeric_summary([r["construction_model_predictor_calls"] for r in records]),
        "unique_executable_chunks": numeric_summary([r["unique_executable_chunks"] for r in records]),
        "construction_fallback_slots_total": sum(len(r["construction_fallback_slots"]) for r in records),
        "fixed_planner_budget": protocol["planner_weights"], "fixed_native_inverse_budget": protocol["controller_model"]["inverse_budget"],
        "original_gpu_job": {"job_id": "7603107", "state": "FAILED", "elapsed_seconds": 13473, "ended_eastern": "2026-12-07 12:10:29 EST"},
        "recovery_cpu_job": {"job_id": "7619371", "state": "COMPLETED", "elapsed_seconds": 735, "ended_eastern": "2026-12-07 12:52:19 EST"},
        "combined_allocation_seconds": 14208, "allocation_ceiling_seconds": 43200,
    }
    crosscheck = None
    if args.independent_statistics:
        crosscheck = load_json(args.independent_statistics)
        assert crosscheck["passed"] is True, "Separate statistical crosscheck has not passed"
        assert crosscheck["audit_sha256"] == EXPECTED_AUDIT_SHA256
        for source, source_files in crosscheck["raw_input_hashes"].items():
            for name, digest in source_files.items():
                assert digest == audit["raw_inventory"][f"fresh/{source}/{name}"]
        for key in ("parent_audit_sha256", "independent_audit_sha256"):
            if key in crosscheck:
                assert crosscheck[key] == EXPECTED_AUDIT_SHA256
    verification = {
        "full_parent_audit_passed": True, "full_parent_audit_scientific_verification_complete": True,
        "full_parent_audit_sha256": EXPECTED_AUDIT_SHA256, "full_parent_audit_verified_at_utc": audit["verified_at_utc"],
        "local_download_verification": local,
        "local_download_verification_sha256": sha(args.download_verification.read_bytes()),
        "report_inputs_rechecked_against_parent_raw_inventory": len(inputs),
        "report_input_hashes": inputs,
        "parent_statistics_scope_preserved": stats["scope"],
        "parent_statistics_scientific_verification_complete": stats["scientific_verification_complete"],
        "separate_independent_statistical_crosscheck_passed": crosscheck is not None,
        "separate_independent_statistical_crosscheck_receipt": crosscheck,
        "separate_independent_statistical_crosscheck_sha256": sha(args.independent_statistics.read_bytes()) if crosscheck is not None else None,
        "publication_ready": crosscheck is not None,
        "local_exact_planner_rerun": False,
        "scope_note": "Full scientific verification is supplied by the unchanged frozen auditor in the pinned Linux environment. Local authentication checks byte-identical downloads; this builder extracts and renders their statistics. The embedded statistics-only flag remains false because that subroutine alone does not verify provenance or execution. Separate local recomputation is recorded independently; no fresh trial is run here.",
    }
    result = {
        "schema": "dml-relative-refinement-fresh64-report-v1", "verification": verification,
        "statistics": stats, "nominal_retention": retention,
        "supplemental_paired_learned_head_comparisons": added_comparisons,
        "regression_score_ranges": score_ranges, "costs": costs,
        "original_failed_workflow": original_failure,
        "collection_receipt": collection, "parent_audit_limitations": audit["limitations"],
        "relative_training_audit_scope": audit["relative_training_audit"],
        "reproduction": {"builder_sha256": sha(Path(__file__).read_bytes()), "python": platform.python_version(), "numpy": np.__version__, "matplotlib": matplotlib.__version__, "blas_threads": 1, "raw_run": str(args.raw_run.resolve()), "audit": str(args.audit.resolve()), "download_verification": str(args.download_verification.resolve()), "independent_statistics": str(args.independent_statistics.resolve()) if args.independent_statistics else None},
    }
    raw_predictions = {
        "schema": "dml-relative-refinement-fresh64-raw-predictions-v1",
        "parent_audit_sha256": EXPECTED_AUDIT_SHA256,
        "source_ids": stats["source_ids"], "future_ids": stats["future_ids"],
        "unit": "64 independent source units; 8 paired futures nested within each source",
        "cohort_exclusions": "All 40 previously inspected development sources, including the old32, remain excluded.",
        "slot_specifications": slot_specs,
        "score_direction": {"relative": "maximize; nominal exactly zero", "absolute": "maximize; unbounded regression", "native": "maximize minimum critic member", "foresight": "minimize last-token raw failure logit", "fierce": "minimize last-token raw failure logit"},
        "ties": "earliest logical slot; exact score ties",
        "records": records,
    }
    write_json(args.output / "results.json", result)
    write_json(args.output / "raw_predictions.json", raw_predictions)
    write_json(args.output / "verification.json", {"schema": "dml-relative-refinement-fresh64-report-verification-v1", "passed": verification["publication_ready"], **verification})
    render_report(args.output, result)
    render_plot(args.output, stats)
    artifacts = {name: sha((args.output / name).read_bytes()) for name in ("build_report.py", "results.json", "raw_predictions.json", "verification.json", "RESULTS.md", "comparison.png", "comparison.svg") if (args.output / name).exists()}
    write_json(args.output / "artifact-manifest.json", {"artifacts": artifacts, "parent_audit_sha256": EXPECTED_AUDIT_SHA256, "publication_ready": verification["publication_ready"]})
    print(json.dumps({"output": str(args.output.resolve()), "publication_ready": verification["publication_ready"], "authenticated_raw_inputs": len(inputs), "methods_per_bank": len(METHODS), "banks": len(stats["banks"]), "primary_pp": 100 * stats["primary"]["mean"], "artifacts": list(artifacts)}, indent=2))


def render_report(output, result):
    s, v, c = result["statistics"], result["verification"], result["costs"]
    status = "Verified and independently cross-checked." if v["publication_ready"] else "Staged report; separate independent statistical cross-check is pending before publication."
    lines = [
        "# Relative-improvement selection: fresh64 results", "", f"**{status}**", "",
        "The relative-improvement head achieved **84.5703%** terminal success versus **85.7422%** for the unchanged nominal policy. The primary paired difference was **−1.171875 percentage points (pp), 95% source-bootstrap interval [−6.4453125, +3.515625]**. Its difference from the matched absolute-success head was **+0.390625 pp [−4.6875, +5.46875]**. These data do not establish a positive learned advantage over nominal or over the matched absolute objective.", "",
        "The intervention remains centered on the frozen policy: a six-command chunk at step 60 is selected from small endpoint shifts and path bends around nominal, then the same policy resumes. The relative head is trained on paired improvement over nominal using predicted features. Nominal has score zero; an alternative must exceed zero to replace it. Only the small ridge head was fitted. This is a fixed-bank selector comparison, with no adaptive search or superiority claim about a published end-to-end Foresight/FIERCE system.", "",
        "## Cohort and statistical unit", "",
        "Exactly **64 allocated fresh source states (69200–69263), each with 8 paired futures (100–107)** are included. There were **0 early successes**. All sources and nominal fallbacks remain allocated. The 40 previously inspected states, including the old32, are development only and are never pooled into this evaluation. Futures estimate within-source success; the independent unit is the source, not the 512 source–future positions.", "",
        "Success and differences are averaged within source, then equally across sources. Intervals are percentile source-bootstrap intervals from 10,000 draws, seed 2026120604, with paired futures kept nested. They are conditional on the frozen models, candidate bank and observed futures. Secondary intervals are not multiplicity-adjusted. All interval values in tables below are percentages or percentage points as labeled.", "",
        "## Primary and specified secondary comparisons", "",
        "| Comparison | Difference, pp [95% interval] | Rescues / losses | Sources improved / worse / tied |",
        "|---|---:|---:|---:|",
    ]
    rows = [("Relative − nominal (primary)", s["primary"])]
    names = {"relative_minus_absolute": "Relative − absolute (key secondary)", "relative_minus_native": "Relative − native", "relative_minus_foresight": "Relative − Foresight", "relative_minus_fierce": "Relative − FIERCE-inspired", "native_bend_minus_native_union": "Native path-bend − native union", "native_bend_minus_nominal": "Native path-bend − nominal"}
    rows += [(names[k], row) for k, row in s["secondary_paired_selectors"].items()]
    rows += [("Foresight − uniform expected (original secondary)", s["original_foresight_minus_uniform_secondary"])]
    for name, row in rows:
        rl = f"{row['rescues']} / {row['lost_successes']}" if "rescues" in row else "not applicable"
        lines.append(f"| {name} | {percent_interval(row, True)} | {rl} | {row['sources_improved']} / {row['sources_worsened']} / {row['sources_tied']} |")
    lines += ["", "Rescues are positions where the comparator failed and the selected rule succeeded; losses reverse that pairing. Source changes compare the eight-future means. Uniform expected is fractional and has no realized binary rescue/loss count.", "", "## All methods and family restrictions", "", "The union contains 18 logical slots: nominal (0), neutral replan (1), eight endpoint variants (2–9), and eight path bends (10–17). Each family restriction retains nominal and neutral plus its eight variants, for 10 logical slots. Variants use requested 2.5 or 5 mm RMS translations. Bit-identical executable commands are evaluated once and mapped back to their logical slots; uniform expectations retain logical-slot multiplicity. Exact score ties use the earliest slot.", "", "Neutral replan is a construction control and is executable-identical to nominal throughout this cohort. The two starred methods use outcome labels and are privileged diagnostics. Opposite-half selection chooses using four futures and evaluates on the other four, then swaps halves; it is finite-label cross-evaluation, not an oracle or a deployable policy. Same-bank hindsight selects and evaluates on the same eight outcomes and is optimistic."]
    for bank_name, bank in s["banks"].items():
        lines += ["", f"### {BANK_LABELS[bank_name]} ({bank['logical_candidate_count']} logical slots)", "", "| Method | Success, % [95% interval] | Δ nominal, pp [95% interval] | Rescue / loss | Sources + / − / = |", "|---|---:|---:|---:|---:|"]
        for method in METHODS:
            row = bank["methods"][method]
            delta = row["versus_nominal"]
            rl = f"{delta['rescues']} / {delta['lost_successes']}" if "rescues" in delta else "not applicable"
            lines.append(f"| {LABELS[method]} | {percent_interval(row['success'])} | {percent_interval(delta, True)} | {rl} | {delta['sources_improved']} / {delta['sources_worsened']} / {delta['sources_tied']} |")
        lines += ["", f"Relative − matched absolute within this bank: **{percent_interval(bank['relative_minus_absolute'], True)} pp**."]
    lines += ["", "## Both learned heads versus original selectors", "", "These supplementary paired comparisons use the same source bootstrap and remain unadjusted secondary summaries.", "", "| Bank | Comparison | Difference, pp [95% interval] | Rescue / loss | Sources + / − / = |", "|---|---|---:|---:|---:|"]
    for bank, comparisons in result["supplemental_paired_learned_head_comparisons"].items():
        for name, row in comparisons.items():
            lines.append(f"| {BANK_LABELS[bank]} | {name.replace('_minus_', ' − ')} | {percent_interval(row, True)} | {row['rescues']} / {row['lost_successes']} | {row['sources_improved']} / {row['sources_worsened']} / {row['sources_tied']} |")
    lines += ["", "## Nominal retention and regression scores", "", "Counts below refer to all 64 sources. Logical retention selects slot 0; executable retention also counts any slot that maps to nominal bytes.", "", "| Bank | Selector | Logical nominal / 64 | Nominal executable / 64 |", "|---|---|---:|---:|"]
    for bank, methods in result["nominal_retention"].items():
        for method in ["nominal", "neutral_replan"] + SCORED_METHODS:
            r = methods[method]
            lines.append(f"| {BANK_LABELS[bank]} | {LABELS[method]} | {r['logical_nominal_sources']} | {r['nominal_executable_sources']} |")
    lines += ["", "Regression scores are unbounded estimates, neither clipped nor claimed to be calibrated probabilities. Relative score zero is an exact nominal reference, not a fitted intervention threshold.", "", "| Head | Score range | Outside natural label range | Sources with out-of-range scores |", "|---|---:|---:|---:|"]
    for method, row in result["regression_score_ranges"].items():
        lines.append(f"| {LABELS[method]} | [{row['min']:.8g}, {row['max']:.8g}] | {row['outside_natural_outcome_range_count']} / {row['logical_scores']} outside {row['natural_outcome_range']} | {row['sources_with_outside_range_scores']} / 64 |")
    lines += ["", "## Conditional concordance diagnostics", "", "Within each source, compare only candidate pairs with unequal empirical success counts; score ties receive half credit. Then average source concordances over informative sources. The reported diagnostic bootstrap resamples informative sources, not candidate pairs. This conditional subset is never used to filter the performance cohort. Half-to-half rows use privileged outcome labels and do not measure deployable scoring.", "", "| Bank | Score | Concordance, % [95% interval] | Informative / allocated sources | Unequal pairs | Outcome ties | Score ties on unequal pairs |", "|---|---|---:|---:|---:|---:|---:|"]
    for bank, value in s["banks"].items():
        for method in SCORED_METHODS + ["half_a_orders_half_b", "half_b_orders_half_a"]:
            row = value["diagnostics"][method]
            lines.append(f"| {BANK_LABELS[bank]} | {LABELS[method]} | {percent_interval(row['summary'])} | {row['informative_sources']} / {row['eligible_sources']} | {row['unequal_outcome_pairs']} | {row['outcome_ties']} | {row['score_ties_on_unequal_pairs']} |")
    u = s["banks"]["union"]
    lines += ["", f"In the union bank, {u['sources_with_unequal_candidate_counts']}/64 sources have unequal candidate success counts; {u['eligible_sources_all_futures_success']} sources succeed on all candidate–future positions and {u['eligible_sources_all_futures_failure']} fail on all. Relative-head conditional concordance is approximately 0.494, consistent with weak ordering information in this cohort.", "", "## Observed costs and fixed budgets", "", "The full-bank experiment scores 18 candidate chunks per head with canonical candidate batch size 1. The frozen policy uses 32 actor candidates per policy query. Each source has 11 recorded prefix/decision policy queries. Family-restricted results reuse the full bank; their isolated latency was not measured. Native inverse construction retains its fixed 80-iteration, 4,800-model-call, 120-second budget per attempted conversion; the planner retains its 80-iteration limit. These are construction-model calls, not additional scientific futures.", "", "| Recorded quantity across 64 sources | Total | Mean/source | Median/source | Range/source |", "|---|---:|---:|---:|---:|"]
    names = {"fresh_source_elapsed_seconds": "Source wall time, s", "prefix_seconds": "Prefix, s", "construction_and_scoring_seconds": "Construction + scoring, s", "outcome_evaluation_seconds": "Outcome evaluation, s", "recorded_native_continuation_queries": "Native continuation queries", "construction_model_predictor_calls": "Construction model calls", "unique_executable_chunks": "Unique executable chunks"}
    for key, name in names.items():
        row = c[key]
        lines.append(f"| {name} | {row['sum']:.3f} | {row['mean']:.3f} | {row['median']:.3f} | {row['min']:.3f}–{row['max']:.3f} |")
    lines += ["", f"Construction fallbacks: **{c['construction_fallback_slots_total']} logical slots** across the fresh cohort. Timing includes full-bank data collection; outcome time includes recorded replay/order checks. Construction and scoring were measured together, so this report does not infer separate learned-head latency or deployable speedups.", "", "Original GPU job 7603107 used **13,473 s** and failed after collection at the final whole-run hash-stability guard. CPU audit job 7619371 used **735 s**, completing **2026-12-07 12:52:19 EST**. Together they used **14,208 s (3 h 56 m 48 s)** of the 43,200-second cumulative ceiling. Collection finished at 12:06:57 EST. The original failed workflow remains preserved.", "", "## Verification and preserved failure", "", "The original final audit raised `Raw run changed during audit` after its own warnings were appended to `logs/workflow.log` inside the audited tree. A controlled reproduction established that mechanism; the original before-inventory was not retained, so the complete original changed-file set is not claimed. The original failed status was not rewritten.", "", "A separate CPU-only recovery reran the exact frozen auditor in the pinned Linux environment, with audit reports/logs outside the raw tree. It passed without any new scientific trials or changes to models, protocol, data, or numerical criteria. The recovery before/after inventories match. All **3,285** downloaded raw files exactly match the passed audit inventory.", "", f"Passed parent audit SHA-256: `{EXPECTED_AUDIT_SHA256}`.", "", "The audit reconstructs the recorded head equations, choices, causal locks, controller conversion, replay/order checks and statistics. Frozen encoder/predictor assets are hash-bound, not independently reimplemented. File locks and timestamps support recorded causal ordering, not tamper-proof attestation. The final training audit checks frozen arrays, ridge equations, heldout allocation/loss aggregation and regularization selection; its `independent_raw_files_checked` is 0 and it does not independently refit individual CV folds. The earlier training evidence remains separate.", "", "This local report builder rechecks the hashes of every raw record it reads, validates choice/score/outcome consistency and renders the passed parent statistics. Exact planner equations were checked in the pinned Linux audit; no exact macOS planner rerun is claimed. The embedded `statistics.scientific_verification_complete=false` correctly describes the narrower statistics-only subroutine. Full audit completion and local download authentication are recorded separately in `results.json.verification`.", ""]
    if v["publication_ready"]:
        lines += [f"A separate local statistical recomputation also passed; its receipt SHA-256 is `{v['separate_independent_statistical_crosscheck_sha256']}`. The complete receipt is embedded in `results.json`.", ""]
    else:
        lines += ["**Publication remains pending the separate local statistical recomputation receipt.** The passed full audit and authenticated download do not silently substitute for that additional check.", ""]
    lines += ["## Interpretation for policy-centered refinement", "", "The learned relative objective kept nominal on 11/64 union-bank sources, rescued 14 nominal failures and lost 20 nominal successes, improving six source means and worsening five. The net result is six fewer successful source–future positions than nominal. This does not establish a useful improvement from learning paired relative utility; nor does the small positive difference from the matched absolute head distinguish the two objectives at this precision.", "", "The bank contains some candidate opportunity: privileged opposite-half selection reaches 88.0859%, and optimistic same-bank hindsight reaches 89.4531%. Those diagnostics use outcome labels unavailable to deployment and do not establish a learned policy gain. Their modest gains and the many equal-outcome sources help explain why success against uniform alone would be insufficient evidence. The relevant criterion remains whether a frozen, pre-action selector improves the policy's own nominal action on fresh sources.", "", "Family restrictions describe the same frozen outcomes, with no post-hoc family choice, gate, threshold, optimizer or model tuning. Native path-bend selection is +0.78125 pp versus native union but −1.5625 pp versus nominal; both intervals include zero. This cohort supports an inconclusive result for deployable learned improvement, with material uncertainty in either direction.", "", "## Reproduction and artifacts", "", "[Point-estimate comparison](comparison.png) · [Vector comparison](comparison.svg) · [Full statistics and verification](results.json) · [Per-source choices, scores and outcomes](raw_predictions.json) · [Report builder](build_report.py) · [Artifact hashes](artifact-manifest.json)", "", "The plot intentionally shows point success percentages without visible confidence intervals; all reported intervals remain in this document and `results.json`. It includes all ten methods in all three banks and labels privileged diagnostics.", "", "Run the standalone builder with the pinned Python environment (NumPy and Matplotlib), passing the unchanged raw run and audit receipts:", "", "```sh", "OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \\", "  /path/to/pinned/python build_report.py \\", "  --raw-run /path/to/preserved/relative-refinement-2026-12-06 \\", "  --audit /path/to/passed/independent-audit.json \\", "  --download-verification /path/to/local-download-verification.json \\", "  --independent-statistics /path/to/passed/independent-statistics.json \\", "  --output /path/to/report", "```", "", "Omitting `--independent-statistics` creates an explicitly pending staging report. The builder writes only to the report output directory and never changes experiment inputs. `results.json` records exact input hashes, environment versions, the builder hash and verification scopes.", ""]
    (output / "RESULTS.md").write_text("\n".join(lines))


def render_plot(output, stats):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5, "svg.fonttype": "none", "svg.hashsalt": "dml-fresh64-comparison-v1", "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 7.3), sharey=True)
    fig.patch.set_facecolor("#ffffff")
    colors = {"nominal": "#25374a", "neutral_replan": "#6d7a87", "relative": "#007f7a", "absolute": "#436eb4", "native": "#6d7a87", "foresight": "#6d7a87", "fierce": "#6d7a87", "uniform_expected": "#6d7a87", "opposite_half_selector": "#b36b24", "same_bank_hindsight": "#b36b24"}
    positions = np.arange(len(METHODS))
    for ax, (bank_name, bank) in zip(axes, stats["banks"].items()):
        ax.set_facecolor("white")
        ax.set_xlim(77.5, 93)
        ax.set_xticks([80, 85, 90])
        ax.set_ylim(9.65, -.65)
        ax.grid(axis="x", color="#e8edf1", linewidth=.8)
        ax.set_axisbelow(True)
        ax.axhline(7.5, color="#dde4e9", lw=1)
        ax.axvline(stats["banks"]["union"]["methods"]["nominal"]["success"]["mean"] * 100, color="#aebac4", lw=.8, ls=(0, (3, 4)), zorder=0)
        for i, method in enumerate(METHODS):
            rate = bank["methods"][method]["success"]["mean"] * 100
            marker = "D" if method in ("opposite_half_selector", "same_bank_hindsight") else "o"
            ax.scatter([rate], [i], marker=marker, s=65 if method == "relative" else 46, color=colors[method], edgecolors="white", linewidth=.65, zorder=3)
            ax.text(rate + .36, i, f"{rate:.2f}%", va="center", fontsize=9.6, color=colors[method], fontweight="bold" if method == "relative" else "normal")
        ax.set_title(f"{BANK_LABELS[bank_name]}\n{bank['logical_candidate_count']} logical slots", loc="left", fontsize=12, fontweight="bold", pad=16, color="#25374a")
        ax.set_xlabel("Terminal success (%)", labelpad=10)
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_color("#b9c4cd")
        ax.tick_params(axis="y", length=0, pad=13)
    axes[0].set_yticks(positions, [LABELS[m] for m in METHODS])
    fig.suptitle("Frozen selectors on 64 fresh source states", x=.245, y=.965, ha="left", fontsize=18, color="#25374a", fontweight="bold")
    fig.text(.245, .907, "Eight paired futures per source · point estimates; confidence intervals in RESULTS.md", ha="left", fontsize=10.7, color="#5b6874")
    fig.text(.245, .058, "Dashed line: nominal policy (85.74%).  * Privileged outcome-label diagnostics, unavailable at deployment.", ha="left", fontsize=9.3, color="#5b6874")
    fig.text(.245, .028, "Opposite-half selection uses finite labels; same-bank hindsight is optimistic. No development states are pooled.", ha="left", fontsize=9.3, color="#5b6874")
    fig.subplots_adjust(left=.245, right=.985, top=.805, bottom=.15, wspace=.16)
    fig.savefig(output / "comparison.png", dpi=190, facecolor="white", metadata={"Software": "dml-fresh64-report"})
    fig.savefig(output / "comparison.svg", facecolor="white", metadata={"Date": None, "Creator": "dml-fresh64-report"})
    plt.close(fig)


if __name__ == "__main__":
    main()
