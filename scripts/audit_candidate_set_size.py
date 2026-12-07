"""Independent scalar audit of the frozen offline candidate-set-size analysis.

Only authenticated recorded scores and outcomes are read. This module imports
neither the result producer nor simulation, model, or training code.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np


PROTOCOL_SHA256 = "276e00e4a744d988d426d359b3be7ce058ced9488d11b7ece47d2e984233c1eb"
PARENT_SHA256 = "0c0669eb528c34ed69c7bde1fc11b6238e4ac15e6b66e24a9506ff8a35b21876"
SOURCE_IDS = list(range(69100, 69132))
FUTURE_IDS = list(range(100, 108))
BLOCKS = [[2, 3, 10, 11], [4, 5, 12, 13], [6, 7, 14, 15], [8, 9, 16, 17]]
SIZES = [2, 6, 10, 14, 18]
METHODS = ["nominal", "native", "foresight", "fierce", "uniform_expected", "opposite_half_selector"]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def validate_protocol(protocol):
    """Fail closed on every selection, denominator, and resampling decision."""
    exact = {
        "schema": "dml-refinement-candidate-size-protocol-v1",
        "status": "exploratory_existing_data",
        "prior_results_seen": True,
        "parent_audit_sha256": PARENT_SHA256,
        "parent_revision": "8d005843db0925ff54c25e8fca4550c6b1a4a5bb",
        "source_ids": SOURCE_IDS,
        "future_ids": FUTURE_IDS,
        "excluded_development_ids": list(range(69000, 69008)),
        "fixed_controls": [0, 1],
        "candidate_counts": SIZES,
        "blocks": BLOCKS,
        "nested_block_orders": [list(order) for order in itertools.permutations(range(4))],
        "methods": METHODS,
        "ties": "earliest_global_logical_slot",
        "scorers": {"native": "maximize_minimum_Q", "foresight": "minimize_risk", "fierce": "minimize_risk"},
        "bootstrap": {"unit": "source_after_averaging_subset_orders_and_futures", "draws": 10000, "seed": 2026120701, "interval": 0.95},
        "comparisons": ["each_size_versus_nominal", "full18_minus_small6", "adjacent_size_changes"],
        "primary_parent_result_unchanged": True,
        "new_simulator_trials": 0,
        "training": False,
        "new_relative_absolute_heads_included": False,
    }
    for key, value in exact.items():
        require(protocol.get(key) == value, "Frozen protocol mismatch: " + key)
    for key, value in {
        "outcome_reference": "Maximize observed success count using only futures100-103, evaluate104-107; reverse the selection/evaluation halves; average all8. Earliest global slot breaks ties. Privileged finite-label diagnostic, not oracle.",
        "early_success": "retain every source with utility1; force choice0; excluded only from conditional diagnostics",
        "duplicate_commands": "validate bit-exact command representatives and equal duplicate scores/outcomes; retain logical slot weights; report average distinct executable candidates",
    }.items():
        require(protocol.get(key) == value, "Frozen protocol mismatch: " + key)


def check_bank(outcomes, scores, commands, representatives):
    """Recover deduplication by raw command bytes, without producer helpers."""
    require(outcomes.shape == (18, 8) and outcomes.dtype == np.bool_, "Outcome shape/dtype must be 18 by 8 binary")
    require(commands.shape == (18, 6, 7) and commands.dtype == np.float32, "Executable command shape/dtype")
    require(np.isfinite(commands).all(), "Nonfinite executable commands")
    require(representatives.shape == (18,) and np.issubdtype(representatives.dtype, np.integer), "Representative shape/dtype")
    for name in ("native", "foresight", "fierce"):
        require(scores[name].shape == (18,) and np.isfinite(scores[name]).all(), "Score shape/finite: " + name)
    seen = {}
    recovered = []
    for slot in range(18):
        key = commands[slot].tobytes(order="C")
        representative = seen.setdefault(key, slot)
        recovered.append(representative)
        require(int(representatives[slot]) == representative, "Bit-exact earliest command representative: slot " + str(slot))
        require(np.array_equal(outcomes[slot], outcomes[representative]), "Duplicate command outcomes differ")
        for name in scores:
            require(scores[name][slot] == scores[name][representative], "Duplicate command scores differ: " + name)
    return recovered


def load_authenticated(run, parent_path, protocol):
    """Authenticate every consumed file against the immutable parent audit."""
    validate_protocol(protocol)
    run = Path(run)
    require(sha256(parent_path) == PARENT_SHA256, "Parent audit SHA256 mismatch")
    parent = read_json(parent_path)
    require(parent.get("passed") is True and parent.get("scientific_verification_complete") is True, "Parent scientific audit did not pass")
    require(parent["allocated_sources"]["fresh"] == SOURCE_IDS, "Parent source denominator")
    require(parent["paired_futures"]["fresh"] == FUTURE_IDS, "Parent future denominator")
    require(sorted(int(p.name) for p in (run / "fresh").iterdir() if p.is_dir()) == SOURCE_IDS, "Complete fresh IDs, without additions or replacements")
    inventory = parent["raw_inventory"]
    authenticated = {}

    def file(name):
        require(name in inventory, "Raw file missing from parent inventory: " + name)
        path = run / name
        digest = sha256(path)
        require(digest == inventory[name], "Raw SHA256 mismatch: " + name)
        authenticated[name] = digest
        return path

    file("protocol.json")
    run_lock = read_json(file("run-lock.json"))
    require(run_lock["config_sha256"] == parent["config_sha256"], "Parent canonical configuration identity")
    require(run_lock["dml_revision"] == protocol["parent_revision"], "Frozen parent revision")
    completion = read_json(file("collection-complete.json"))
    require(completion["collection_complete"] is True and completion["all_allocated_ids"]["fresh"] == SOURCE_IDS, "Complete raw cohort receipt")
    parent_sources = {row["source"]: row for row in parent["source_evidence"]["fresh"]}
    require(sorted(parent_sources) == SOURCE_IDS, "Complete parent evidence IDs")
    records = []
    for source in SOURCE_IDS:
        prefix = "fresh/" + str(source) + "/"
        receipt = read_json(file(prefix + "complete.json"))
        prefix_receipt = read_json(file(prefix + "prefix/complete.json"))
        require(receipt["source"] == source and receipt["role"] == "fresh" and receipt["complete"] is True and receipt["allocated"] is True, "Source completion identity")
        require(receipt["futures"] == FUTURE_IDS and receipt["logical_slots"] == 18, "Source future/logical-slot denominator")
        require(receipt["config_sha256"] == parent["config_sha256"], "Source raw protocol identity")
        early = receipt["early_success"]
        require(type(early) is bool and early == parent_sources[source]["early_success"] == prefix_receipt["early_success"], "Early-success identity")
        with np.load(file(prefix + "outcomes.npz"), allow_pickle=False) as archive:
            outcomes = archive["success"].copy()
        if early:
            require(outcomes.shape == (18, 8) and outcomes.dtype == np.bool_ and outcomes.all(), "Early sources retain utility one")
            records.append({"source": source, "early_success": True, "outcomes": outcomes.tolist(), "scores": {name: [0.0] * 18 for name in ("native", "foresight", "fierce")}, "representatives": [0] * 18})
            continue
        with np.load(file(prefix + "scores.npz"), allow_pickle=False) as archive:
            scores = {name: archive["scores_" + name].copy() for name in ("native", "foresight", "fierce")}
            require(np.array_equal(scores["native"], np.min(archive["native_q_members"], axis=1)), "Native score is minimum critic member")
        with np.load(file(prefix + "executable-bank.npz"), allow_pickle=False) as archive:
            commands = archive["commands"].copy()
            representatives = archive["representatives"].copy()
        recovered = check_bank(outcomes, scores, commands, representatives)
        lock = read_json(file(prefix + "choice-lock.json"))
        require(lock["source"] == source and lock["role"] == "fresh" and lock["futures"] == FUTURE_IDS, "Choice-lock source/futures")
        require(lock["logical_slots"] == list(range(18)) and lock["representatives"] == recovered, "Choice-lock logical slots/representatives")
        require(receipt["unique_executable_chunks"] == len(set(recovered)) == parent_sources[source]["unique_commands"], "Distinct executable count")
        for name in ("native", "foresight", "fierce"):
            selected = min(range(18), key=lambda i: ((-1 if name == "native" else 1) * float(scores[name][i]), i))
            require(lock["choices"][name] == selected == parent_sources[source]["choices"][name], "Parent full-bank choice: " + name)
        records.append({"source": source, "early_success": False, "outcomes": outcomes.tolist(), "scores": {name: values.tolist() for name, values in scores.items()}, "representatives": recovered})
    return records, authenticated


def independent_paths():
    """Construct every nested path directly from the fixed four blocks."""
    paths = []
    for order in itertools.permutations(range(4)):
        sizes = []
        for included in range(5):
            slots = [0, 1]
            for block in order[:included]:
                slots.extend(BLOCKS[block])
            sizes.append(sorted(slots))
        paths.append({"order": list(order), "subsets": sizes})
    return paths


def evaluate_source(record, slots):
    """Scalar choices, future utilities and paired gains for one fixed subset."""
    require(slots == sorted(set(slots)) and slots[:2] == [0, 1], "Sorted unique subset with both controls")
    outcomes = record["outcomes"]
    early = record["early_success"]
    selected = {}
    values = {}
    for method in METHODS:
        if method == "uniform_expected":
            selected[method] = None
            values[method] = [1.0 if early else sum(int(outcomes[slot][future]) for slot in slots) / len(slots) for future in range(8)]
        elif method == "opposite_half_selector":
            forward = 0 if early else min(slots, key=lambda slot: (-sum(int(outcomes[slot][future]) for future in range(4)), slot))
            reverse = 0 if early else min(slots, key=lambda slot: (-sum(int(outcomes[slot][future]) for future in range(4, 8)), slot))
            selected[method] = [forward, reverse]
            values[method] = [1.0 if early else float(outcomes[reverse if future < 4 else forward][future]) for future in range(8)]
        else:
            choice = 0 if early or method == "nominal" else min(slots, key=lambda slot: ((-1 if method == "native" else 1) * record["scores"][method][slot], slot))
            selected[method] = choice
            values[method] = [1.0 if early else float(outcomes[choice][future]) for future in range(8)]
    nominal = values["nominal"]
    numerators = {}
    rescue_counts = {}
    loss_counts = {}
    denominators = {}
    for method in METHODS:
        denominators[method] = 8 * (len(slots) if method == "uniform_expected" else 1)
        if method == "uniform_expected":
            numerators[method] = sum(1 if early else int(outcomes[slot][future]) for slot in slots for future in range(8))
            rescue_counts[method] = sum(int((1 - nominal[future]) * (1 if early else int(outcomes[slot][future]))) for slot in slots for future in range(8))
            loss_counts[method] = sum(int(nominal[future] * (0 if early else 1 - int(outcomes[slot][future]))) for slot in slots for future in range(8))
        else:
            numerators[method] = sum(int(value) for value in values[method])
            rescue_counts[method] = sum(int((1 - nominal[future]) * values[method][future]) for future in range(8))
            loss_counts[method] = sum(int(nominal[future] * (1 - values[method][future])) for future in range(8))
    return {
        "success_numerators": numerators,
        "denominators": denominators,
        "rescue_counts": rescue_counts,
        "loss_counts": loss_counts,
        "choices": selected,
        "future_values": values,
        "success": {method: sum(values[method]) / 8 for method in METHODS},
        "rescues": {method: sum((1 - nominal[future]) * values[method][future] for future in range(8)) for method in METHODS},
        "lost_successes": {method: sum(nominal[future] * (1 - values[method][future]) for future in range(8)) for method in METHODS},
        "distinct_executable_candidates": len({record["representatives"][slot] for slot in slots}),
    }


def percentile_linear(values, probability):
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def scalar_summary(values, draws):
    """The RNG supplies source IDs; all aggregation and quantiles are scalar."""
    values = [float(value) for value in values]
    require(len(values) > 0 and all(math.isfinite(value) for value in values), "Finite nonempty source values")
    boot = [math.fsum(values[int(index)] for index in draw) / len(values) for draw in draws]
    return {"mean": math.fsum(values) / len(values), "interval_95": [percentile_linear(boot, 0.025), percentile_linear(boot, 0.975)], "source_values": values}


def compare(actual, expected, where="result", tolerance=2e-12):
    """Compare typed structure and all numeric leaves; reject missing fields."""
    if isinstance(expected, dict):
        require(isinstance(actual, dict), where + " must be an object")
        for key, value in expected.items():
            require(key in actual, where + ": missing " + key)
            compare(actual[key], value, where + "." + key, tolerance)
    elif isinstance(expected, list):
        require(isinstance(actual, list) and len(actual) == len(expected), where + " length/denominator mismatch")
        for index, (found, wanted) in enumerate(zip(actual, expected)):
            compare(found, wanted, where + "[" + str(index) + "]", tolerance)
    elif isinstance(expected, float):
        require(type(actual) in (float, int) and math.isfinite(actual) and abs(actual - expected) <= tolerance, where + " numerical mismatch")
    else:
        require(type(actual) is type(expected) and actual == expected, where + " mismatch")


def exact_summary(numerators, denominator, draws, paired=False):
    require(type(denominator) is int and denominator > 0, "Positive integer source denominator")
    require(all(type(value) is int for value in numerators), "Integer source numerators")
    result = scalar_summary([value / denominator for value in numerators], draws)
    result.update(source_numerators=numerators, source_denominator=denominator)
    if paired:
        result.update(sources_improved=sum(value > 0 for value in numerators), sources_worsened=sum(value < 0 for value in numerators), sources_tied=sum(value == 0 for value in numerators))
    return result


def difference_summary(left, right, draws):
    denominator = left["source_denominator"] * right["source_denominator"]
    numerators = [a * right["source_denominator"] - b * left["source_denominator"] for a, b in zip(left["source_numerators"], right["source_numerators"])]
    return exact_summary(numerators, denominator, draws, paired=True)


def recompute(records, draws):
    """Independent all-permutation implementation; no producer imports."""
    paths = independent_paths()
    sizes = {}
    source_records = []
    totals = {str(size): {method: [] for method in METHODS} for size in SIZES}
    rescues = {str(size): {method: 0 for method in METHODS} for size in SIZES}
    losses = {str(size): {method: 0 for method in METHODS} for size in SIZES}
    uniques = {str(size): [] for size in SIZES}
    unique_limits = {str(size): [] for size in SIZES}
    for record in records:
        source_record = {"source": record["source"], "early_success": record["early_success"], "representatives": record["representatives"], "sizes": {}}
        for size_index, size in enumerate(SIZES):
            key = str(size)
            # All 24 nested orders are evaluated independently, including repeats.
            evaluated = [(path["subsets"][size_index], evaluate_source(record, path["subsets"][size_index])) for path in paths]
            unique_records = {}
            for slots, value in evaluated:
                entry = {
                    "slots": slots,
                    "choices": {method: value["choices"][method] for method in METHODS if method != "uniform_expected"},
                    "success_numerators": value["success_numerators"],
                    "denominators": value["denominators"],
                    "rescues": value["rescue_counts"],
                    "losses": value["loss_counts"],
                    "unique_executables": value["distinct_executable_candidates"],
                }
                slots_key = tuple(slots)
                if slots_key in unique_records:
                    compare(unique_records[slots_key], entry, "Repeated nested path")
                unique_records[slots_key] = entry
            # Global logical-slot order induces the same lexicographic block-combination order.
            ordered = [unique_records[slots] for slots in sorted(unique_records)]
            source_record["sizes"][key] = {"subsets": ordered}
            for method in METHODS:
                totals[key][method].append(sum(value["success_numerators"][method] for _, value in evaluated))
                rescues[key][method] += sum(value["rescue_counts"][method] for _, value in evaluated)
                losses[key][method] += sum(value["loss_counts"][method] for _, value in evaluated)
            uniques[key].append(sum(value["distinct_executable_candidates"] for _, value in evaluated) / 24)
            unique_limits[key].extend(value["distinct_executable_candidates"] for _, value in evaluated)
        source_records.append(source_record)
    for size_index, size in enumerate(SIZES):
        key = str(size)
        distinct = math.comb(4, size_index)
        methods = {}
        for method in METHODS:
            factor = size if method == "uniform_expected" else 1
            methods[method] = {"success": exact_summary(totals[key][method], 24 * 8 * factor, draws), "expected_rescues_vs_nominal": rescues[key][method] / (24 * factor), "expected_lost_successes_vs_nominal": losses[key][method] / (24 * factor)}
        for method in METHODS:
            methods[method]["versus_nominal"] = difference_summary(methods[method]["success"], methods["nominal"]["success"], draws)
        sizes[key] = {"candidate_count": size, "distinct_subsets": distinct, "order_multiplicity": 24 // distinct, "methods": methods, "unique_executables": {"source_values": uniques[key], "mean": math.fsum(uniques[key]) / len(records), "min": min(unique_limits[key]), "max": max(unique_limits[key])}}
    contrasts = {"full18_minus_small6": {}, "adjacent": {}}
    for method in METHODS:
        contrasts["full18_minus_small6"][method] = difference_summary(sizes["18"]["methods"][method]["success"], sizes["6"]["methods"][method]["success"], draws)
    for small, large in zip(SIZES[:-1], SIZES[1:]):
        contrasts["adjacent"][str(large) + "_minus_" + str(small)] = {method: difference_summary(sizes[str(large)]["methods"][method]["success"], sizes[str(small)]["methods"][method]["success"], draws) for method in METHODS}
    return {"source_records": source_records, "sizes": sizes, "contrasts": contrasts}


def validate_result(result, expected, source_ids):
    compare(result, {"schema": "dml-candidate-set-size-v1", "source_ids": source_ids, "sources": len(source_ids), "futures": 8})
    require(set(result["sizes"]) == set(map(str, SIZES)), "Complete candidate-size set")
    require(set(result["contrasts"]) == {"full18_minus_small6", "adjacent"}, "Complete contrasts")
    for size in SIZES:
        require(set(result["sizes"][str(size)]["methods"]) == set(METHODS), "Complete method set")
    compare(result, expected)


def audit(run, parent_audit, protocol_path, results_path, report=None):
    protocol_path, results_path = Path(protocol_path), Path(results_path)
    require(sha256(protocol_path) == PROTOCOL_SHA256, "Frozen analysis protocol SHA256 mismatch")
    protocol = read_json(protocol_path)
    records, input_hashes = load_authenticated(run, parent_audit, protocol)
    result = read_json(results_path)
    compare(result, {"protocol_sha256": sha256(protocol_path), "parent_audit_sha256": PARENT_SHA256, "bootstrap": protocol["bootstrap"]})
    # Use one common source-resampling design across all paired quantities.
    draws = np.random.default_rng(2026120701).integers(0, len(records), size=(10000, len(records))).tolist()
    expected = recompute(records, draws)
    validate_result(result, expected, SOURCE_IDS)
    compare(result, {"exploratory": True, "prior_results_seen": True, "new_simulator_trials": 0, "training": False, "original_primary_unchanged": True, "full18_parent_reproduction_passed": True, "early_successes": sum(record["early_success"] for record in records)})
    producer_inputs = {key: value for key, value in input_hashes.items() if key.startswith("fresh/") and key.rsplit("/", 1)[-1] in {"complete.json", "choice-lock.json", "executable-bank.npz", "scores.npz", "outcomes.npz"} and "/prefix/" not in key}
    require(result["input_hashes"] == producer_inputs, "Exact producer authenticated input inventory")
    parent = read_json(parent_audit)
    parent_methods = parent["statistics"]["fresh"]["banks"]["union"]["methods"]
    for method in METHODS:
        compare(expected["sizes"]["18"]["methods"][method]["success"]["source_values"], parent_methods[method]["success"]["source_values"], "Full-bank parent reproduction: " + method)
    for name, digest in input_hashes.items():
        require(sha256(Path(run) / name) == digest, "Raw input changed during audit: " + name)
    root = Path(__file__).resolve().parents[1]
    compare(result, {"script_sha256": sha256(root / "scripts/analyze_candidate_set_size.py"), "validation_dependency_sha256": sha256(root / "scripts/audit_policy_refinement.py")})
    audit_result = {
        "schema": "dml-candidate-set-size-independent-audit-v1",
        "passed": True,
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "Independent scalar recomputation of the offline candidate-size analysis; parent audit supplies previously verified execution and frozen-model provenance.",
        "protocol_sha256": sha256(protocol_path),
        "parent_audit_sha256": PARENT_SHA256,
        "results_sha256": sha256(results_path),
        "verifier_sha256": sha256(__file__),
        "authenticated_input_hashes": input_hashes,
        "source_ids": SOURCE_IDS,
        "future_ids": FUTURE_IDS,
        "sources": len(records),
        "early_successes": sum(record["early_success"] for record in records),
        "checks": {
            "all_allocated_fresh_ids_and_futures": True,
            "raw_sha256_against_parent_audit": True,
            "bit_exact_command_representatives": True,
            "duplicate_score_outcome_equality": True,
            "all_24_nested_paths": True,
            "earliest_global_logical_ties": True,
            "opposite_half_selection_and_evaluation": True,
            "per_source_integer_numerators_and_denominators": True,
            "means_and_source_bootstrap_intervals": True,
            "paired_rescues_and_lost_successes": True,
            "full18_minus_small6_and_adjacent_contrasts": True,
        },
        "new_simulator_trials": 0,
        "training": False,
    }
    if report is not None:
        report = Path(report)
        report.parent.mkdir(parents=True, exist_ok=True)
        with report.open("x") as stream:
            json.dump(audit_result, stream, indent=2, allow_nan=False)
            stream.write("\n")
    return audit_result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "parent-audit", "protocol", "results", "report"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.run, args.parent_audit, args.protocol, args.results, args.report)
    print(json.dumps({"passed": result["passed"], "sources": result["sources"], "report": str(args.report)}))


if __name__ == "__main__":
    main()
