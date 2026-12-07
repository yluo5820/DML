"""Adversarial checks for independent candidate-size verification."""
from copy import deepcopy
import itertools

import numpy as np
import pytest

import audit_candidate_set_size as audit


def record(source=69100):
    return {"source": source, "early_success": False, "outcomes": [[bool((slot + future) % 3) for future in range(8)] for slot in range(18)], "scores": {"native": [float(slot) for slot in range(18)], "foresight": [float(slot) for slot in range(18)], "fierce": [float(-slot) for slot in range(18)]}, "representatives": list(range(18))}


def result_fixture():
    rows = [record(69100), record(69101)]
    rows[1]["outcomes"][17] = [True] * 8
    draws = [[0, 0], [0, 1], [1, 0], [1, 1]]
    expected = audit.recompute(rows, draws)
    result = {**deepcopy(expected), "schema": "dml-candidate-set-size-v1", "source_ids": [69100, 69101], "sources": 2, "futures": 8}
    return result, expected


def test_all_permutations_are_nested_balanced_and_equally_represented():
    paths = audit.independent_paths()
    assert len(paths) == 24
    for size_index, size in enumerate(audit.SIZES):
        counts = {}
        for path in paths:
            slots = path["subsets"][size_index]
            assert len(slots) == size
            assert slots[:2] == [0, 1]
            if size_index:
                assert set(path["subsets"][size_index - 1]) < set(slots)
            counts[tuple(slots)] = counts.get(tuple(slots), 0) + 1
        expected = {tuple(sorted([0, 1] + [slot for b in blocks for slot in audit.BLOCKS[b]])) for blocks in itertools.combinations(range(4), size_index)}
        assert set(counts) == expected
        assert set(counts.values()) == {24 // len(expected)}


def test_reference_selects_on_opposite_half_only():
    row = record()
    row["outcomes"] = [[False] * 8 for _ in range(18)]
    row["outcomes"][0] = [False] * 4 + [True] * 4
    row["outcomes"][1] = [True] * 4 + [False] * 4
    value = audit.evaluate_source(row, [0, 1])
    assert value["choices"]["opposite_half_selector"] == [1, 0]
    assert value["future_values"]["opposite_half_selector"] == [0.0] * 8
    assert value["loss_counts"]["opposite_half_selector"] == 4


def test_ties_use_earliest_global_slot_and_uniform_keeps_duplicates():
    row = record()
    row["scores"]["native"] = [0.0] * 18
    row["scores"]["native"][8] = row["scores"]["native"][16] = 1.0
    assert audit.evaluate_source(row, [0, 1, 8, 9, 16, 17])["choices"]["native"] == 8
    row["outcomes"] = [[True] * 8 for _ in range(18)]
    row["outcomes"][0] = row["outcomes"][1] = [False] * 8
    row["representatives"][1] = 0
    value = audit.evaluate_source(row, [0, 1, 2, 3, 10, 11])
    assert value["success_numerators"]["uniform_expected"] == 32
    assert value["denominators"]["uniform_expected"] == 48
    assert value["distinct_executable_candidates"] == 5
    assert value["success"]["uniform_expected"] == pytest.approx(2 / 3)


def test_early_success_forces_zero_and_retains_all_future_utilities():
    row = record()
    row["early_success"] = True
    row["outcomes"] = [[True] * 8 for _ in range(18)]
    value = audit.evaluate_source(row, [0, 1, 8, 9, 16, 17])
    assert all(value["choices"][name] == 0 for name in ["nominal", "native", "foresight", "fierce"])
    assert value["choices"]["opposite_half_selector"] == [0, 0]
    assert all(value["success"][name] == 1 for name in audit.METHODS)
    assert not any(value["rescue_counts"].values())
    assert not any(value["loss_counts"].values())


def test_bank_dedup_uses_bytes_and_rejects_corruption():
    commands = np.zeros((18, 6, 7), np.float32)
    commands[1, 0, 0] = -0.0  # Equal numerically, different executable bytes.
    reps = np.array([0, 1] + [0] * 16)
    outcomes = np.ones((18, 8), dtype=bool)
    scores = {name: np.zeros(18) for name in ("native", "foresight", "fierce")}
    assert audit.check_bank(outcomes, scores, commands, reps) == reps.tolist()
    with pytest.raises(ValueError, match="representative"):
        audit.check_bank(outcomes, scores, commands, np.zeros(18, dtype=int))
    outcomes[2, 0] = False
    with pytest.raises(ValueError, match="Duplicate command outcomes"):
        audit.check_bank(outcomes, scores, commands, reps)
    outcomes[2, 0] = True
    scores["native"][2] = 0.1
    with pytest.raises(ValueError, match="Duplicate command scores"):
        audit.check_bank(outcomes, scores, commands, reps)


def test_scalar_bootstrap_has_source_denominator_and_linear_percentiles():
    value = audit.exact_summary([0, 8], 8, [[0, 0], [0, 1], [1, 0], [1, 1]])
    assert value["mean"] == 0.5
    assert value["interval_95"] == pytest.approx([0.0375, 0.9625])
    assert value["source_values"] == [0.0, 1.0]


def test_uncorrupted_result_passes():
    result, expected = result_fixture()
    audit.validate_result(result, expected, [69100, 69101])


@pytest.mark.parametrize("corruption", ["mean", "interval", "source_numerator", "denominator", "future_denominator", "subset", "choice", "cross_half", "rescue", "contrast"])
def test_corrupted_results_are_rejected(corruption):
    result, expected = result_fixture()
    method = result["sizes"]["6"]["methods"]["native"]
    subset = result["source_records"][0]["sizes"]["6"]["subsets"][0]
    if corruption == "mean":
        method["success"]["mean"] += 0.01
    elif corruption == "interval":
        method["success"]["interval_95"][0] += 0.01
    elif corruption == "source_numerator":
        method["success"]["source_numerators"][0] += 1
    elif corruption == "denominator":
        method["success"]["source_denominator"] //= 2
    elif corruption == "future_denominator":
        result["futures"] = 4
    elif corruption == "subset":
        subset["slots"][2] = 4
    elif corruption == "choice":
        subset["choices"]["native"] = 0
    elif corruption == "cross_half":
        subset["choices"]["opposite_half_selector"][0] = 17
    elif corruption == "rescue":
        method["expected_rescues_vs_nominal"] += 1
    else:
        result["contrasts"]["full18_minus_small6"]["native"]["mean"] += 0.01
    with pytest.raises(ValueError):
        audit.validate_result(result, expected, [69100, 69101])
