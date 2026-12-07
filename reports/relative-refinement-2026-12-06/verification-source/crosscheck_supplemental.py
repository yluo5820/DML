"""Recompute report-only learned-head contrasts directly from raw lane records."""
import os
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--run", type=Path, required=True)
p.add_argument("--report", type=Path, required=True)
p.add_argument("--output", type=Path, required=True)
a = p.parse_args()
assert not a.output.exists()
ids = list(range(69200, 69264))
banks = {"union": list(range(18)), "endpoint": list(range(10)), "path_bend": [0, 1, *range(10, 18)]}
methods = ("relative", "absolute", "native", "foresight", "fierce")
records = []
raw_checks = 0
for sid in ids:
    folder = a.run / "fresh" / str(sid)
    with np.load(folder / "executable-bank.npz", allow_pickle=False) as z:
        reps = z["representatives"]
    outcomes = np.empty((18, 8), dtype=np.int64)
    for rep in sorted(set(reps.tolist())):
        with np.load(folder / f"outcome-{rep:02d}.npz", allow_pickle=False) as z:
            lanes = [int(z[f"lane{j}_success"].any()) for j in range(8)]
        outcomes[reps == rep] = lanes
    with np.load(folder / "outcomes.npz", allow_pickle=False) as z:
        assert np.array_equal(outcomes, z["success"]), sid
        raw_checks += 1
    with np.load(folder / "scores.npz", allow_pickle=False) as z:
        scores = {name: z["scores_" + name].copy() for name in methods}
    records.append((outcomes, scores))
resamples = np.random.default_rng(2026120604).integers(0, 64, (10000, 64))
computed = {}
choices = {}
for bank, slots in banks.items():
    selected = {}
    choices[bank] = {}
    for name in methods:
        sign = -1 if name in ("foresight", "fierce") else 1
        indices = [slots[int(np.argmax(sc[name][slots] * sign))] for _, sc in records]
        choices[bank][name] = indices
        selected[name] = np.stack([records[i][0][choice] for i, choice in enumerate(indices)])
    computed[bank] = {}
    for head in ("relative", "absolute"):
        for base in ("native", "foresight", "fierce"):
            yy, bb = selected[head], selected[base]
            delta = (yy - bb).sum(axis=1) / 8
            computed[bank][head + "_minus_" + base] = {
                "mean": float(delta.mean()),
                "interval_95": np.quantile(delta[resamples].mean(axis=1), [0.025, 0.975]).tolist(),
                "source_values": delta.tolist(),
                "rescues": int(((yy == 1) & (bb == 0)).sum()),
                "lost_successes": int(((yy == 0) & (bb == 1)).sum()),
                "sources_improved": int((delta > 0).sum()),
                "sources_worsened": int((delta < 0).sum()),
                "sources_tied": int((delta == 0).sum()),
                "paired_source_future_positions": int(yy.size),
            }
# The report is only loaded after raw computation; no parent/producer import.
report = json.loads(a.report.read_text())
target = report["supplemental_paired_learned_head_comparisons"]
checks = []
assert set(target) == set(banks)
for bank, contrasts in computed.items():
    assert set(target[bank]) == set(contrasts)
    for name, values in contrasts.items():
        for key, actual in values.items():
            expected = target[bank][name][key]
            if key in ("mean", "source_values", "interval_95"):
                assert np.allclose(actual, expected, rtol=0, atol=1e-14), (bank, name, key, actual, expected)
            else:
                assert actual == expected, (bank, name, key, actual, expected)
            checks.append(f"{bank}/{name}/{key}")
result = {"passed": True, "scope": "All 18 supplemental head-versus-original-selector paired contrasts across all 3 banks, independently recomputed from raw per-executable lane outcomes and score argmax/argmin choices; 64 sources, 8 futures, 10000 paired source-bootstrap resamples with seed 2026120604. No project/auditor/producer imports, training or simulation.", "raw_outcome_consistency_checks": raw_checks, "statistical_checks": len(checks), "source_ids": ids, "bootstrap_seed": 2026120604, "bootstrap_draws": 10000, "comparison_atol": 1e-14, "report_sha256": hashlib.sha256(a.report.read_bytes()).hexdigest(), "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "report_path": str(a.report.resolve()), "raw_path": str(a.run.resolve()), "logical_choices": choices, "recomputed": computed, "checks_passed": checks}
a.output.write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps({k: result[k] for k in ("passed", "raw_outcome_consistency_checks", "statistical_checks", "report_sha256", "source_sha256")}))
