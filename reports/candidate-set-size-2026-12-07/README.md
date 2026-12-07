# Candidate-set size analysis

Implemented and independently verified using the completed policy-refinement data. [Findings and figure](RESULTS.md) compare the three frozen learned selectors, nominal, uniform expected and a privileged opposite-half outcome reference at 2/6/10/14/18 logical candidate slots. All 24 balanced expansion orders are averaged within each of the 32 states. No new simulation, training or relative-head evaluation was performed.

This is exploratory existing-data analysis. The original primary remains unchanged, and the fresh64 comparison is a separate queued experiment.

## Reproduce

Use a new output directory to preserve prior artifacts. From the DML checkout:

```sh
export PYTHONPATH=src:scripts
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=/Users/yluo/Downloads/Projects/DML/runs/mulligan-reference-2026-11-01/source/.venv/bin/python
RAW=/Users/yluo/Downloads/Projects/DML/runs/policy-refinement-2026-12-06-download-7595720/run
AUDIT=/Users/yluo/Downloads/Projects/DML/runs/policy-refinement-2026-12-06-verified-audit-7601711/independent-audit.json
PROTOCOL=reports/candidate-set-size-2026-12-07/protocol.json
OUT=/Users/yluo/Downloads/Projects/DML/runs/candidate-set-size-reproduction
"$PY" scripts/analyze_candidate_set_size.py --run "$RAW" --audit "$AUDIT" --protocol "$PROTOCOL" --output "$OUT"
"$PY" scripts/audit_candidate_set_size.py --run "$RAW" --parent-audit "$AUDIT" --protocol "$PROTOCOL" --results "$OUT/results.json" --report "$OUT/verification.json"
```

[Analysis](../../scripts/analyze_candidate_set_size.py) · [Independent auditor](../../scripts/audit_candidate_set_size.py) · [Protocol](protocol.json) · [Verification](verification.json). Large raw banks remain in their original ignored run directory; the report contains compact results and exportable figures.
