# Local audit portability record

The completed experiment and its fixed checkout were not modified. The original archived code remains revision `f37b60e9f1318cf84b54dc60e2169f23c5d3bd6e`; all code, input, model and outcome hashes passed.

1. The first downloaded audit stopped because `inputs.json` stores resolved paths. The policy asset resolves through the cluster's shared `artifacts` link, and model inputs through a home-storage link, outside the fixed checkout. Explicit `--remote-assets` and `--remote-bundle` aliases now locate those local bytes. Their original SHA256 checks remain mandatory. The links were independently confirmed over the shared SSH session. No arbitrary basename matching or hash bypass was added.
2. The second audit stopped at exact reconstruction of an action rotation. Inspection of all 128 sources found one affected source, **29001**, at chunk row 4: rotation-coordinate differences were 2.220446049250313e-16, 4.440892098500626e-16, and 2.7755575615628914e-17 radians. Every other source was bit-identical; positions and gripper commands were bit-identical everywhere. Both environments use NumPy 1.26.4 and SciPy 1.12.0, but execute on x86 and ARM.
3. The explicit `--portable-actions` audit path verifies independent local rotation reconstruction within **1e-14 radians** (zero relative tolerance), checks unchanged rotation/gripper inputs in every candidate, and uses the recorded nominal rotation for the subsequent **exact equality** checks against every recorded branch command. Exact simulator preflight and reversed-order trace comparisons remain unchanged. The original same-platform collector check already passed at zero tolerance. Thus numerical cross-platform reconstruction is distinguished from exact identity of collected commands and replay evidence.

Attempt 003 passed. No model selection, outcome calculation, missing-source rule, scientific comparison, or bootstrap rule changed. All failed logs are retained. The auditor's original strict behavior remains the default; the portable path must be explicitly requested.

Reproduction from the project directory:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/audit_geometry_fresh.py \
  --run runs/geometry-fresh-2026-11-01-cluster \
  --report reports/geometry-fresh-2026-11-01 \
  --remote-assets /storage/ice1/9/8/yluo432/dml-pilot/artifacts \
  --remote-bundle /home/hice1/yluo432/dml-inputs/geometry-fresh-2026-11-01 \
  --portable-actions
```

The machine-readable [verification receipt](independent-verification.json) records the observed reconstruction errors and exact replay checks. Original result artifact hashes apply to the unchanged files under `evaluation/`; the readable `RESULTS.md` adds interpretation and tables.
