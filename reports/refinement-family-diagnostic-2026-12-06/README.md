# Refinement-family diagnostic

Implemented and independently verified December 6, 2026. This is the first follow-up to the [completed policy-centered refinement pilot](../policy-refinement-pilot-2026-12-01/RESULTS.md). It uses its existing data; it is not a new learned policy or simulator experiment.

**Question:** do the scores discard useful candidates within each refinement family, or mainly choose poorly between the two families?

For each frozen scorer, retain its best endpoint-shift candidate and best path-bend candidate, with the original nominal/neutral controls still eligible in both families. A privileged diagnostic selects between these two using one half of the recorded futures and evaluates on the other half, then swaps. Separately, it makes outcome-informed choices within each complete family. Global earliest-slot ties, duplicate commands, early-success denominators and every allocated state are preserved.

[Findings](RESULTS.md) show larger observed losses within endpoint ranking than gains from choosing between two score-selected winners. All new comparisons are explicitly exploratory: the parent results were already seen before this protocol was written. The original pilot primary and all prior findings remain unchanged.

## Files

- [Protocol](protocol.json): recorded before running the new comparisons; not a confirmatory preregistration.
- [Results](results.json): both cohorts, all three scorers, per-source choices/outcomes, paired contrasts and intervals.
- [Independent verification](verification.json) and [negative controls](negative-control-verification.json).
- [Analysis implementation](../../scripts/diagnose_refinement_families.py), [independent scalar auditor](../../scripts/audit_refinement_family_diagnostic.py), [tests](../../tests/test_refinement_family_diagnostic.py).
- [Next experiment](NEXT_EXPERIMENT.md): concrete replication design; not submitted.

## Reproduce locally

From the DML root, use the existing reference Python environment. Choose a **new** output directory; commands refuse to overwrite previous results.

```sh
export PYTHONPATH=src:scripts
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=runs/mulligan-reference-2026-11-01/source/.venv/bin/python
RAW=runs/policy-refinement-2026-12-06-download-7595720/run
AUDIT=runs/policy-refinement-2026-12-06-verified-audit-7601711/independent-audit.json
PROTOCOL=reports/refinement-family-diagnostic-2026-12-06/protocol.json
OUT=runs/refinement-family-diagnostic-reproduction
"$PY" scripts/diagnose_refinement_families.py \
  --run "$RAW" --audit "$AUDIT" --protocol "$PROTOCOL" --output "$OUT"
"$PY" scripts/audit_refinement_family_diagnostic.py \
  --run "$RAW" --parent-audit "$AUDIT" --protocol "$PROTOCOL" \
  --results "$OUT/results.json" --output "$OUT/verification.json"
"$PY" -m pytest -q tests/test_refinement_family_diagnostic.py tests/test_policy_refinement_audit.py
```

Raw banks and the large parent audit remain in ignored local run directories; Git contains the compact diagnostic and provenance. The exact passed parent audit hash is `0c0669eb528c34ed69c7bde1fc11b6238e4ac15e6b66e24a9506ff8a35b21876`. Original recorded choices, models, controller conversion and simulation files were read only.

Bootstrap intervals resample sources, with 10,000 draws and seed 2026120602. The 32 fresh states are the independent sampling units; their eight continuations are nested. Development has eight separate states and four futures each. There were no early successes in either actual cohort, but both implementations and the tests preserve them when present.

No family gate was trained from these evaluation outcomes. Outcome-informed gates are privileged diagnostics, and their residual gaps are not additive causal attribution or bounds on the true optimal policy.
