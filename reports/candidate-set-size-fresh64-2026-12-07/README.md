# Fresh64 candidate-size secondary replication

**Verified complete on December 7, 2026.** The parent audit and independent secondary audit passed. [Findings and figure](RESULTS.md) · [Verification](verification.json). The protocol below was prepared before fresh outcomes. This is the authorized replication of the old exploratory candidate-size curve, with the same three pre-existing scorers and controls. It adds no simulation, fitting, extra cluster allocation or interim evaluation. It does not change the submitted job.

The parent [relative-improvement comparison](../relative-refinement-2026-12-06/README.md) retains its relative-minus-nominal primary and relative-minus-absolute key secondary. Its 64 sources also supply this secondary curve; this is not a second independent cohort. The old 32-state results remain separate. All 40 development/training sources are excluded here.

## Fixed analysis

- All 64 sources 69200–69263; eight paired futures 100–107 per candidate; no replacements, filtering or optional stopping.
- Logical candidate counts 2/6/10/14/18, always nominal plus neutral. Add the same four blocks of both families/signs at each axis/radius.
- Average all 24 balanced expansion orders within each source, then equally across 64 sources. Eight futures and24 orders remain nested observations.
- Native minimum-Q, Foresight reconstruction, FIERCE-inspired, nominal, uniform expected over logical slots, and privileged opposite-half outcome selection. New relative/absolute heads remain in the parent analysis, outside this curve.
- Earliest global-slot ties. Duplicate logical weights retained; actual command equivalence is checked afresh. Early successes remain in the denominator. No assumption that neutral equals nominal on every new state.
- Same 10,000 whole-source bootstrap draws and seed 2026120701. Retain each-size-versus-nominal, full18-minus-small6 and adjacent contrasts; secondary intervals are unadjusted.

[Protocol](protocol.json) SHA256: `8ed38df41d3fb4b4f7a0021235ff160fc248ae051e24b3bf220c1d0460679028`. The earlier pilot results were known; the fresh outcomes were unavailable. This is a prospectively specified secondary replication, not a new primary or evidence of adequate power for small gains.

## Completion gates and execution

1. Finish and independently verify the entire parent 64-state experiment. Preserve original output, frozen source/model receipts and Slurm records; download with exact hashes and timestamps. No partial-cohort curve is produced.
2. Supply the independently established parent-audit SHA256. The analysis binds that receipt, its complete source allocation, raw inventory, frozen revision and model identity; a missing or failed parent audit stops analysis.
3. Run the producer, then the independent all 24-path auditor. Require exact reproduction of all six parent K18 source utility vectors and original learned choices, source denominators, duplicates, opposite-half choices, rescue/loss counts and paired intervals.
4. Only after the secondary audit passes, render and visually inspect the figure and publish results. Preserve the original 32-state report and report both cohorts separately, including null/negative results.

The following commands reproduce the completed analysis on the verified download. Set `FRESH_RUN`, `PARENT_AUDIT`, `PARENT_AUDIT_SHA256` from the independently verified parent receipt and choose a new `OUT` directory:

```sh
export PYTHONPATH=src:scripts
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=/Users/yluo/Downloads/Projects/DML/runs/mulligan-reference-2026-11-01/source/.venv/bin/python
PROTOCOL=reports/candidate-set-size-fresh64-2026-12-07/protocol.json
"$PY" scripts/analyze_candidate_set_size_fresh64.py --run "$FRESH_RUN" --audit "$PARENT_AUDIT" --parent-audit-sha256 "$PARENT_AUDIT_SHA256" --protocol "$PROTOCOL" --output "$OUT"
"$PY" scripts/audit_candidate_set_size_fresh64.py --run "$FRESH_RUN" --parent-audit "$PARENT_AUDIT" --parent-audit-sha256 "$PARENT_AUDIT_SHA256" --protocol "$PROTOCOL" --results "$OUT/results.json" --report "$OUT/verification.json"
"$PY" - "$OUT" <<'PYTHON'
import json, sys
from pathlib import Path
from analyze_candidate_set_size_fresh64 import plot
from analyze_candidate_set_size import sha
out = Path(sys.argv[1])
verification = json.loads((out/'verification.json').read_text())
assert verification['passed'] and verification['results_sha256'] == sha(out/'results.json')
plot(json.loads((out/'results.json').read_text()), out)
PYTHON
```

[Producer](../../scripts/analyze_candidate_set_size_fresh64.py) and [independent auditor](../../scripts/audit_candidate_set_size_fresh64.py) are separate fresh-cohort entrypoints; the earlier 32-state scripts/protocol/results remain unchanged. Validation uses synthetic banks and corruption controls only while collection is pending. Preparation checks do not certify outcomes that have not yet been collected.

No 128/256-state expansion has been submitted. Additional sampling would need a fixed cohort/resource plan; the current 64-state study is completed and interpreted first.

Preparation validation: **66 focused/regression tests passed**, including19 fresh-cohort tests and a complete synthetic64 producer-to-independent-auditor roundtrip. [Preparation receipt](preparation-verification.json). These preparation checks are separate from the now-passed [actual-result independent audit](verification.json).
