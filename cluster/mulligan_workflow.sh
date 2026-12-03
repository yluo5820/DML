#!/usr/bin/env bash
set -euo pipefail
python=$1
inputs=$2
results=$3
deadline=$4
banks=$5
reference=$6
"$python" scripts/preflight_mulligan.py --inputs "$inputs" --output "$results/engineering" --device cuda --lanes 16 --full
"$python" scripts/run_mulligan_pilot.py --inputs "$inputs" --output "$results" \
  --protocol configs/mulligan_pilot_2026-11-01.json --deadline-unix "$deadline" --device cuda --banks "$banks"
"$python" scripts/audit_mulligan_pilot.py --run "$results" --inputs "$inputs" \
  --reference-source "$reference" --revision "$DML_REVISION" --report "$results/audit"
"$python" - <<'PY' "$results"
import json,sys,time
from pathlib import Path
p=Path(sys.argv[1]);r=json.loads((p/'audit/independent-verification.json').read_text());assert r['passed']
(p/'workflow_status.json').write_text(json.dumps({'state':'complete','phase':'independently_verified','updated_unix':time.time(),'local_download_audit_pending':True},indent=2)+'\n')
PY
