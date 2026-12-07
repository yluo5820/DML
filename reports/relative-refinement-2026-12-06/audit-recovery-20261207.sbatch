#!/usr/bin/env bash
set -euo pipefail
umask 077
stage=/storage/ice1/9/8/yluo432/dml-submissions/relative-refinement-audit-2026-12-07
run=/storage/ice1/9/8/yluo432/dml-runs/relative-refinement-2026-12-06
submission=/storage/ice1/9/8/yluo432/dml-inputs/relative-refinement-2026-12-06
frozen=/storage/ice1/9/8/yluo432/dml-inputs/visual-baselines-fresh-2026-11-21
out=/storage/ice1/9/8/yluo432/dml-runs/relative-refinement-2026-12-07-cpu-audit-${SLURM_JOB_ID}
mkdir "$out"
exec > >(tee "$out/workflow.log") 2>&1
bootstrap=/home/hice1/yluo432/anaconda3/bin/python3
work=$(mktemp -d "${TMPDIR:-/tmp}/dml-refinement-audit-${SLURM_JOB_ID}.XXXXXX")
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export TMPDIR="$work/tmp" UV_CACHE_DIR="$work/uv-cache" UV_PYTHON_INSTALL_DIR="$work/python"
export XDG_CACHE_HOME="$work/cache" UV_PROJECT_ENVIRONMENT="$work/venv"
export MUJOCO_GL=egl MPLCONFIGDIR="$work/matplotlib" NUMBA_CACHE_DIR="$work/numba"
unset PYTHONPATH
mkdir -p "$TMPDIR"
finish() {
  code=$?
  trap - EXIT
  "$bootstrap" - "$out" "$code" <<'PYDONE'
import json,sys,datetime,os
from pathlib import Path
p=Path(sys.argv[1]);code=int(sys.argv[2]);v=p/'independent-audit.json'
passed=code==0 and v.exists() and json.loads(v.read_text()).get('scientific_verification_complete') is True
(p/'status.json').write_text(json.dumps({'exit_code':code,'passed':passed,'job_id':os.environ['SLURM_JOB_ID'],'at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'cpu_only':True,'scientific_trials_added':0},indent=2)+'\n')
PYDONE
  if [[ "$work" == */dml-refinement-audit-"$SLURM_JOB_ID".* ]]; then rm -rf -- "$work"; fi
  exit "$code"
}
trap finish EXIT
trap 'exit 143' TERM
cp -p "$stage/audit.sbatch" "$out/"
scontrol show job "$SLURM_JOB_ID" > "$out/slurm-start.txt"
"$bootstrap" - "$run" "$submission" "$out" <<'PYINVENTORY'
import hashlib,json,sys,pathlib
run,submission,out=map(pathlib.Path,sys.argv[1:])
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
 return h.hexdigest()
assert sha(submission/'manifest.json')=='196b588c7af0adce8c1811694d3b05400da03ef1deacd3b8dd6928ec3205eb03'
assert sorted(int(p.parent.name) for p in (run/'fresh').glob('*/complete.json'))==list(range(69200,69264))
assert json.loads((run/'collection-complete.json').read_text())['collection_complete']
assert 13473+2700<=43200
files={str(p.relative_to(run)):sha(p) for p in sorted(run.rglob('*')) if p.is_file()}
(out/'raw-inventory-before.json').write_text(json.dumps(files,indent=2)+'\n')
(out/'recovery-plan.json').write_text(json.dumps({'source_job':7603107,'source_elapsed_seconds':13473,'cpu_job_limit_seconds':2700,'original_budget_seconds':43200,'cumulative_maximum_seconds':16173,'scientific_trials_added':0,'frozen_auditor_modified':False,'checks_relaxed':False,'original_failure_preserved':True,'all_recovery_output_outside_raw_run':True},indent=2)+'\n')
PYINVENTORY
lfs quota -u "$USER" /storage/ice1 > "$out/project-quota-start.txt"
test "$(df -Pk "$work" | awk 'NR==2 {print $4}')" -gt 62914560
"$bootstrap" "$submission/prepare_relative_refinement_bundle.py" unpack --bundle "$submission" --output "$work/payload"
payload="$work/payload"
ln -s "$frozen" "$payload/frozen-bundle"
mkdir -p "$payload/dependencies/install"
tar -xzf "$run/receipts/backend-runtime.tar.gz" -C "$payload/dependencies/install"
for name in node-gate.json node-audit.json platform-static.json; do cp -p "$run/receipts/$name" "$payload/pilot-inputs/$name"; done
"$bootstrap" -m pip install --quiet --no-cache-dir --target "$work/uv-tool" uv==0.11.28
uv="$work/uv-tool/bin/uv"
"$uv" sync --project "$payload/reference" --frozen --no-dev --python 3.12
python="$work/venv/bin/python"
"$uv" pip install --python "$python" --no-deps timm==1.0.22
"$uv" pip freeze --python "$python" > "$out/packages.txt"
curl --fail --location --retry 2 --connect-timeout 30 --max-time 1200 --output "$payload/vjepa2-ac-vitg.pt" https://dl.fbaipublicfiles.com/vjepa2/vjepa2-ac-vitg.pt
"$python" - "$payload" "$run" <<'PYCHECK'
import hashlib,json,sys
from pathlib import Path
p,r=map(Path,sys.argv[1:]);lock=json.loads((r/'run-lock.json').read_text())
for name,expected in lock['staging_asset_hashes'].items():
 h=hashlib.sha256()
 with (p/name).open('rb') as f:
  for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
 assert h.hexdigest()==expected,name
print('All staged assets exactly match the original run lock',flush=True)
PYCHECK
cd "$payload/source"
export PYTHONPATH="$PWD/src:$PWD/scripts"
"$python" scripts/audit_policy_refinement_pilot.py --run "$run" --bundle "$payload" --report "$out/independent-audit.json"

"$python" - "$run" "$out" <<'PYAFTER'
import hashlib,json,sys,pathlib
run,out=map(pathlib.Path,sys.argv[1:])
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
 return h.hexdigest()
after={str(p.relative_to(run)):sha(p) for p in sorted(run.rglob('*')) if p.is_file()}
before=json.loads((out/'raw-inventory-before.json').read_text())
assert after==before,'Raw files changed during standalone recovery'
audit=json.loads((out/'independent-audit.json').read_text())
assert audit['passed'] and audit['scientific_verification_complete']
assert audit['raw_inventory']==before
(out/'raw-inventory-after.json').write_text(json.dumps(after,indent=2)+'\n')
(out/'recovery-completion.json').write_text(json.dumps({'passed':True,'independent_audit_sha256':sha(out/'independent-audit.json'),'raw_files_unchanged':True,'raw_file_count':len(after),'original_workflow_failure_retained':True,'scientific_trials_added':0},indent=2)+'\n')
PYAFTER
