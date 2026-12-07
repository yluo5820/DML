#!/usr/bin/env bash
set -euo pipefail
umask 077
stage=/storage/ice1/9/8/yluo432/dml-submissions/refinement-audit-2026-12-06-v2
run=/storage/ice1/9/8/yluo432/dml-runs/policy-refinement-2026-12-06-budget-repair
submission=/storage/ice1/9/8/yluo432/dml-inputs/policy-refinement-2026-12-06-budget-repair
frozen=/storage/ice1/9/8/yluo432/dml-inputs/visual-baselines-fresh-2026-11-21
out=/storage/ice1/9/8/yluo432/dml-runs/policy-refinement-2026-12-06-cpu-audit-${SLURM_JOB_ID}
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
cp -p "$stage/audit_policy_refinement_cuda.py" "$stage/audit.sbatch" "$out/"
scontrol show job "$SLURM_JOB_ID" > "$out/slurm-start.txt"
lfs quota -u "$USER" /storage/ice1 > "$out/project-quota-start.txt"
test "$(df -Pk "$work" | awk 'NR==2 {print $4}')" -gt 25165824
"$bootstrap" "$submission/prepare_policy_refinement_bundle.py" unpack --bundle "$submission" --output "$work/payload"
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
"$python" "$stage/audit_policy_refinement_cuda.py" --run "$run" --bundle "$payload" --report "$out/independent-audit.json"
