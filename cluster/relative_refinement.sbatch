#!/usr/bin/env bash
# Stage archives with prepare_relative_refinement_bundle.py first. This file does
# not allocate anything until explicitly submitted by the coordinating agent.
#SBATCH --job-name=dml-relative-refinement
#SBATCH --account=coc
#SBATCH --partition=coc-gpu,ice-gpu
#SBATCH --qos=coc-ice
#SBATCH --gres=gpu:1
#SBATCH --constraint=H100|H200|A100-80GB|A100-40GB|L40S|A40
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --nice=0
#SBATCH --no-requeue
#SBATCH --signal=B:TERM@120
#SBATCH --output=relative-refinement-%j.out
#SBATCH --error=relative-refinement-%j.err
set -euo pipefail
umask 077
bundle=${DML_BUNDLE:?absolute path to the verified submission bundle}
bundle_identity=${DML_BUNDLE_MANIFEST_SHA256:?expected SHA256 of the submitted bundle manifest}
results=${DML_RESULTS:?new persistent project output directory}
frozen=${DML_FROZEN_BUNDLE:-/storage/ice1/9/8/yluo432/dml-inputs/visual-baselines-fresh-2026-11-21}
bootstrap=${DML_BOOTSTRAP_PYTHON:-/home/hice1/yluo432/anaconda3/bin/python3.11}
prior_seconds=${DML_PRIOR_ALLOCATION_SECONDS:-0}
test -n "${SLURM_JOB_ID:-}"
case "$(hostname -s)" in *login*|*Login*) exit 91;; esac
test -n "${SLURM_JOB_GPUS:-}${SLURM_STEP_GPUS:-}"
test ! -e "$results"
mkdir -p "$results/receipts" "$results/logs"
work=''; active_pid=''; phase=bootstrap; signal_received=''
finish() {
  code=$?
  trap - EXIT TERM INT
  if [[ -n "$active_pid" ]]; then
    kill -TERM "$active_pid" 2>/dev/null || true
    wait "$active_pid" 2>/dev/null || true
  fi
  if [[ -n "$work" && -d "$work" ]]; then
    for name in gtsam-configure.log gtsam-build.log backend-configure.log backend-build.log build_receipt.json; do
      if [[ -f "$work/payload/dependencies/$name" ]]; then
        cp -p "$work/payload/dependencies/$name" "$results/receipts/$name" || true
      fi
    done
    if [[ -d "$work/node-controller-gate" && ! -f "$results/receipts/node-controller-gate.tar.gz" ]]; then
      timeout 60 tar --format=pax -C "$work" -czf "$results/receipts/node-controller-gate.partial.tar.gz" node-controller-gate &&
        mv "$results/receipts/node-controller-gate.partial.tar.gz" "$results/receipts/node-controller-gate.tar.gz" || true
    fi
  fi
  "$bootstrap" - "$results" "$code" "$phase" "$signal_received" <<'PY'
import json,sys,time
from pathlib import Path
p=Path(sys.argv[1]);code=int(sys.argv[2]);phase=sys.argv[3]
status=json.loads((p/'workflow_status.json').read_text()) if (p/'workflow_status.json').exists() else {}
passed=code==0 and status.get('state')=='complete' and status.get('passed') is True
receipt={'state':'complete' if passed else 'failed','passed':passed,'exit_code':code,
         'last_launcher_phase':phase,'signal':sys.argv[4] or None,'updated_unix':time.time(),
         'local_download_audit_pending':passed}
(p/'supervisor_status.json').write_text(json.dumps(receipt,indent=2)+'\n')
if not passed and not (p/'failure-status.json').exists():
 (p/'failure-status.json').write_text(json.dumps(receipt,indent=2)+'\n')
if not passed and status.get('state')!='failed':
 (p/'workflow_status.json').write_text(json.dumps({**status,**receipt},indent=2)+'\n')
PY
  # All scientific output is persistent; only this job's temporary work is removed.
  if [[ -n "$work" && "$work" == */dml-relative-refinement-"$SLURM_JOB_ID".* ]]; then
    rm -rf -- "$work"
  fi
  exit "$code"
}
trap finish EXIT
trap 'signal_received=TERM; exit 143' TERM
trap 'signal_received=INT; exit 130' INT
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export MUJOCO_GL=egl WANDB_MODE=disabled
unset PYTHONPATH
scontrol show job "$SLURM_JOB_ID" > "$results/receipts/slurm.txt"
sacct -j "$SLURM_JOB_ID" --parsable2 --format=JobID,State,Start,End,Elapsed,Timelimit,AllocTRES > "$results/receipts/slurm-accounting-start.txt" || true
nvidia-smi > "$results/receipts/nvidia-smi.txt"
lfs quota -u "${USER:?}" /storage/ice1 > "$results/receipts/project-quota-start.txt"
df -Pk "${TMPDIR:-/tmp}" > "$results/receipts/node-storage-start.txt"
"$bootstrap" - "$results" "$prior_seconds" <<'PY'
import json,math,re,sys,time
from datetime import datetime
from pathlib import Path
p=Path(sys.argv[1]);text=(p/'receipts/slurm.txt').read_text()
start=datetime.fromisoformat(re.search(r'\bStartTime=(\S+)',text).group(1)).timestamp()
reported_end=datetime.fromisoformat(re.search(r'\bEndTime=(\S+)',text).group(1)).timestamp()
limit=re.search(r'\bTimeLimit=(\S+)',text).group(1)
match=re.fullmatch(r'(?:(\d+)-)?(\d+):(\d{2}):(\d{2})',limit)
assert match,'A finite Slurm TimeLimit is required'
days,hours,minutes,seconds=(int(value or 0) for value in match.groups())
assert minutes<60 and seconds<60,'Invalid Slurm TimeLimit'
requested=days*86400+hours*3600+minutes*60+seconds
prior=float(sys.argv[2])
assert math.isfinite(prior) and 0<=prior<12*3600,'Invalid prior allocation usage'
assert 0<requested<=12*3600-prior,'Allocation exceeds new relative-experiment cumulative budget'
assert reported_end>start,'Invalid Slurm allocation timestamps'
# Slurm may report EndTime a second later than StartTime + TimeLimit.
# Enforce the earlier declared/original ceiling, without accepting an
# oversized request or spending the scheduler's bookkeeping difference.
end=min(reported_end,start+requested,start+12*3600-prior)
assert end-start>120,'Allocation cannot fit the existing shutdown reserve'
(p/'receipts/allocation-start.txt').write_text(str(start))
(p/'receipts/deadline.txt').write_text(str(end-120))
(p/'receipts/setup-deadline.txt').write_text(str(min(start+5400,end-1800)))
(p/'receipts/allocation-budget.json').write_text(json.dumps({'original_total_seconds':12*3600,
 'experiment':'relative-refinement-2026-12-06','parent_gpu_budget_carried_over':False,
 'prior_allocation_seconds':prior,'actual_start_unix':start,
 'slurm_reported_end_unix':reported_end,'slurm_time_limit_seconds':requested,
 'effective_allocation_end_unix':end,
 'workflow_deadline_unix':end-120},indent=2)+'\n')
(p/'workflow_status.json').write_text(json.dumps({'state':'running','passed':False,'phase':'setup',
 'allocation_start_unix':start,'allocation_end_unix':end,'updated_unix':time.time()},indent=2)+'\n')
PY
deadline=$(cat "$results/receipts/deadline.txt")
setup_deadline=$(cat "$results/receipts/setup-deadline.txt")
run_bounded() {
  local maximum=$1 label=$2 limit=$3
  shift 3
  local seconds
  seconds=$("$bootstrap" - "$maximum" "$limit" <<'PY'
import sys,time
n=min(float(sys.argv[1]),float(sys.argv[2])-time.time())
if n<1:raise SystemExit('New relative-experiment allocation/setup deadline exhausted')
print(max(1,int(n)))
PY
)
  printf '%s %s\n' "$(date -Is)" "$label" >> "$results/logs/launcher.log"
  timeout --signal=TERM --kill-after=30 "$seconds" "$@" <&0 > "$results/logs/$label.log" 2>&1 &
  active_pid=$!
  local status=0
  wait "$active_pid" || status=$?
  active_pid=''
  return "$status"
}
work=$(mktemp -d "${TMPDIR:-/tmp}/dml-relative-refinement-${SLURM_JOB_ID}.XXXXXX")
test "$(df -Pk "$work" | awk 'NR==2 {print $4}')" -gt 62914560
"$bootstrap" - "$bundle/manifest.json" "$bundle_identity" <<'PY'
import hashlib,sys
assert hashlib.sha256(open(sys.argv[1],'rb').read()).hexdigest()==sys.argv[2], 'Submitted bundle identity changed'
PY
export TMPDIR="$work/tmp" UV_CACHE_DIR="$work/uv-cache" UV_PYTHON_INSTALL_DIR="$work/python"
export UV_PROJECT_ENVIRONMENT="$work/venv" HF_HOME="$work/huggingface"
export MPLCONFIGDIR="$work/matplotlib" NUMBA_CACHE_DIR="$work/numba"
export XDG_CACHE_HOME="$work/cache" TORCH_HOME="$work/torch-cache"
export CUDA_CACHE_PATH="$work/cuda-cache" PYTORCH_KERNEL_CACHE_PATH="$work/pytorch-kernels"
export TRITON_CACHE_DIR="$work/triton-cache" TORCHINDUCTOR_CACHE_DIR="$work/torchinductor-cache"
mkdir -p "$TMPDIR"
run_bounded 600 verify-unpack "$setup_deadline" "$bootstrap" "$bundle/prepare_relative_refinement_bundle.py" unpack --bundle "$bundle" --output "$work/payload"
cp -p "$bundle/manifest.json" "$results/receipts/submission-manifest.json"
cp -p "$bundle/pilot-config.json" "$results/receipts/original-pilot-config.json"
cp -p "$bundle/dml-source.tar.gz" "$results/receipts/dml-source.tar.gz"
cp -p "$bundle/pilot-inputs.tar.gz" "$results/receipts/pilot-inputs.tar.gz"
cp -p "$bundle/relative-model.tar.gz" "$results/receipts/relative-model.tar.gz"
cp -p "$bundle/parent-submission-manifest.json" "$results/receipts/parent-submission-manifest.json"
payload="$work/payload"
cd "$payload/source"
source cluster/guard.sh
require_gpu_allocation
# Exact frozen dependency source archives, not another checkout of the project.
if ! type module >/dev/null 2>&1; then
  for init in /etc/profile.d/modules.sh /etc/profile.d/lmod.sh; do
    if [[ -f "$init" ]]; then source "$init"; break; fi
  done
fi
module load gcc/12.3.0
module load "${DML_BOOST_MODULE:-boost/1.86.0-atomic}"
module list > "$results/receipts/modules.txt" 2>&1
cmake --version > "$results/receipts/cmake.txt"
c++ --version > "$results/receipts/compiler.txt"
export DML_REFINEMENT_BUILD_JOBS=8
run_bounded 2400 build-gtdynamics "$setup_deadline" bash scripts/build_refinement_backend.sh "$payload/dependencies"
export LD_LIBRARY_PATH="$payload/dependencies/install/lib:$payload/dependencies/install/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
ldd "$payload/dependencies/install/bin/gtdynamics_refinement" > "$results/receipts/backend-linked-libraries.txt"
# Retain the actual Linux executable and runtime library immediately, including
# if a later environment/download step fails before the controller gate runs.
cp -p "$payload/dependencies/build_receipt.json" "$results/receipts/build_receipt.json"
backend_runtime_paths=(bin)
for directory in lib lib64; do
  if [[ -d "$payload/dependencies/install/$directory" ]]; then
    backend_runtime_paths+=("$directory")
  fi
done
run_bounded 300 archive-backend-runtime "$setup_deadline" tar -C "$payload/dependencies/install" \
  -czf "$results/receipts/backend-runtime.partial.tar.gz" "${backend_runtime_paths[@]}"
mv "$results/receipts/backend-runtime.partial.tar.gz" "$results/receipts/backend-runtime.tar.gz"
"$bootstrap" - "$payload/dependencies" "$results" "$bundle" <<'PY'
import hashlib,json,sys
from pathlib import Path
deps,out,staging=map(Path,sys.argv[1:])
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
 return h.hexdigest()
build=json.loads((deps/'build_receipt.json').read_text())
assert sha(deps/'install/bin/gtdynamics_refinement')==build['binary_sha256']
manifest=json.loads((staging/'manifest.json').read_text())
(out/'receipts/backend-runtime.json').write_text(json.dumps({
 'archive_sha256':sha(out/'receipts/backend-runtime.tar.gz'),
 'binary_sha256':build['binary_sha256'],'build_receipt_sha256':sha(deps/'build_receipt.json'),
 'persistent_submission_bundle':str(staging),
 'source_archives':{name:record for name,record in manifest['archives'].items()
                  if name in ('GTDynamics-source.tar.gz','gtsam-source.tar.gz','dml-source.tar.gz')}
},indent=2)+'\n')
PY
run_bounded 300 install-uv "$setup_deadline" "$bootstrap" -m pip install --quiet --no-cache-dir --target "$work/uv-tool" uv==0.11.28
uv="$work/uv-tool/bin/uv"
run_bounded 2400 python-environment "$setup_deadline" "$uv" sync --project "$payload/reference" --frozen --no-dev --python 3.12
python="$work/venv/bin/python"
run_bounded 300 install-timm "$setup_deadline" "$uv" pip install --python "$python" --no-deps timm==1.0.22
"$uv" pip freeze --python "$python" > "$results/receipts/packages.txt"
run_bounded 120 pinned-runtime "$setup_deadline" "$python" - "$results" <<'PY'
import json,sys,torch,torchvision,numpy,scipy
from pathlib import Path
actual={'torch':torch.__version__,'torchvision':torchvision.__version__,
        'cuda':torch.version.cuda,'numpy':numpy.__version__,'scipy':scipy.__version__}
expected={'torch':'2.11.0+cu128','torchvision':'0.26.0+cu128','cuda':'12.8',
          'numpy':'2.2.6','scipy':'1.17.1'}
assert actual==expected,('Pinned numerical/runtime identity differs',actual)
assert torch.cuda.is_available() and torch.cuda.device_count()==1
(Path(sys.argv[1])/'receipts/pinned-runtime.json').write_text(json.dumps({'passed':True,'versions':actual},indent=2)+'\n')
PY
run_bounded 1200 stage-frozen-models "$setup_deadline" "$python" - "$frozen" "$payload/frozen-bundle" <<'PY'
import hashlib,json,shutil,sys
from pathlib import Path
src,dst=map(Path,sys.argv[1:])
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
 return h.hexdigest()
assert sha(src/'manifest.json')=='c105d8ac5b329cb9ea472e40e550acab48a71a610e85636a927a01f36e5c4c49'
manifest=json.loads((src/'manifest.json').read_text());dst.mkdir()
for name,expected in manifest['files'].items():
 p=dst/name;p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src/name,p)
 assert sha(p)==expected,name
shutil.copy2(src/'manifest.json',dst/'manifest.json')
PY
run_bounded 1800 download-vjepa-checkpoint "$setup_deadline" curl --fail --location --retry 2 --connect-timeout 30 \
  --dump-header "$results/receipts/vjepa-checkpoint-headers.txt" --output "$payload/vjepa2-ac-vitg.pt" \
  https://dl.fbaipublicfiles.com/vjepa2/vjepa2-ac-vitg.pt
run_bounded 180 verify-backbone "$setup_deadline" "$python" - "$payload" "$results" <<'PY'
import hashlib,json,sys,torch
from pathlib import Path
p,out=map(Path,sys.argv[1:]);f=p/'vjepa2-ac-vitg.pt';h=hashlib.sha256()
with f.open('rb') as stream:
 for b in iter(lambda:stream.read(8*1024**2),b''):h.update(b)
expected=json.loads((p/'frozen-bundle/encoded/manifest.json').read_text())['backbone_sha256']
assert f.stat().st_size==11760743310 and h.hexdigest()==expected
assert torch.cuda.is_available() and torch.cuda.device_count()==1,'Exactly one allocated GPU required'
(out/'receipts/backbone.json').write_text(json.dumps({'sha256':h.hexdigest(),'bytes':f.stat().st_size,
 'node_temporary':True,'cuda_device':torch.cuda.get_device_name(0)},indent=2)+'\n')
PY
export PYTHONPATH="$PWD/src:$PWD/scripts"
relative_model_identity=$("$python" - "$bundle/manifest.json" <<'PY'
import json,sys
print(json.load(open(sys.argv[1]))['relative_model_manifest_sha256'])
PY
)
run_bounded 300 relative-model-contract "$deadline" "$python" scripts/relative_refinement_scorer.py \
  --check-model "$payload/relative-model" --expected-manifest-sha256 "$relative_model_identity"
cp -p "$payload/relative-model/manifest.json" "$results/receipts/relative-model-manifest.json"
# Preserve the unchanged engineering configs' relative paths inside this new
# temporary source tree. Existing remote checkouts are never modified.
mkdir -p runs/visual-fullbank-2026-11-27-cluster runs/policy-refinement-2026-12-01-engineering
ln -s "$payload/pilot-inputs/engineering-parent" runs/visual-fullbank-2026-11-27-cluster/shared
ln -s "$payload/dependencies" runs/policy-refinement-2026-12-01-engineering/dependencies
ln -s "$payload/pilot-inputs/panda-model.json" runs/policy-refinement-2026-12-01-engineering/panda-model.json
ln -s "$payload/pilot-inputs/original-gate-reference" runs/policy-refinement-2026-12-01-engineering/gtdynamics-screen-01
run_bounded 300 backend-verification "$deadline" "$python" scripts/check_gtdynamics_refinement.py \
  --geometry-receipt "$payload/pilot-inputs/panda-model.json" \
  --binary "$payload/dependencies/install/bin/gtdynamics_refinement" \
  --cached-screen "$payload/pilot-inputs/original-gate-reference" --cached-sources 66990 66991 \
  --output "$payload/dependencies/backend-verification.json"
cp -p "$payload/dependencies/backend-verification.json" "$results/receipts/backend-verification.json"
phase=node_controller_gate
run_bounded 2400 node-controller-gate "$deadline" "$python" scripts/check_refinement_controller_model.py \
  --config configs/policy_refinement_engineering_constrained_model_2026-12-01.json --workers 4 --output "$work/node-controller-gate"
run_bounded 600 node-controller-audit "$deadline" "$python" scripts/audit_refinement_controller_model.py \
  --run "$work/node-controller-gate" --report "$work/node-controller-audit.json" \
  --original-gate-reference "$payload/pilot-inputs/original-gate-reference" \
  --parent-run "$payload/pilot-inputs/engineering-parent" \
  --backend-build-receipt "$payload/dependencies/build_receipt.json" \
  --backend-verification "$payload/dependencies/backend-verification.json"
cp -p "$work/node-controller-gate/verification.json" "$payload/pilot-inputs/node-gate.json"
cp -p "$work/node-controller-audit.json" "$payload/pilot-inputs/node-audit.json"
cp -p "$payload/pilot-inputs/node-gate.json" "$results/receipts/node-gate.json"
cp -p "$payload/pilot-inputs/node-audit.json" "$results/receipts/node-audit.json"
# Preserve subsecond times used by the unchanged pre-action ordering audit.
tar --format=pax -C "$work" -czf "$results/receipts/node-controller-gate.tar.gz" node-controller-gate
run_bounded 120 platform-identity "$deadline" "$python" scripts/policy_refinement_platform.py \
  --screen "$work/node-controller-gate" --audit "$work/node-controller-audit.json" \
  --bundle "$payload" --output "$payload/pilot-inputs/platform-static.json"
cp -p "$payload/pilot-inputs/platform-static.json" "$results/receipts/platform-static.json"
phase=relative_comparison
run_bounded 43200 workflow "$deadline" "$python" scripts/run_policy_refinement_pilot.py \
  --config "$payload/pilot-config.json" --run "$results" --bundle "$payload" --device cuda --stage all \
  --allocation-start-unix "$(cat "$results/receipts/allocation-start.txt")" \
  --allocation-end-unix "$deadline" --prior-allocation-seconds "$prior_seconds"
"$python" - "$results/workflow_status.json" <<'PY'
import json,sys
r=json.load(open(sys.argv[1]));assert r.get('state')=='complete' and r.get('passed') is True
PY
phase=complete
