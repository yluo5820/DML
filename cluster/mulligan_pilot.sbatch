#!/usr/bin/env bash
#SBATCH --job-name=dml-mulligan-pilot
#SBATCH --account=coc
#SBATCH --partition=ice-gpu
#SBATCH --qos=coc-ice
#SBATCH --gres=gpu:h200:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --no-requeue
#SBATCH --signal=B:TERM@120
#SBATCH --output=runs/slurm/mulligan-%j.out
#SBATCH --error=runs/slurm/mulligan-%j.err
set -euo pipefail
project=${DML_PROJECT:?}
results=${DML_RESULTS:?}
banks=${DML_BANKS:?}
cd "$project"
source cluster/guard.sh
require_gpu_allocation
test "$(git rev-parse HEAD)" = "${DML_REVISION:?}"
test -z "$(git status --porcelain --untracked-files=no)"
start=$(date +%s)
deadline=$((start+8*3600-180))
mkdir -p "$results/receipts" "$results/logs" "$banks"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DOWNLOAD_TIMEOUT=120
export WANDB_MODE=disabled MUJOCO_GL=egl
unset PYTHONPATH
base_python=/home/hice1/yluo432/anaconda3/bin/python3.11
work=$(mktemp -d "${TMPDIR:-/tmp}/dml-mulligan-${SLURM_JOB_ID}.XXXXXX")
# Only this job's newly created environment/cache is temporary. Scientific
# records are written directly to the persistent run directory throughout.
finish() {
  code=$?
  if [ "$code" -ne 0 ]; then
    "$base_python" - <<'PY' "$results" "$code"
import json,sys,time
from pathlib import Path
p=Path(sys.argv[1]);f=p/'workflow_status.json'
old=json.loads(f.read_text()) if f.exists() else {}
(p/'failure-status.json').write_text(json.dumps({'state':'failed','exit_code':int(sys.argv[2]),'updated_unix':time.time(),'previous_workflow_status':old},indent=2)+'\n')
PY
  fi
  rm -rf -- "$work"
}
trap finish EXIT
export TMPDIR="$work/tmp" UV_CACHE_DIR="$work/uv-cache" UV_PYTHON_INSTALL_DIR="$work/python"
export UV_PROJECT_ENVIRONMENT="$work/venv" HF_HOME="$work/huggingface" MPLCONFIGDIR="$work/matplotlib" NUMBA_CACHE_DIR="$work/numba"
mkdir -p "$TMPDIR"
test "$(df -Pk "$work" | awk 'NR==2 {print $4}')" -gt 20971520
git archive "$DML_REVISION" scripts cluster configs tests | gzip > "$results/receipts/dml-source.tar.gz"
printf '%s\n' "$DML_REVISION" > "$results/receipts/dml-revision.txt"
cp configs/mulligan_pilot_2026-11-01.json "$results/protocol.json"
scontrol show job "$SLURM_JOB_ID" > "$results/receipts/slurm.txt"
nvidia-smi > "$results/receipts/nvidia-smi.txt"
"$base_python" - <<'PY' "$results" "$deadline"
import json,sys,time
from pathlib import Path
p=Path(sys.argv[1]);(p/'workflow_status.json').write_text(json.dumps({'state':'running','phase':'runtime_setup','updated_unix':time.time(),'deadline_unix':int(sys.argv[2]),'scientific_collection_started':False},indent=2))
PY
timeout 300 "$base_python" -m pip install --quiet --no-cache-dir --target "$work/uv-tool" uv==0.11.28
uv="$work/uv-tool/bin/uv"
timeout 300 git clone --quiet https://github.com/ankile/mulligan.git "$work/reference"
git -C "$work/reference" checkout --quiet bc42da1fe42274e41b59e6d5c84d4fceb7ad5ef8
git -C "$work/reference" archive HEAD | gzip > "$results/receipts/reference-source.tar.gz"
timeout 2400 "$uv" sync --project "$work/reference" --frozen --no-dev --python 3.12 > "$results/logs/setup.log" 2>&1
python="$work/venv/bin/python"
"$uv" pip freeze --python "$python" > "$results/receipts/packages.txt"
timeout 600 "$python" scripts/fetch_mulligan_inputs.py --source "$work/reference" --output "$work/inputs" > "$results/logs/download.log" 2>&1
cp "$work/inputs/manifest.json" "$results/receipts/model-manifest.json"
timeout 300 "$python" scripts/check_mulligan_runtime.py --inputs "$work/inputs" --output "$results/engineering-contract" > "$results/logs/contract.log" 2>&1
"$python" -m unittest discover -s tests -p test_mulligan_pilot.py -v > "$results/receipts/software-checks.log" 2>&1
"$python" scripts/local_job_supervisor.py --seconds "$((deadline-$(date +%s)))" --cwd "$project" \
  --status "$results/supervisor_status.json" --log "$results/workflow.log" -- \
  bash cluster/mulligan_workflow.sh "$python" "$work/inputs" "$results" "$deadline" "$banks" "$work/reference"
