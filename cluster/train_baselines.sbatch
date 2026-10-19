#!/usr/bin/env bash
#SBATCH --job-name=dml-can-detectors
#SBATCH --account=coc
#SBATCH --partition=ice-gpu
#SBATCH --qos=coc-ice
#SBATCH --gres=gpu:h200:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --no-requeue
#SBATCH --signal=B:USR1@180
#SBATCH --output=runs/slurm/train-%j.out
#SBATCH --error=runs/slurm/train-%j.err

set -euo pipefail
project=${DML_PROJECT:-${SLURM_SUBMIT_DIR:?Submit from the DML checkout}}
cd "$project"
source cluster/guard.sh
require_gpu_allocation
require_dml_checkout "$project"
test -n "${DML_REVISION:-}"
test "$(git rev-parse HEAD)" = "$DML_REVISION"
test -z "$(git status --porcelain --untracked-files=no)"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
unset PYTHONPATH
deadline=$(( $(date +%s) + 14400 - 180 ))
results=${DML_RESULTS:-$HOME/dml-runs/can-training-2026-10-19}
mkdir -p "$results/receipts" "$results/preflight"
work=$(mktemp -d "${TMPDIR:-/tmp}/dml-${SLURM_JOB_ID}.XXXXXX")
child=
cleanup() { rm -rf -- "$work"; }
on_signal() {
  if [ -n "$child" ]; then
    kill -TERM "$child" 2>/dev/null || true
    wait "$child" || true
  fi
  exit 75
}
trap cleanup EXIT
trap on_signal USR1 TERM INT
run_stage() {
  "$@" & child=$!
  local rc=0
  wait "$child" || rc=$?
  child=
  return "$rc"
}
export TMPDIR="$work/tmp"
mkdir -p "$TMPDIR"
printf 'Revision: %s\nResults: %s\nDeadline: %s\n' "$DML_REVISION" "$results" "$deadline"
git rev-parse HEAD > "$results/receipts/revision-$SLURM_JOB_ID.txt"
scontrol show job "$SLURM_JOB_ID" > "$results/receipts/slurm-$SLURM_JOB_ID.txt"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv > "$results/receipts/gpu-$SLURM_JOB_ID.txt"
quota -s > "$results/receipts/quota-$SLURM_JOB_ID.txt" 2>&1 || true
df -h "$work" "$results"
/home/hice1/yluo432/anaconda3/bin/python3.11 scripts/check_home_quota.py
# Leave space for CUDA wheels, installation and temporary build products.
/home/hice1/yluo432/anaconda3/bin/python3.11 - "$work" <<'PY'
import shutil, sys
assert shutil.disk_usage(sys.argv[1]).free > 25*1024**3, 'Insufficient compute-node temporary storage'
PY
run_stage timeout 1800 bash cluster/setup_training_env.sh "$work/venv"
python="$work/venv/bin/python"
"$python" -m pip freeze > "$results/receipts/packages-$SLURM_JOB_ID.txt"
"$python" scripts/verify_cluster_inputs.py
"$python" -m unittest discover -s tests -v > "$results/receipts/tests-$SLURM_JOB_ID.txt" 2>&1
run_stage "$python" scripts/preflight_simulator.py --output "$results/receipts/simulator-$SLURM_JOB_ID.json"
run_stage "$python" scripts/preflight_training.py --device cuda --profile-updates 100 \
  --deadline-unix "$deadline" --scratch "$results/preflight" \
  --output "$results/receipts/preflight-$SLURM_JOB_ID.json"
run_stage "$python" scripts/train_can_baselines.py --device cuda --steps 10000 \
  --budgets 600 3000 10000 --batch-size 8 --seeds 11 22 33 --resume \
  --checkpoint-every 250 --validation-every 50 --deadline-unix "$deadline" \
  --output "$results/training"
printf 'All six detector fits completed.\n'
