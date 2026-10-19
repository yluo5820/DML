#!/usr/bin/env bash
#SBATCH --job-name=dml-can-comparison
#SBATCH --account=coc
#SBATCH --partition=ice-cpu
#SBATCH --qos=coc-ice
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --no-requeue
#SBATCH --kill-on-invalid-dep=yes
#SBATCH --signal=TERM@120
#SBATCH --output=runs/slurm/compare-%j.out
#SBATCH --error=runs/slurm/compare-%j.err

set -euo pipefail
project=${DML_PROJECT:-${SLURM_SUBMIT_DIR:?Submit from the fixed evaluation checkout}}
cd "$project"
source cluster/guard.sh
require_compute_allocation
test -n "${DML_REVISION:-}"
test "$(git rev-parse HEAD)" = "$DML_REVISION"
test -z "$(git status --porcelain --untracked-files=no)"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 DML_TORCH_FLAVOR=cpu
unset PYTHONPATH
results=${DML_RESULTS:-$HOME/dml-runs/can-training-2026-10-19}
mkdir -p "$results/receipts"
work=$(mktemp -d "${TMPDIR:-/tmp}/dml-cpu-${SLURM_JOB_ID}.XXXXXX")
trap 'rm -rf -- "$work"' EXIT
export TMPDIR="$work/tmp"
mkdir -p "$TMPDIR"
git rev-parse HEAD > "$results/receipts/evaluation-revision-$SLURM_JOB_ID.txt"
scontrol show job "$SLURM_JOB_ID" > "$results/receipts/slurm-$SLURM_JOB_ID.txt"
timeout 1800 bash cluster/setup_training_env.sh "$work/venv"
python="$work/venv/bin/python"
"$python" -m pip freeze > "$results/receipts/evaluation-packages-$SLURM_JOB_ID.txt"
"$python" scripts/verify_cluster_inputs.py
"$python" -m unittest discover -s tests -v > "$results/receipts/evaluation-tests-$SLURM_JOB_ID.txt" 2>&1
"$python" scripts/preflight_simulator.py --output "$results/receipts/cpu-simulator-$SLURM_JOB_ID.json"
srun --ntasks=1 --cpus-per-task=4 "$python" scripts/run_cluster_comparison.py \
  --training "$results/training" --output "$results/comparison"
