#!/usr/bin/env bash
#SBATCH --job-name=dml-loss-strength
#SBATCH --account=coc
#SBATCH --partition=ice-cpu
#SBATCH --qos=coc-ice
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:45:00
#SBATCH --no-requeue
set -euo pipefail
: "${DML_BUNDLE:?}"
: "${DML_OUTPUT:?}"
test -n "${SLURM_JOB_ID:-}"
cd "$DML_BUNDLE"
sha256sum -c source.sha256
mkdir -p "$DML_OUTPUT"
work=$(mktemp -d "${TMPDIR:-/tmp}/dml-loss-${SLURM_JOB_ID}.XXXXXX")
trap 'rm -rf -- "$work"' EXIT
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
export TMPDIR="$work/tmp"
mkdir -p "$TMPDIR"
/home/hice1/yluo432/anaconda3/bin/python3.11 -m venv "$work/venv"
timeout 1200 "$work/venv/bin/pip" install torch==2.5.1+cpu --index-url https://download.pytorch.org/whl/cpu
timeout 300 "$work/venv/bin/pip" install numpy==1.26.4
"$work/venv/bin/pip" freeze > "$DML_OUTPUT/packages.txt"
scontrol show job "$SLURM_JOB_ID" > "$DML_OUTPUT/slurm.txt"
timeout 600 "$work/venv/bin/python" loss_strength_probe.py --inputs inputs --output "$DML_OUTPUT"
