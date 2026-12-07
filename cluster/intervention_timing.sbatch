#!/usr/bin/env bash
#SBATCH --job-name=dml-timing
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=40G
#SBATCH --time=04:00:00
#SBATCH --no-requeue
#SBATCH --output=dml-timing-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source cluster/guard.sh
require_gpu_allocation
umask 077
mode=${1:?pass engineering or science}
case "$mode" in
  engineering) args=(--engineering-only) ;;
  science) args=() ;;
  *) printf 'Expected engineering or science.\n' >&2; exit 2 ;;
esac
result_root=${2:?pass an absolute writable results parent}
allocation_minutes=${3:?pass the same number of minutes as --time}
[[ "$result_root" = /* && "$allocation_minutes" =~ ^[0-9]+$ && "$allocation_minutes" -ge 30 ]]
results="$result_root/timing-$mode-$SLURM_JOB_ID"
mkdir -p "$result_root"
mkdir "$results"
deadline=$(($(date +%s) + allocation_minutes * 60 - 180))
scontrol show job "$SLURM_JOB_ID" > "$results/slurm.txt"
nvidia-smi > "$results/nvidia-smi.txt"
cp scripts/run_intervention_timing.py scripts/preflight_mulligan.py scripts/mulligan_runtime.py "$results"
work=$(mktemp -d "${TMPDIR:-/tmp}/dml-timing-${SLURM_JOB_ID}.XXXXXX")
trap 'rm -rf -- "$work"' EXIT
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DOWNLOAD_TIMEOUT=120
export MUJOCO_GL=egl WANDB_MODE=disabled
export UV_PROJECT_ENVIRONMENT="$work/venv" UV_CACHE_DIR="$work/uv-cache" UV_PYTHON_INSTALL_DIR="$work/python"
export HF_HOME="$work/hf" NUMBA_CACHE_DIR="$work/numba"
unset PYTHONPATH

if command -v uv >/dev/null; then
    uv_bin=$(command -v uv)
else
    base_python=${DML_BASE_PYTHON:-python3}
    timeout 300 "$base_python" -m pip install --quiet --no-cache-dir --target "$work/uv-tool" uv==0.11.28
    uv_bin="$work/uv-tool/bin/uv"
fi
timeout 300 git clone --quiet https://github.com/ankile/mulligan.git "$work/reference"
git -C "$work/reference" checkout --quiet bc42da1fe42274e41b59e6d5c84d4fceb7ad5ef8
git -C "$work/reference" rev-parse HEAD > "$results/reference-revision.txt"
timeout 2400 "$uv_bin" sync --project "$work/reference" --frozen --no-dev --python 3.12 > "$results/setup.log" 2>&1
python="$work/venv/bin/python"
"$uv_bin" pip freeze --python "$python" > "$results/packages.txt"
timeout 600 "$python" scripts/fetch_mulligan_inputs.py --source "$work/reference" --output "$work/inputs" > "$results/download.log" 2>&1
cp "$work/inputs/manifest.json" "$results/model-manifest.json"
printf 'Timing study results: %s\n' "$results"
remaining=$((deadline-$(date +%s)))
test "$remaining" -gt 0
timeout --signal=TERM "$remaining" "$python" scripts/run_intervention_timing.py --inputs "$work/inputs" \
    --output "$results" --deadline-unix "$deadline" "${args[@]}" | tee "$results/collection.log"
