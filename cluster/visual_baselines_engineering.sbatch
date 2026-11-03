#!/usr/bin/env bash
#SBATCH --job-name=dml-visual-engineering
#SBATCH --account=coc
#SBATCH --partition=ice-gpu
#SBATCH --qos=coc-ice
#SBATCH --gres=gpu:h200:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --no-requeue
#SBATCH --signal=B:TERM@120
#SBATCH --output=runs/slurm/visual-engineering-%j.out
#SBATCH --error=runs/slurm/visual-engineering-%j.err
set -euo pipefail
cd "${DML_PROJECT:?}"
source cluster/guard.sh
require_gpu_allocation
test "$(git rev-parse HEAD)" = "${DML_REVISION:?}"
test -z "$(git status --porcelain --untracked-files=no)"
results=${DML_RESULTS:?}
test ! -e "$results"
mkdir -p "$results/receipts" "$results/logs"
base_python=/home/hice1/yluo432/anaconda3/bin/python3.11
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 MUJOCO_GL=egl WANDB_MODE=disabled
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DOWNLOAD_TIMEOUT=120
unset PYTHONPATH
work=$(mktemp -d "${TMPDIR:-/tmp}/dml-visual-${SLURM_JOB_ID}.XXXXXX")
finish() {
  code=$?
  "$base_python" - "$results" "$code" <<'PY'
import json,sys,time
from pathlib import Path
p=Path(sys.argv[1]); code=int(sys.argv[2])
v=p/'engineering/verification.json'
passed=code==0 and v.exists() and json.loads(v.read_text()).get('passed') is True
(p/'workflow_status.json').write_text(json.dumps({'state':'complete' if passed else 'failed','exit_code':code,'passed':passed,'engineering_only':True,'updated_unix':time.time()},indent=2)+'\n')
PY
  # Only disposable environment/public caches created by THIS job are removed.
  # All observations, logs, hashes and engineering receipts are persistent.
  rm -rf -- "$work"
}
trap finish EXIT
export TMPDIR="$work/tmp" UV_CACHE_DIR="$work/uv-cache" UV_PYTHON_INSTALL_DIR="$work/python"
export UV_PROJECT_ENVIRONMENT="$work/venv" HF_HOME="$work/huggingface" MPLCONFIGDIR="$work/matplotlib" NUMBA_CACHE_DIR="$work/numba"
mkdir -p "$TMPDIR"
test "$(df -Pk "$work" | awk 'NR==2 {print $4}')" -gt 62914560
git archive "$DML_REVISION" src scripts cluster configs tests | gzip > "$results/receipts/dml-source.tar.gz"
printf '%s\n' "$DML_REVISION" > "$results/receipts/dml-revision.txt"
scontrol show job "$SLURM_JOB_ID" > "$results/receipts/slurm.txt"
nvidia-smi > "$results/receipts/nvidia-smi.txt"
"$base_python" - "$results" <<'PY'
import json,sys,time
from pathlib import Path
(Path(sys.argv[1])/'workflow_status.json').write_text(json.dumps({'state':'running','phase':'setup','engineering_only':True,'updated_unix':time.time()}))
PY
timeout 300 "$base_python" -m pip install --quiet --no-cache-dir --target "$work/uv-tool" uv==0.11.28
uv="$work/uv-tool/bin/uv"
timeout 300 git clone --quiet https://github.com/ankile/mulligan.git "$work/reference"
git -C "$work/reference" checkout --quiet bc42da1fe42274e41b59e6d5c84d4fceb7ad5ef8
git -C "$work/reference" archive HEAD | gzip > "$results/receipts/mulligan-source.tar.gz"
timeout 2400 "$uv" sync --project "$work/reference" --frozen --no-dev --python 3.12 > "$results/logs/setup.log" 2>&1
python="$work/venv/bin/python"
timeout 300 "$uv" pip install --python "$python" --no-deps timm==1.0.22 >> "$results/logs/setup.log" 2>&1
timeout 300 git clone --quiet https://github.com/facebookresearch/vjepa2.git "$work/vjepa2"
git -C "$work/vjepa2" checkout --quiet 204698b45b3712590f06245fbfba32d3be539812
git -C "$work/vjepa2" archive HEAD | gzip > "$results/receipts/vjepa2-source.tar.gz"
"$uv" pip freeze --python "$python" > "$results/receipts/packages.txt"
timeout 600 "$python" scripts/fetch_mulligan_inputs.py --source "$work/reference" --output "$work/inputs" > "$results/logs/actor-download.log" 2>&1
cp "$work/inputs/manifest.json" "$results/receipts/actor-manifest.json"
cp reports/paper-baselines-2026-11-03/RECONSTRUCTION_ASSUMPTIONS.md "$results/receipts/"
# Public checkpoint is 11.76 GB. Use explicit HTTPS, never the upstream hub's
# localhost loader. Record response headers/size and compute full SHA256.
timeout 1800 curl --fail --location --retry 2 --connect-timeout 30 \
  --dump-header "$results/receipts/vjepa-checkpoint-headers.txt" \
  --output "$work/vjepa2-ac-vitg.pt" \
  https://dl.fbaipublicfiles.com/vjepa2/vjepa2-ac-vitg.pt > "$results/logs/backbone-download.log" 2>&1
test "$(stat -c %s "$work/vjepa2-ac-vitg.pt")" = 11760743310
export PYTHONPATH="$PWD/src:$PWD/scripts"
"$python" -m unittest discover -s tests -p test_paper_baseline_components.py -v > "$results/logs/components.log" 2>&1
"$python" -m unittest discover -s tests -p test_visual_reconstruction.py -v > "$results/logs/visual-tests.log" 2>&1
timeout 2400 "$python" scripts/preflight_visual_baselines.py --inputs "$work/inputs" \
  --vjepa-source "$work/vjepa2" --checkpoint "$work/vjepa2-ac-vitg.pt" \
  --output "$results/engineering" --device cuda > "$results/logs/engineering.log" 2>&1
test "$(du -sk "$results" | awk '{print $1}')" -lt 524288
