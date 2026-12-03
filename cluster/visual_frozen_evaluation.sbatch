#!/usr/bin/env bash
#SBATCH --job-name=dml-three-baselines
#SBATCH --account=coc
#SBATCH --partition=ice-gpu
#SBATCH --qos=coc-ice
#SBATCH --gres=gpu:h200:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --no-requeue
#SBATCH --signal=B:TERM@120
#SBATCH --output=runs/slurm/three-baselines-%j.out
#SBATCH --error=runs/slurm/three-baselines-%j.err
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
unset PYTHONPATH
work=$(mktemp -d "${TMPDIR:-/tmp}/dml-three-baselines-${SLURM_JOB_ID}.XXXXXX")
# Keep persistent outputs on project storage; environments and public caches are disposable.
finish() {
  code=$?
  "$base_python" - "$results" "$code" <<'PY'
import json,sys,time
from pathlib import Path
p=Path(sys.argv[1]); code=int(sys.argv[2]); f=p/'workflow_status.json'
status=json.loads(f.read_text()) if f.exists() else {}
passed=code==0 and status.get('state')=='complete' and status.get('passed') is True
(p/'supervisor_status.json').write_text(json.dumps({'state':'complete' if passed else 'failed',
 'exit_code':code,'passed':passed,'updated_unix':time.time()},indent=2)+'\n')
PY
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
lfs quota -u "$USER" /storage/ice1 > "$results/receipts/project-quota.txt"
"$base_python" - "$results" <<'PY'
import json,re,sys,time
from pathlib import Path
p=Path(sys.argv[1]); text=(p/'receipts/slurm.txt').read_text()
end=re.search(r'EndTime=(\S+)',text).group(1)
from datetime import datetime
deadline=datetime.fromisoformat(end).timestamp()-120
(p/'receipts/deadline.txt').write_text(str(deadline))
(p/'workflow_status.json').write_text(json.dumps({'state':'running','phase':'setup','updated_unix':time.time()}))
q=(p/'receipts/project-quota.txt').read_text().splitlines()
v=next(x.split() for x in q if x.strip().startswith('/storage/ice1'))
assert int(v[3])-int(v[1].rstrip('*'))>20*1024**2, 'Need 20 GiB project quota headroom'
assert int(v[7])-int(v[5].rstrip('*'))>5000, 'Need 5000 project inode headroom'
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
timeout 1800 curl --fail --location --retry 2 --connect-timeout 30 \
  --dump-header "$results/receipts/vjepa-checkpoint-headers.txt" \
  --output "$work/vjepa2-ac-vitg.pt" \
  https://dl.fbaipublicfiles.com/vjepa2/vjepa2-ac-vitg.pt > "$results/logs/backbone-download.log" 2>&1
test "$(stat -c %s "$work/vjepa2-ac-vitg.pt")" = 11760743310
export PYTHONPATH="$PWD/src:$PWD/scripts"
"$python" -m unittest discover -s tests -p test_visual_frozen_evaluation.py -v > "$results/logs/runner-tests.log" 2>&1
"$python" scripts/run_visual_frozen_evaluation.py \
 --config configs/visual_baselines_fresh_2026-11-21.json \
 --bundle "${DML_BUNDLE:?}" --output "$results" --source "$work/vjepa2" \
 --checkpoint "$work/vjepa2-ac-vitg.pt" --deadline "$(cat "$results/receipts/deadline.txt")" \
 > "$results/workflow.log" 2>&1
