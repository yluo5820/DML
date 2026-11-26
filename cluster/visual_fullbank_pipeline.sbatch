#!/usr/bin/env bash
#SBATCH --job-name=dml-visual-fullbank
#SBATCH --account=coc
#SBATCH --partition=ice-gpu
#SBATCH --qos=coc-ice
#SBATCH --gres=gpu:h200:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=15:55:00
#SBATCH --no-requeue
#SBATCH --signal=B:TERM@120
#SBATCH --output=runs/slurm/visual-fullbank-%j.out
#SBATCH --error=runs/slurm/visual-fullbank-%j.err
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
work=$(mktemp -d "${TMPDIR:-/tmp}/dml-visual-fullbank-${SLURM_JOB_ID}.XXXXXX")
finish() {
  code=$?
  "$base_python" - "$results" "$code" <<'PY'
import json,sys,time
from pathlib import Path
p=Path(sys.argv[1]);code=int(sys.argv[2]);f=p/'workflow_status.json'
s=json.loads(f.read_text()) if f.exists() else {}
passed=code==0 and s.get('state')=='complete' and s.get('passed') is True
(p/'supervisor_status.json').write_text(json.dumps({'state':'complete' if passed else 'failed','exit_code':code,'passed':passed,'updated_unix':time.time()},indent=2)+'\n')
PY
  rm -rf -- "$work"
}
trap finish EXIT
export TMPDIR="$work/tmp" UV_CACHE_DIR="$work/uv-cache" UV_PYTHON_INSTALL_DIR="$work/python"
export UV_PROJECT_ENVIRONMENT="$work/venv" HF_HOME="$work/huggingface" NUMBA_CACHE_DIR="$work/numba"
mkdir -p "$TMPDIR"
test "$(df -Pk "$work" | awk 'NR==2 {print $4}')" -gt 20971520
git archive "$DML_REVISION" src scripts cluster configs tests | gzip > "$results/receipts/dml-source.tar.gz"
printf '%s\n' "$DML_REVISION" > "$results/receipts/dml-revision.txt"
scontrol show job "$SLURM_JOB_ID" > "$results/receipts/slurm.txt"
nvidia-smi > "$results/receipts/nvidia-smi.txt"
sacct -n -X -j 7244941 --format=JobID,State,ElapsedRaw,AllocCPUS,AllocTRES%80 -P > "$results/receipts/previous-allocation.txt"
lfs quota -u "$USER" /storage/ice1 > "$results/receipts/project-quota.txt"
"$base_python" - "$results" <<'PY'
import json,re,sys,time
from datetime import datetime
from pathlib import Path
p=Path(sys.argv[1]);previous=(p/'receipts/previous-allocation.txt').read_text().strip().split('|')
assert previous[0]=='7244941' and previous[1]=='FAILED' and previous[2]=='207' and previous[3]=='18'
assert 'gres/gpu=1' in previous[4]
end=re.search(r'EndTime=(\S+)',(p/'receipts/slurm.txt').read_text()).group(1)
(p/'receipts/deadline.txt').write_text(str(datetime.fromisoformat(end).timestamp()-120))
(p/'workflow_status.json').write_text(json.dumps({'state':'running','phase':'setup','updated_unix':time.time()}))
v=next(x.split() for x in (p/'receipts/project-quota.txt').read_text().splitlines() if x.strip().startswith('/storage/ice1'))
assert int(v[3])-int(v[1].rstrip('*'))>10*1024**2,'Need 10 GiB project quota headroom'
assert int(v[7])-int(v[5].rstrip('*'))>8000,'Need 8000 project inode headroom'
PY
timeout 300 "$base_python" -m pip install --quiet --no-cache-dir --target "$work/uv-tool" uv==0.11.28
uv="$work/uv-tool/bin/uv"
timeout 300 git clone --quiet https://github.com/ankile/mulligan.git "$work/reference"
git -C "$work/reference" checkout --quiet bc42da1fe42274e41b59e6d5c84d4fceb7ad5ef8
git -C "$work/reference" archive HEAD | gzip > "$results/receipts/reference-source.tar.gz"
timeout 2400 "$uv" sync --project "$work/reference" --frozen --no-dev --python 3.12 > "$results/logs/setup.log" 2>&1
python="$work/venv/bin/python"
timeout 300 "$uv" pip install --python "$python" --no-deps timm==1.0.22 >> "$results/logs/setup.log" 2>&1
"$uv" pip freeze --python "$python" > "$results/receipts/packages.txt"
export PYTHONPATH="$PWD/src:$PWD/scripts"
"$python" -m unittest discover -s tests -p test_visual_fullbank*.py -v > "$results/logs/tests.log" 2>&1
"$python" scripts/run_visual_fullbank_pipeline.py --config configs/visual_fullbank_2026-11-26.json \
 --previous "${DML_PREVIOUS:?}" --parent "${DML_PARENT:?}" --bundle "${DML_BUNDLE:?}" --output "$results" \
 --deadline "$(cat "$results/receipts/deadline.txt")" > "$results/workflow.log" 2>&1
