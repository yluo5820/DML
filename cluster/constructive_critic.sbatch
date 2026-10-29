#!/usr/bin/env bash
#SBATCH --job-name=dml-action-critic
#SBATCH --account=coc
#SBATCH --partition=ice-cpu
#SBATCH --qos=coc-ice
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --no-requeue
#SBATCH --signal=B:TERM@60
#SBATCH --output=runs/slurm/critic-%j.out
#SBATCH --error=runs/slurm/critic-%j.err

set -euo pipefail
started=$SECONDS
project=${DML_PROJECT:-${SLURM_SUBMIT_DIR:?Submit from the fixed critic checkout}}
cd "$project"
source cluster/guard.sh
require_compute_allocation
test -n "${DML_REVISION:-}"
test "$(git rev-parse HEAD)" = "$DML_REVISION"
test -z "$(git status --porcelain --untracked-files=no)"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 DML_TORCH_FLAVOR=cpu
unset PYTHONPATH
results=${DML_RESULTS:-$HOME/dml-runs/constructive-critic-2026-10-28}
mkdir -p "$results/receipts"
base_python=${DML_PYTHON:-/home/hice1/yluo432/anaconda3/bin/python3.11}
"$base_python" - <<'PY'
import json,subprocess
probe=subprocess.run(['quota','-w','-p'],text=True,capture_output=True)
# ICE can report an unrelated stale mount while still returning a valid home row.
text=probe.stdout
rows=[line.split() for line in text.splitlines() if ':/ice/ice_home/' in line]
if len(rows)!=1 or len(rows[0])<4: raise RuntimeError('Cannot establish home quota')
used,_,limit=[int(v.rstrip('*')) for v in rows[0][1:4]]
free=(limit-used)*1024
print(json.dumps({'home_free_bytes':free,'required_bytes':1024**3,'quota_exit_code':probe.returncode}))
if limit<=0 or free<1024**3: raise RuntimeError('Need 1 GiB home headroom; existing files preserved')
PY
work=$(mktemp -d "${TMPDIR:-/tmp}/dml-critic-${SLURM_JOB_ID}.XXXXXX")
trap 'rm -rf -- "$work"' EXIT
export TMPDIR="$work/tmp"
mkdir -p "$TMPDIR"
git rev-parse HEAD > "$results/receipts/revision-$SLURM_JOB_ID.txt"
scontrol show job "$SLURM_JOB_ID" > "$results/receipts/slurm-$SLURM_JOB_ID.txt"
timeout 1800 bash cluster/setup_training_env.sh "$work/venv"
python="$work/venv/bin/python"
"$python" -m pip freeze > "$results/receipts/packages-$SLURM_JOB_ID.txt"
"$python" -m unittest discover -s tests -v > "$results/receipts/tests-$SLURM_JOB_ID.txt" 2>&1
remaining=$((28800 - (SECONDS-started) - 120))
test "$remaining" -gt 3600
"$python" scripts/local_job_supervisor.py --seconds "$remaining" --cwd "$project" \
  --status "$results/supervisor_status.json" --log "$results/workflow.log" -- \
  "$python" scripts/run_constructive_overnight.py \
    --protocol configs/constructive_critic_2026-10-28.json --output "$results" \
    --cached-scores "$project/runs/ice-cached-scores" \
    --cached-contexts "$project/runs/ice-cached-contexts/source_contexts.json" \
    --workers 16 --budget-seconds "$remaining"
