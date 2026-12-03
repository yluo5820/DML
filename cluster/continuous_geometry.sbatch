#!/usr/bin/env bash
#SBATCH --job-name=dml-continuous-geometry
#SBATCH --account=coc
#SBATCH --partition=ice-cpu
#SBATCH --qos=coc-ice
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --no-requeue
#SBATCH --signal=B:TERM@60
#SBATCH --output=runs/slurm/continuous-geometry-%j.out
#SBATCH --error=runs/slurm/continuous-geometry-%j.err

set -euo pipefail
started=$SECONDS
project=${DML_PROJECT:-${SLURM_SUBMIT_DIR:?}}
cd "$project"
source cluster/guard.sh
require_compute_allocation
test -n "${DML_REVISION:-}"
test "$(git rev-parse HEAD)" = "$DML_REVISION"
test -z "$(git status --porcelain --untracked-files=no)"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 DML_TORCH_FLAVOR=cpu
unset PYTHONPATH
results=${DML_RESULTS:-$HOME/dml-runs/continuous-geometry-2026-11-01}
mkdir -p "$results/receipts"
base_python=${DML_PYTHON:-/home/hice1/yluo432/anaconda3/bin/python3.11}
"$base_python" - <<'PY'
import subprocess
probe=subprocess.run(['quota','-w','-p'],text=True,capture_output=True)
rows=[line.split() for line in probe.stdout.splitlines() if ':/ice/ice_home/' in line]
assert len(rows)==1, 'Cannot establish home quota'
used,_,limit=[int(v.rstrip('*')) for v in rows[0][1:4]]
print({'home_free_bytes':(limit-used)*1024,'required_bytes':1024**3},flush=True)
assert limit>0 and (limit-used)*1024>=1024**3, 'Home headroom below 1 GiB; existing files preserved'
PY
work=$(mktemp -d "${TMPDIR:-/tmp}/dml-continuous-${SLURM_JOB_ID}.XXXXXX")
trap 'rm -rf -- "$work"' EXIT
export TMPDIR="$work/tmp" MPLCONFIGDIR="$work/matplotlib"
mkdir -p "$TMPDIR"
git rev-parse HEAD > "$results/receipts/revision-$SLURM_JOB_ID.txt"
git archive "$DML_REVISION" scripts src configs requirements cluster tests pyproject.toml > "$results/receipts/source-$SLURM_JOB_ID.tar"
scontrol show job "$SLURM_JOB_ID" > "$results/receipts/slurm-$SLURM_JOB_ID.txt"
timeout 1800 bash cluster/setup_training_env.sh "$work/venv"
python="$work/venv/bin/python"
"$python" -m pip freeze > "$results/receipts/packages-$SLURM_JOB_ID.txt"
"$python" -m unittest discover -s tests -p 'test_continuous_geometry.py' -v > "$results/receipts/tests-$SLURM_JOB_ID.txt" 2>&1
"$python" -m unittest discover -s tests -p 'test_mechanism*.py' -v >> "$results/receipts/tests-$SLURM_JOB_ID.txt" 2>&1
"$python" -m unittest discover -s tests -p 'test_paired_supervision.py' -v >> "$results/receipts/tests-$SLURM_JOB_ID.txt" 2>&1
remaining=$((7200 - (SECONDS-started) - 120))
test "$remaining" -gt 3600
"$python" scripts/local_job_supervisor.py --seconds "$remaining" --cwd "$project" \
  --status "$results/supervisor_status.json" --log "$results/workflow.log" -- \
  "$python" scripts/run_continuous_geometry.py --protocol configs/continuous_geometry_2026-11-01.json \
    --output "$results" --workers "${SLURM_CPUS_PER_TASK}" --budget-seconds "$remaining"
