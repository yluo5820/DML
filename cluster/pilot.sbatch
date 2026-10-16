#!/usr/bin/env bash
#SBATCH --job-name=dml-can-pilot
#SBATCH --account=coc
#SBATCH --partition=ice-gpu
#SBATCH --qos=coc-ice
#SBATCH --gres=gpu:h200:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --signal=TERM@60
#SBATCH --output=runs/slurm/pilot-%j.out
#SBATCH --error=runs/slurm/pilot-%j.err

set -euo pipefail
project=${DML_PROJECT:-${SLURM_SUBMIT_DIR:?Submit from the DML checkout}}
source "$project/cluster/guard.sh"
require_gpu_allocation
require_dml_checkout "$project"
cd "$project"
python="$project/.venv-robot/bin/python"
if [ ! -x "$python" ]; then
  printf 'Run cluster/bootstrap.sbatch successfully before collecting the pilot.\n' >&2
  exit 2
fi
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
export MUJOCO_GL=egl
config=${1:-configs/can_pilot.json}
output=${2:-runs/can-pilot}
if [ "$#" -gt 2 ]; then
  printf 'Usage: sbatch cluster/pilot.sbatch [config.json] [output_directory]\n' >&2
  exit 2
fi
exec "$python" -u -m dml_pilot collect --config "$config" --output "$output" --resume
