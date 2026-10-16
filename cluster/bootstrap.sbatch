#!/usr/bin/env bash
#SBATCH --job-name=dml-setup
#SBATCH --account=coc
#SBATCH --partition=ice-gpu
#SBATCH --qos=coc-ice
#SBATCH --gres=gpu:h200:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=runs/slurm/bootstrap-%j.out
#SBATCH --error=runs/slurm/bootstrap-%j.err

set -euo pipefail
project=${DML_PROJECT:-${SLURM_SUBMIT_DIR:?Submit from the DML checkout}}
source "$project/cluster/guard.sh"
require_gpu_allocation
require_dml_checkout "$project"
cd "$project"
project=$(pwd -P)
environment="$project/.venv-robot"
export PIP_CACHE_DIR="$project/.cache/pip"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
mkdir -p "$PIP_CACHE_DIR" artifacts/checkpoints runs/slurm

# Use an available supported interpreter. Do not mutate the VLM environment.
if [ -n "${DML_PYTHON:-}" ]; then
  bootstrap_python=$DML_PYTHON
else
  bootstrap_python=
  for candidate in python3.11 python3.10; do
    if command -v "$candidate" >/dev/null 2>&1; then
      bootstrap_python=$(command -v "$candidate")
      break
    fi
  done
fi
if [ -z "$bootstrap_python" ]; then
  printf 'Python 3.11 or 3.10 is required. Load an available module, or set DML_PYTHON to its interpreter path before submitting.\n' >&2
  exit 2
fi
"$bootstrap_python" -c 'import sys; assert sys.version_info[:2] in ((3, 10), (3, 11)), "DML bootstrap requires Python 3.10 or 3.11"'
if [ ! -e "$environment" ]; then
  "$bootstrap_python" -m venv "$environment"
fi
python="$environment/bin/python"
"$python" -c 'import sys; assert sys.version_info[:2] in ((3, 10), (3, 11)), "Existing DML environment uses an unsupported Python version"'
export PATH="$environment/bin:$PATH"
"$python" -m pip install --upgrade pip setuptools wheel
# egl-probe's legacy build is incompatible with CMake 4.
"$python" -m pip install 'cmake==3.31.6'
case "${DML_TORCH_FLAVOR:-cpu}" in
  cpu) torch_index=https://download.pytorch.org/whl/cpu ;;
  cu124) torch_index=https://download.pytorch.org/whl/cu124 ;;
  *) printf 'DML_TORCH_FLAVOR must be cpu or cu124.\n' >&2; exit 2 ;;
esac
"$python" -m pip install --index-url "$torch_index" 'torch==2.5.1' 'torchvision==0.20.1'
"$python" -m pip install -r requirements/robot.txt
# The local no-render setup may install robomimic separately with --no-deps.
# Linux bootstrap installs its declared dependencies with the CMake pin above.
"$python" -m pip install 'robomimic==0.3.0'
"$python" -m pip install -e .
"$python" -m pip check

# Fetch only this small public checkpoint; never copy another project's weights.
"$python" - <<'PY'
import hashlib
import os
from pathlib import Path
import urllib.request

url = 'https://downloads.cs.stanford.edu/downloads/rt_benchmark/model_zoo/can/bc_rnn/can_ph_low_dim_epoch_1150_succ_100.pth'
expected = '7a0c9b63d38bc5f792dbd3f26f56a04147d11d65e4d9c468c30261f7d79f5e81'
target = Path('artifacts/checkpoints/can_ph_low_dim_epoch_1150_succ_100.pth')
temporary = target.with_suffix(f'.download-{os.environ["SLURM_JOB_ID"]}')
if target.exists():
    if hashlib.sha256(target.read_bytes()).hexdigest() != expected:
        raise SystemExit(f'Existing checkpoint checksum differs; inspect {target} before replacing it.')
else:
    try:
        with urllib.request.urlopen(url, timeout=60) as response, temporary.open('wb') as output:
            while chunk := response.read(1024 * 1024):
                output.write(chunk)
        if hashlib.sha256(temporary.read_bytes()).hexdigest() != expected:
            raise SystemExit('Downloaded checkpoint checksum differs from the inspected official release.')
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
print(f'Checkpoint verified: {target} ({target.stat().st_size:,} bytes)')
PY

"$python" - <<'PY'
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import torch

# Import all three to expose environment issues before queuing collection.
import mujoco
import robomimic
import robosuite

receipt = {
    'slurm_job_id': os.environ['SLURM_JOB_ID'],
    'host': platform.node(),
    'python': sys.version,
    'executable': sys.executable,
    'packages': {name: metadata.version(name) for name in ('torch', 'torchvision', 'robomimic', 'robosuite', 'mujoco')},
    'cuda_available': torch.cuda.is_available(),
    'torch_cuda_build': torch.version.cuda,
    'validation': 'Dependency imports and checkpoint checksum only; rollout validation is the next step.',
}
revision = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True)
receipt['git_revision'] = revision.stdout.strip() if revision.returncode == 0 else None
path = Path('runs/slurm') / f'bootstrap-{os.environ["SLURM_JOB_ID"]}.json'
path.write_text(json.dumps(receipt, indent=2) + '\n')
path.with_suffix('.freeze.txt').write_text(subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], text=True))
print(json.dumps(receipt, indent=2))
PY
