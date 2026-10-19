#!/usr/bin/env bash
# Install a disposable environment on an allocated compute node.
set -euo pipefail
project=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
source "$project/cluster/guard.sh"
case "${DML_TORCH_FLAVOR:-cu124}" in
  cu124) require_gpu_allocation; torch_index=https://download.pytorch.org/whl/cu124 ;;
  cpu) require_compute_allocation; torch_index=https://download.pytorch.org/whl/cpu ;;
  *) printf 'Unsupported PyTorch flavor.\n' >&2; exit 2 ;;
esac
test "$#" -eq 1
environment=$1
test ! -e "$environment"
python_base=${DML_PYTHON:-/home/hice1/yluo432/anaconda3/bin/python3.11}
"$python_base" -m venv "$environment"
python="$environment/bin/python"
export PATH="$environment/bin:$PATH"
export PIP_NO_CACHE_DIR=1 PYTHONNOUSERSITE=1
unset PYTHONPATH
"$python" -m pip install 'pip==25.0.1' 'setuptools==75.8.0' 'wheel==0.45.1' 'cmake==3.31.6'
"$python" -m pip install --index-url "$torch_index" 'torch==2.5.1' 'torchvision==0.20.1'
"$python" -m pip install -r "$project/requirements/baselines.txt" 'robomimic==0.3.0'
"$python" -m pip install --no-deps -e "$project"
"$python" -m pip check
"$python" - <<'PY'
import os, torch, mujoco, robosuite, robomimic, diffusers, sklearn
if os.environ.get('DML_TORCH_FLAVOR', 'cu124') == 'cu124':
    assert torch.cuda.is_available(), 'Expected usable CUDA; refusing CPU fallback'
    print('CUDA device:', torch.cuda.get_device_name())
assert torch.__version__.split('+')[0] == '2.5.1'
PY
