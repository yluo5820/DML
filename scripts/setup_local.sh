#!/usr/bin/env bash
# Invoke with a Python 3.10 or 3.11 executable as the first argument.
set -euo pipefail
cd "$(dirname "$0")/.."
python=${1:-python3.11}
"$python" -c 'import sys; assert sys.version_info[:2] in ((3,10),(3,11)), "Use Python 3.10 or 3.11"'
if [ ! -d .venv ]; then
  "$python" -m venv .venv
fi
.venv/bin/python -c 'import sys; assert sys.version_info[:2] in ((3,10),(3,11)), "Existing .venv has incompatible Python"'
.venv/bin/python -m pip install -r requirements/robot.txt
.venv/bin/python -m pip install --no-deps robomimic==0.3.0
.venv/bin/python -m pip install -e .
.venv/bin/python scripts/fetch_checkpoint.py
.venv/bin/python -m unittest discover -s tests -v
