#!/usr/bin/env bash
# Reuse this project's authenticated session without asking an agent for a password.
set -euo pipefail
project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
socket="$project_dir/.local/ice.sock"
if ! ssh -S "$socket" -O check ice-login >/dev/null; then
  printf 'Cannot access the shared SSH session. If it has expired, reconnect in your terminal: bash "%s/cluster/connect.sh"\n' "$project_dir" >&2
  exit 1
fi
exec ssh -S "$socket" -o BatchMode=yes -o ConnectTimeout=15 ice-login "$@"
