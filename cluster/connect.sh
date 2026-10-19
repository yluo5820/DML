#!/usr/bin/env bash
# Authenticate in your own terminal. Never put passwords or Duo responses in chat.
set -euo pipefail
project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
socket_dir="$project_dir/.local"
mkdir -p "$socket_dir"
chmod 700 "$socket_dir"
socket="$socket_dir/ice.sock"
if ssh -S "$socket" -O check ice-login 2>/dev/null; then
  printf 'An authenticated ICE connection is already available. Return to Codex and say: connected.\n'
  exit 0
fi
ssh -M -S "$socket" -o ControlPersist=1h -o ServerAliveInterval=30 \
  -o ServerAliveCountMax=3 -o ConnectTimeout=15 -fN ice-login
ssh -S "$socket" -O check ice-login
printf 'ICE authentication complete. Return to Codex and say: connected.\n'
