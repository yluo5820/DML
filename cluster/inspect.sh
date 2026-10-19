#!/usr/bin/env bash
# Read-only checks. No installation, training, allocation or job submission.
set -euo pipefail
project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p "$project_dir/.local"
chmod 700 "$project_dir/.local"
report="$project_dir/.local/ice-inspect-$(date -u +%Y%m%dT%H%M%SZ).txt"
bash "$project_dir/cluster/ssh.sh" 'bash -l -s' <<'REMOTE' | tee "$report"
set -u
probe() {
  printf '\nCommand:'
  printf ' %q' "$@"
  printf '\n'
  timeout 20 "$@" || printf 'Probe unavailable or failed (exit %s).\n' "$?"
}
probe hostname -f
probe id -un
probe squeue -u "$(id -un)" -o '%.12i %.24j %.12T %.16P %.12a %.16q %.12l'
probe sacctmgr -n -P show assoc where user="$(id -un)" format=Cluster,Account,User,Partition,QOS,DefaultQOS
probe sacctmgr -n -P show qos where name=coc-ice format=Name,MaxWall,MaxTRESPerJob,MaxTRESPU,MaxTRESMinsPerJob,GrpTRES,MaxSubmitPU
probe scontrol show partition ice-cpu
probe scontrol show partition ice-gpu
probe sinfo -p ice-gpu -o '%P|%a|%l|%G'
probe bash -lc 'command -v python3.11 python3.10 python3 git rsync; python3.11 --version'
probe df -h /storage/ice1/9/8/yluo432
probe bash -lc 'test -w /storage/ice1/9/8/yluo432 && printf "DML parent directory is writable.\n"; if test -e /storage/ice1/9/8/yluo432/dml-pilot; then ls -ld /storage/ice1/9/8/yluo432/dml-pilot; else printf "DML checkout is absent.\n"; fi'
printf '\nInspection complete. No jobs submitted or environments changed.\n'
REMOTE
printf '\nSaved: %s\n' "$report"
