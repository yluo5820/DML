#!/usr/bin/env bash
# Source before dependency installation or simulation on ICE.
require_compute_allocation() {
  test -n "${SLURM_JOB_ID:-}" || { printf 'A Slurm allocation is required.\n' >&2; return 1; }
  case "$(hostname -s)" in
    *login*|*Login*) printf 'Run on an allocated compute node.\n' >&2; return 1 ;;
  esac
}

require_gpu_allocation() {
  if [ -z "${SLURM_JOB_ID:-}" ]; then
    printf 'Run this script through sbatch or inside a Slurm allocation.\n' >&2
    return 1
  fi
  case "$(hostname -s)" in
    *login*|*Login*)
      printf 'Dependency installation and simulation belong on a compute node.\n' >&2
      return 1
      ;;
  esac
  if [ -z "${SLURM_JOB_GPUS:-}${SLURM_STEP_GPUS:-}" ]; then
    printf 'The selected ICE profile requires an allocated GPU.\n' >&2
    return 1
  fi
  command -v nvidia-smi >/dev/null 2>&1 || {
    printf 'nvidia-smi is unavailable in this allocation.\n' >&2
    return 1
  }
  printf 'Host: %s; Slurm job: %s; GPUs: %s\n' \
    "$(hostname -s)" "$SLURM_JOB_ID" "${SLURM_STEP_GPUS:-${SLURM_JOB_GPUS:-}}"
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
}

require_dml_checkout() {
  local project=$1
  if [ ! -f "$project/pyproject.toml" ] || [ ! -f "$project/requirements/robot.txt" ]; then
    printf 'Expected a DML checkout containing pyproject.toml and requirements/robot.txt: %s\n' "$project" >&2
    return 1
  fi
  if [ ! -f "$project/cluster/ice_profile.json" ]; then
    printf 'DML cluster profile is missing: %s\n' "$project" >&2
    return 1
  fi
}

if [ "${BASH_SOURCE[0]}" = "$0" ]; then
  require_gpu_allocation
fi
