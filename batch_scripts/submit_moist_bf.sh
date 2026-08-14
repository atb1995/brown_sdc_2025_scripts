#!/usr/bin/env bash
# Submits the three fig3 moist Bryan-Fritsch runs as separate SLURM jobs:
#   1) default (LU/FE) scheme, SUPG on
#   2) default (LU/FE) scheme, SUPG off
#   3) MIN-SR-FLEX parallel scheme (unchanged, no SUPG toggle)
#
# Each job runs independently so they can queue/run/fail separately rather
# than sharing one 8-hour walltime as before.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
SLURM="${SCRIPT_DIR}/run/run_moist_bf.slurm"

mkdir -p "${SCRIPT_DIR}/logs"

sbatch --job-name=fwsw_moist_bf_supg_on \
       --export=ALL,REPO_DIR="${REPO_DIR}",RUN_MODE=supg_on \
       "${SLURM}"

sbatch --job-name=fwsw_moist_bf_supg_off \
       --export=ALL,REPO_DIR="${REPO_DIR}",RUN_MODE=supg_off \
       "${SLURM}"

sbatch --job-name=fwsw_moist_bf_minsr \
       --export=ALL,REPO_DIR="${REPO_DIR}",RUN_MODE=minsr \
       "${SLURM}"
