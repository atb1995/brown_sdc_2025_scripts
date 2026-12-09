#!/usr/bin/env bash
# submit_rk_w6.sh — submit the RK4 Williamson-6 convergence reference run.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
SLURM="${SCRIPT_DIR}/run/run_rk_w6.slurm"

jid=$(sbatch -J fwsw_w6_rk4 --export=ALL,REPO_DIR="${REPO_DIR}" "${SLURM}" | awk '{print $NF}')
echo "Submitted w6 RK4 job: ${jid}"
