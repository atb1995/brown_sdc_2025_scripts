#!/usr/bin/env bash
# submit_rk_gw.sh — submit the RK4 gravity-wave convergence reference run.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
SLURM="${SCRIPT_DIR}/run/run_rk_gw.slurm"

jid=$(sbatch -J fwsw_gw_rk4 --export=ALL,REPO_DIR="${REPO_DIR}" "${SLURM}" | awk '{print $NF}')
echo "Submitted gravity-wave RK4 job: ${jid}"
