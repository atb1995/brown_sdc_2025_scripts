#!/usr/bin/env bash
# submit_w1_true.sh — submit the Williamson-1 reference solution job.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
SLURM="${SCRIPT_DIR}/run/w1_true.slurm"

jid=$(sbatch -J fwsw_w1_true --export=ALL,REPO_DIR="${REPO_DIR}" "${SLURM}" | awk '{print $NF}')
echo "Submitted w1 true/reference job: ${jid}"
