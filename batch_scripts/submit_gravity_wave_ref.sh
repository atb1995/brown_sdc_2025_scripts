#!/usr/bin/env bash
# submit_gravity_wave_ref.sh — submit the plottable gravity-wave figure run.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
SLURM="${SCRIPT_DIR}/run/run_gravity_wave.slurm"

jid=$(sbatch -J fwsw_gw_ref --export=ALL,REPO_DIR="${REPO_DIR}" "${SLURM}" | awk '{print $NF}')
echo "Submitted gravity-wave reference job: ${jid}"
