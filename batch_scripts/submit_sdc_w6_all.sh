#!/usr/bin/env bash
# submit_sdc_w6_all.sh — queues one job per dt per setting per qdelta_imp for W6
# Edit SETTINGS, QDELTA_IMPS, and DTS below to choose your sweep.
# Usage: bash submit_sdc_w6_all.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
SLURM_SCRIPT="${SCRIPT_DIR}/run/run_sdc_w6.slurm"

# (M, K, QUAD_TYPE, FINAL_UPDATE) settings
SETTINGS=(
"2 2 RADAU-RIGHT False"
"2 2 GAUSS True"
"3 3 GAUSS True"
)
# SETTINGS=(
# "3 3 GAUSS True"
# )
# SETTINGS=(
# "2 2 GAUSS True"
# )
# SETTINGS=(
#     "2 2 RADAU-RIGHT False"
# )
# Quick single-setting run:
# SETTINGS=("2 2 RADAU-RIGHT False")

QDELTA_IMPS=(LU)

DTS=(400 360 300 240 120 60 30)
#DTS=(240)
total=$(( ${#SETTINGS[@]} * ${#QDELTA_IMPS[@]} * ${#DTS[@]} ))
echo "Submitting ${total} jobs (${#SETTINGS[@]} (M,K,quad_type,final_update) settings x ${#QDELTA_IMPS[@]} qdelta_imp x ${#DTS[@]} dt values):"
echo "  settings:    ${SETTINGS[*]}"
echo "  qdelta_imp:  ${QDELTA_IMPS[*]}"
echo "  DTs:         ${DTS[*]}"
echo ""

for setting in "${SETTINGS[@]}"; do
read -r M K QUAD_TYPE FINAL_UPDATE <<< "$setting"
for qdelta_imp in "${QDELTA_IMPS[@]}"; do
echo "  M=${M}, K=${K}, qdelta_imp=${qdelta_imp}, quad_type=${QUAD_TYPE}, final_update=${FINAL_UPDATE}:"
for dt in "${DTS[@]}"; do
job_id=$(sbatch \
--ntasks-per-node=24 \
--export=ALL,REPO_DIR="${REPO_DIR}",DT="${dt}",M="${M}",K="${K}",QDELTA_IMP="${qdelta_imp}",QUAD_TYPE="${QUAD_TYPE}",FINAL_UPDATE="${FINAL_UPDATE}" \
"${SLURM_SCRIPT}" | awk '{print $NF}')
echo "    Submitted dt=${dt}  →  job ${job_id}"
done
echo ""
done
done

echo "Done. Check queue with: squeue -u \$USER"
