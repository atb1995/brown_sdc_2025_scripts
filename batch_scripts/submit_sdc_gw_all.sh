#!/usr/bin/env bash
# submit_sdc_gw_all.sh — queues one job per dt per setting per qdelta_imp for SK gravity wave
# Edit SETTINGS, QDELTA_IMPS, and DTS below to choose your sweep.
# Usage: bash submit_sdc_gw_all.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
SLURM_SCRIPT="${SCRIPT_DIR}/run/run_sdc_gw.slurm"

# (M, K, QUAD_TYPE, FINAL_UPDATE) settings
SETTINGS=(
    "2 2 RADAU-RIGHT False"
    "2 2 GAUSS True"
    "3 3 GAUSS True"
)
# SETTINGS=(
#     "2 2 RADAU-RIGHT False"
#     "2 2 GAUSS True"
# )
# SETTINGS=(
#     "2 2 RADAU-RIGHT False"
# )
# SETTINGS=(
#     "3 3 GAUSS True"
# )
# Quick single-setting run:
# SETTINGS=("2 2 RADAU-RIGHT False")
# MK_PAIRS=("3 1" "3 2" "3 3")
#MK_PAIRS=("2 1")
QDELTA_IMPS=(LU)

#DTS=(12.0 6.0 3.0 1.5 0.75 0.5)
#DTS=(40.0 30.0 15.0 7.5 3.75 1.875)
DTS=(10.0 5.0 2.5 1.25 0.625)
# DTS=(0.625)
# DTS=(2.5)
total=$(( ${#SETTINGS[@]} * ${#QDELTA_IMPS[@]} * ${#DTS[@]} ))
echo "Submitting ${total} jobs (${#SETTINGS[@]} (M,K) pairs x ${#QDELTA_IMPS[@]} qdelta_imp x ${#DTS[@]} dt values):"
echo "  (M,K) pairs:  ${SETTINGS[*]}"
echo "  qdelta_imp:   ${QDELTA_IMPS[*]}"
echo "  DTs:          ${DTS[*]}"
echo ""

for setting in "${SETTINGS[@]}"; do
    read -r M K QUAD_TYPE FINAL_UPDATE <<< "$setting"
    for qdelta_imp in "${QDELTA_IMPS[@]}"; do
        echo "  M=${M}, K=${K}, qdelta_imp=${qdelta_imp}, quad_type=${QUAD_TYPE}, final_update=${FINAL_UPDATE}:"
        for dt in "${DTS[@]}"; do
            job_id=$(sbatch \
                --ntasks-per-node=48 \
                --export=ALL,REPO_DIR="${REPO_DIR}",DT="${dt}",M="${M}",K="${K}",QDELTA_IMP="${qdelta_imp}",QUAD_TYPE="${QUAD_TYPE}",FINAL_UPDATE="${FINAL_UPDATE}" \
                "${SLURM_SCRIPT}" | awk '{print $NF}')
            echo "    Submitted dt=${dt}  →  job ${job_id}"
        done
        echo ""
    done
done

echo "Done. Check queue with: squeue -u \$USER"
