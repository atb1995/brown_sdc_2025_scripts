#!/usr/bin/env bash
# submit_sdc_gw_all.sh — queues one job per dt per (M,K) pair per qdelta_imp for SK gravity wave
# MK pairs: (2,2), (2,3), (3,4), (3,5), (4,6)
# qdelta_imp options: BE, LU
# Usage: bash submit_sdc_gw_all.sh
set -euo pipefail

SLURM_SCRIPT="$(dirname "$0")/run_sdc_gw.slurm"

# (M, K) pairs
MK_PAIRS=("2 1" "2 2" "3 3")
# MK_PAIRS=("3 1" "3 2" "3 3")
#MK_PAIRS=("2 1")
QDELTA_IMPS=(LU)
#DTS=(12.0 6.0 3.0 1.5 0.75 0.5)
DTS=(40.0 30.0 15.0 7.5 3.75 1.875)
DTS=(10.0 5.0 2.5 1.25 0.625)
total=$(( ${#MK_PAIRS[@]} * ${#QDELTA_IMPS[@]} * ${#DTS[@]} ))
echo "Submitting ${total} jobs (${#MK_PAIRS[@]} (M,K) pairs x ${#QDELTA_IMPS[@]} qdelta_imp x ${#DTS[@]} dt values):"
echo "  (M,K) pairs:  ${MK_PAIRS[*]}"
echo "  qdelta_imp:   ${QDELTA_IMPS[*]}"
echo "  DTs:          ${DTS[*]}"
echo ""

for mk in "${MK_PAIRS[@]}"; do
    M=$(echo $mk | awk '{print $1}')
    K=$(echo $mk | awk '{print $2}')
    for qdelta_imp in "${QDELTA_IMPS[@]}"; do
        echo "  M=${M}, K=${K}, qdelta_imp=${qdelta_imp}:"
        for dt in "${DTS[@]}"; do
            job_id=$(sbatch \
                --ntasks-per-node=24 \
                --export=ALL,DT="${dt}",M="${M}",K="${K}",QDELTA_IMP="${qdelta_imp}" \
                "${SLURM_SCRIPT}" | awk '{print $NF}')
            echo "    Submitted dt=${dt}  →  job ${job_id}"
        done
        echo ""
    done
done

echo "Done. Check queue with: squeue -u \$USER"
