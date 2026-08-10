#!/usr/bin/env bash
# submit_imex_w6_all.sh — queues one Slurm job per scheme per dt for W6
# Usage: bash submit_imex_w6_all.sh
set -euo pipefail

SLURM_SCRIPT="$(dirname "$0")/run_imex_w6.slurm"

SCHEMES=(imex_ark3 imex_ark4 imex_ssp3)
# SCHEMES=(imex_ark4)
# SCHEMES=(imex_ssp3)
DTS=(480 240 120 60 30)
DTS=(360 240 120 60 30)
DTS=(400 300)
DTS=(450)
DTS=(400 360 300 240 120 60 30)
#DTS=(30)
total=$(( ${#SCHEMES[@]} * ${#DTS[@]} ))
echo "Submitting ${total} jobs (${#SCHEMES[@]} schemes x ${#DTS[@]} dt values):"
echo "  Schemes: ${SCHEMES[*]}"
echo "  DTs:     ${DTS[*]}"
echo ""

for scheme in "${SCHEMES[@]}"; do
    echo "  Scheme: ${scheme}"
    for dt in "${DTS[@]}"; do
        job_id=$(sbatch \
            --export=ALL,SCHEME="${scheme}",DT="${dt}" \
            "${SLURM_SCRIPT}" | awk '{print $NF}')
        echo "    Submitted dt=${dt}  →  job ${job_id}"
    done
    echo ""
done

echo "Done. Check queue with: squeue -u \$USER"
