#!/bin/bash
# submit_imex_gw_all.sh — queues one Slurm job per scheme per dt value for SK gravity wave
# Usage: bash submit_imex_gw_all.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
SLURM_SCRIPT="${SCRIPT_DIR}/run/run_imex_gw.slurm"
SCHEMES=(imex_ark3 imex_ark4 imex_ark5 imex_ssp3)
SCHEMES=(imex_ssp3 imex_ark3 imex_ark4)
#SCHEMES=(imex_ssp3)
DTS=(10 5 2.5 1.25 0.625)

total=$(( ${#SCHEMES[@]} * ${#DTS[@]} ))
echo "Submitting ${total} jobs (${#SCHEMES[@]} schemes x ${#DTS[@]} dt values):"
echo "  Schemes: ${SCHEMES[*]}"
echo "  DTs:     ${DTS[*]}"
echo ""

for scheme in "${SCHEMES[@]}"; do
    echo "  Scheme: ${scheme}"
    for dt in "${DTS[@]}"; do
        job_id=$(sbatch \
            --export=ALL,REPO_DIR="${REPO_DIR}",SCHEME="${scheme}",DT="${dt}" \
            "${SLURM_SCRIPT}" | awk '{print $NF}')
        echo "    Submitted dt=${dt}  →  job ${job_id}"
    done
    echo ""
done

echo "Done. Check queue with: squeue -u \$USER"
