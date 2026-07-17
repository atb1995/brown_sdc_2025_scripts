#!/bin/bash
# Submits the three fig3 moist Bryan-Fritsch runs as separate SLURM jobs:
#   1) default (LU/FE) scheme, SUPG on
#   2) default (LU/FE) scheme, SUPG off
#   3) MIN-SR-FLEX parallel scheme (unchanged, no SUPG toggle)
#
# Each job runs independently so they can queue/run/fail separately rather
# than sharing one 8-hour walltime as before.

mkdir -p logs

# sbatch --job-name=fwsw_fig3_moist_bf_supg_on \
#        --export=ALL,SCRIPT=moist_bf.py,ARGS="--supg" \
#        run_moist_bf.sbatch

# sbatch --job-name=fwsw_fig3_moist_bf_supg_off \
#        --export=ALL,SCRIPT=moist_bf.py,ARGS="--no-supg" \
#        run_moist_bf.sbatch

sbatch --job-name=fwsw_fig3_moist_bf_minsr \
       --export=ALL,SCRIPT=moist_bf_parallel.py,ARGS="" \
       run_moist_bf.sbatch
