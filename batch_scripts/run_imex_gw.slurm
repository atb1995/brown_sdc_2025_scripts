#!/bin/bash
#SBATCH --job-name=sk_imex
#SBATCH --output=logs/sk_imex_%j.out
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=48
#SBATCH --mem=90G
#SBATCH --exclusive
#SBATCH --distribution=block:block
set -euo pipefail

# -----------------------------------------
# Modules & environment
# -----------------------------------------
module purge
module load PrgEnv-gnu
module load cray-python
module swap cray-mpich/9.1.0 cray-mpich/8.1.30

export GUSTO_ENV=/home/u35z/alexbrown.u35z/gusto_apr26/venv-gusto
export PETSC_DIR=~/gusto_apr26/petsc PETSC_ARCH=arch-firedrake-default
export LIBSUPERMESH_DIR=$GUSTO_ENV/lib/python3.11/site-packages/libsupermesh
export LD_LIBRARY_PATH=$PETSC_DIR/$PETSC_ARCH/lib:$LIBSUPERMESH_DIR/lib:$LD_LIBRARY_PATH
export PYOP2_CACHE_DIR="/tmp/pyop2-cache-${SLURM_JOB_ID}"
export FIREDRAKE_TSFC_KERNEL_CACHE_DIR="/tmp/tsfc-cache-${SLURM_JOB_ID}"
mkdir -p "$PYOP2_CACHE_DIR" "$FIREDRAKE_TSFC_KERNEL_CACHE_DIR"
source $GUSTO_ENV/bin/activate
export OMP_NUM_THREADS=1

# -----------------------------------------
# Validate injected variables
# -----------------------------------------
if [ -z "${DT:-}" ]; then
    echo "ERROR: DT not set. Use submit_imex_gw_all.sh to submit this script." >&2
    exit 1
fi
if [ -z "${SCHEME:-}" ]; then
    echo "ERROR: SCHEME not set. Use submit_imex_gw_all.sh to submit this script." >&2
    exit 1
fi

# -----------------------------------------
# User configuration
# -----------------------------------------
NCOLUMNS=900
NLAYERS=30
TMAX=3000.0
CORES=48
dt="${DT}"
dumpfreq=$(echo "$TMAX / $dt" | bc)
dirname="sk_nonhydrostatic_dt$(echo ${dt} | sed 's/\./p/')_${NCOLUMNS}x${NLAYERS}_${SCHEME}"

PYTHON_SCRIPT="/projects/u35z/brown_sdc_2025_scripts/test_cases/gw_wallclock_err/${SCHEME}/skamarock_klemp_nonhydrostatic.py"

# -----------------------------------------
# Prepare output directory
# -----------------------------------------
OUTPUT_DIR="/projects/u35z/gw_wallclock_err/${SCHEME}"
mkdir -p "${OUTPUT_DIR}/logs"
cd "${OUTPUT_DIR}"
rm -rf "${OUTPUT_DIR}/results/${dirname}"*

RESULTS_CSV="results_time_vs_error_paper_final2_${SCHEME}_${NCOLUMNS}x${NLAYERS}.csv"
if [ ! -f "${RESULTS_CSV}" ]; then
    echo "scheme,dt_s,tmax_s,ncells_per_edge,elapsed_s,ksp_its" > "${RESULTS_CSV}"
fi

OUTLOG="logs/${SCHEME}_${NCOLUMNS}x${NLAYERS}_dt${dt}.log"
echo "=== [Starting SK gravity wave: scheme=${SCHEME}, ${NCOLUMNS}x${NLAYERS}, dt=${dt}, cores=${CORES}] ==="
date
echo ">>> dirname=${dirname}, dumpfreq=${dumpfreq}"

# -----------------------------------------
# Run
# -----------------------------------------
srun --ntasks="${CORES}" \
     --hint=nomultithread \
     --cpu_bind=cores \
     python3 "${PYTHON_SCRIPT}" \
         --ncolumns  "${NCOLUMNS}" \
         --nlayers   "${NLAYERS}"  \
         --dt        "${dt}"       \
         --tmax      "${TMAX}"     \
         --dumpfreq  "${dumpfreq}" \
         --dirname   "${dirname}"  \
         -log_view \
     2>&1 | tee "${OUTLOG}"

# -----------------------------------------
# Extract timing result and append to CSV
# -----------------------------------------
if grep -q "^RESULT," "${OUTLOG}"; then
    grep "^RESULT," "${OUTLOG}" | sed 's/^RESULT,//' >> "${RESULTS_CSV}"
else
    echo "WARNING: no RESULT line found in ${OUTLOG}" >&2
fi

echo "=== [Run complete] ==="
date
