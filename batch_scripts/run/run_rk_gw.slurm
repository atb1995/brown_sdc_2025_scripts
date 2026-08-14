#!/bin/bash
#SBATCH --job-name=sk_1km_20L_rk4
#SBATCH --output=logs/sk_1km_20L_rk4_%j.out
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
source $GUSTO_ENV/bin/activate
export OMP_NUM_THREADS=1

# -----------------------------------------
# User configuration
# -----------------------------------------
NCOLUMNS=900
NLAYERS=30
DT=0.1
TMAX=3000.0
CORES=48

# -----------------------------------------
# Derived
# -----------------------------------------
dumpfreq=$(echo "$TMAX / $DT" | bc)
dirname="sk_nonhydrostatic_0.33km_30L_dt${DT}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -n "${REPO_DIR:-}" ]; then
    REPO_DIR="${REPO_DIR}"
elif [ -n "${SLURM_SUBMIT_DIR:-}" ] && [ -d "${SLURM_SUBMIT_DIR}/../test_cases" ]; then
    REPO_DIR="$(cd "${SLURM_SUBMIT_DIR}/.." && pwd)"
else
    REPO_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
fi
TEST_CASES_DIR="${REPO_DIR}/test_cases"
if [ ! -d "${TEST_CASES_DIR}" ]; then
    echo "ERROR: Could not resolve test_cases directory (REPO_DIR=${REPO_DIR})." >&2
    exit 1
fi
DATA_ROOT="${FWSW_DATA_ROOT:-/projects/u35z/fwsw_paper_data}"
PYTHON_SCRIPT="${TEST_CASES_DIR}/gw_wallclock_err/rk4/skamarock_klemp_nonhydrostatic.py"

# -----------------------------------------
# Prepare output directory
# -----------------------------------------
OUTPUT_DIR="${DATA_ROOT}/gw_convergence/rk4"
mkdir -p "${OUTPUT_DIR}/logs"
cd "${OUTPUT_DIR}"

rm -rf results/${dirname}

RESULTS_CSV="gw_convergence_rk_timing_${NCOLUMNS}x${NLAYERS}.csv"
if [ ! -f "${RESULTS_CSV}" ]; then
    echo "ncolumns,nlayers,dt_s,tmax_s,elapsed_s" > "${RESULTS_CSV}"
fi

OUTLOG="logs/rk4_1km_20L_dt${DT}.log"

echo "=== [Starting S&K nonhydrostatic: ncolumns=${NCOLUMNS}, nlayers=${NLAYERS}, dt=${DT}, cores=${CORES}] ==="
date
echo ">>> dirname=${dirname}, dumpfreq=${dumpfreq} (output at end only)"

# -----------------------------------------
# Run
# -----------------------------------------
srun --ntasks="${CORES}" \
     --hint=nomultithread \
     --cpu_bind=cores \
     python3 "${PYTHON_SCRIPT}" \
         --ncolumns  "${NCOLUMNS}" \
         --nlayers   "${NLAYERS}"  \
         --dt        "${DT}"       \
         --tmax      "${TMAX}"     \
         --dumpfreq  "${dumpfreq}" \
         --dirname   "${dirname}"  \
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
