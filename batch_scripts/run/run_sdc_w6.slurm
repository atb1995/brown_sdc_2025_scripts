#!/bin/bash
#SBATCH --job-name=sdc_w6
#SBATCH --output=logs/sdc_w6_%j.out
#SBATCH --time=10:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=24
#SBATCH --mem=60G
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
# Validate injected variables
# -----------------------------------------
for var in DT M K QDELTA_IMP QUAD_TYPE FINAL_UPDATE; do
if [ -z "${!var:-}" ]; then
echo "ERROR: ${var} not set. Use submit_sdc_w6_all.sh to submit this script." >&2
exit 1
fi
done

# -----------------------------------------
# User configuration
# -----------------------------------------
NCELLS=128
TMAX=86400.0   # 1 day
CORES=24
dt="${DT}"
dumpfreq=$(echo "$TMAX / $dt" | bc)
dirname="williamson6_dt$(echo ${dt} | sed 's/\./p/')_C${NCELLS}_sdc_M${M}_K${K}_${QDELTA_IMP}_${QUAD_TYPE}"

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
PYTHON_SCRIPT="${TEST_CASES_DIR}/w6_wallclock_err/sdc/williamson_6.py"

# -----------------------------------------
# Prepare output directory
# -----------------------------------------
OUTPUT_DIR="${DATA_ROOT}/w6_convergence/sdc"
mkdir -p "${OUTPUT_DIR}/logs"
cd "${OUTPUT_DIR}"
rm -rf "${OUTPUT_DIR}/results/${dirname}"*

RESULTS_CSV="w6_convergence_sdc_timing_C${NCELLS}_M${M}_K${K}_${QDELTA_IMP}_${QUAD_TYPE}.csv"
if [ ! -f "${RESULTS_CSV}" ]; then
echo "scheme,dt_s,tmax_s,ncells_per_edge,elapsed_s,M,k,qdelta_imp" > "${RESULTS_CSV}"
fi

OUTLOG="logs/sdc_C${NCELLS}_M${M}_K${K}_${QDELTA_IMP}_${QUAD_TYPE}_dt${dt}.log"
echo "=== [Starting SDC W6: M=${M}, K=${K}, qdelta_imp=${QDELTA_IMP}, quad_type=${QUAD_TYPE}, final_update=${FINAL_UPDATE}, C${NCELLS}, dt=${dt}, cores=${CORES}] ==="
date
echo ">>> dirname=${dirname}, dumpfreq=${dumpfreq}"

# -----------------------------------------
# Run
# -----------------------------------------
srun --ntasks="${CORES}" \
--hint=nomultithread \
--cpu_bind=cores \
python3 "${PYTHON_SCRIPT}" \
--ncells_per_edge "${NCELLS}"       \
--dt              "${dt}"           \
--tmax            "${TMAX}"         \
--dumpfreq        "${dumpfreq}"     \
--dirname         "${dirname}"      \
--M               "${M}"            \
--k               "${K}"            \
--qdelta_imp      "${QDELTA_IMP}"   \
--quad_type       "${QUAD_TYPE}"    \
--final_update    "${FINAL_UPDATE}" \
2>&1 | tee "${OUTLOG}"

# -----------------------------------------
# Extract timing result and append to CSV
# -----------------------------------------
if grep -q "^RESULT," "${OUTLOG}"; then
dt_csv=$(printf "%.6f" "${dt}")
grep -v "dt_s=${dt_csv}," "${RESULTS_CSV}" > "${RESULTS_CSV}.tmp" && mv "${RESULTS_CSV}.tmp" "${RESULTS_CSV}"
grep "^RESULT," "${OUTLOG}" | sed 's/^RESULT,//' >> "${RESULTS_CSV}"
else
echo "WARNING: no RESULT line found in ${OUTLOG}" >&2
fi

echo "=== [Run complete] ==="
date

