#!/bin/bash
#SBATCH --job-name=run_moist_bf
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=10
#SBATCH --time=08:00:00
#SBATCH --output=logs/run_moist_bf_%j.out
#SBATCH --error=logs/run_moist_bf_%j.err
#SBATCH --mem=220G
#SBATCH --distribution=block:block
#SBATCH --exclusive

set -euo pipefail

# ── Environment ──────────────────────────────────────────────────────────────
module load PrgEnv-gnu
module load cray-python
module swap cray-mpich/9.1.0 cray-mpich/8.1.30
export GUSTO_ENV=~/gusto_apr26/venv-gusto
export GUSTO_DIR=~/gusto_apr26/gusto
export PETSC_DIR=~/gusto_apr26/petsc
export PETSC_ARCH=arch-firedrake-default
export LIBSUPERMESH_DIR=$GUSTO_ENV/lib/python3.11/site-packages/libsupermesh
export HDF5_MPI=ON
export HDF5_DIR=~/gusto_apr26/petsc/arch-firedrake-default
export NETCDF4_DIR=~/gusto_apr26/petsc/arch-firedrake-default
export XDG_CACHE_HOME=/projects/u35z/cache
export LD_LIBRARY_PATH=$PETSC_DIR/$PETSC_ARCH/lib:$LIBSUPERMESH_DIR/lib:$LD_LIBRARY_PATH
export OMP_NUM_THREADS=1

source $GUSTO_ENV/bin/activate
# -----------------------------------------
# Paths and run mode
# -----------------------------------------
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
OUTPUT_DIR="${DATA_ROOT}/moist_bubble"
RUN_MODE="${RUN_MODE:-all}"

mkdir -p "${OUTPUT_DIR}" "${OUTPUT_DIR}/logs"
cd "${OUTPUT_DIR}"

case "${RUN_MODE}" in
	all)
		echo "Starting moist_bf (SUPG on) at $(date)"
		srun --ntasks=10 python "${TEST_CASES_DIR}/moist_bf.py" --supg
		echo "Finished moist_bf (SUPG on) at $(date)"

		echo "Starting moist_bf (SUPG off) at $(date)"
		srun --ntasks=10 python "${TEST_CASES_DIR}/moist_bf.py" --no-supg
		echo "Finished moist_bf (SUPG off) at $(date)"

		echo "Starting moist_bf_parallel (MIN-SR variants) at $(date)"
		srun --ntasks=10 python "${TEST_CASES_DIR}/moist_bf_parallel.py"
		echo "Finished moist_bf_parallel at $(date)"
		;;
	supg_on)
		echo "Starting moist_bf (SUPG on) at $(date)"
		srun --ntasks=10 python "${TEST_CASES_DIR}/moist_bf.py" --supg
		;;
	supg_off)
		echo "Starting moist_bf (SUPG off) at $(date)"
		srun --ntasks=10 python "${TEST_CASES_DIR}/moist_bf.py" --no-supg
		;;
	minsr)
		echo "Starting moist_bf_parallel (MIN-SR variants) at $(date)"
		srun --ntasks=10 python "${TEST_CASES_DIR}/moist_bf_parallel.py"
		;;
	*)
		echo "ERROR: RUN_MODE must be one of all|supg_on|supg_off|minsr (got '${RUN_MODE}')." >&2
		exit 1
		;;
esac

echo "fig3 moist run mode '${RUN_MODE}' complete at $(date)"
