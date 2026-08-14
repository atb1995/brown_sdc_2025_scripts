#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --time=04:00:00
#SBATCH --mem=220G
#SBATCH --distribution=block:block
#SBATCH --exclusive
set -euo pipefail

for var in DT S IMP; do
	if [ -z "${!var:-}" ]; then
		echo "ERROR: ${var} not set. Use submit_w1.sh to submit this script." >&2
		exit 1
	fi
done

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
OUTPUT_DIR="${DATA_ROOT}/w1"

mkdir -p "${OUTPUT_DIR}" "${OUTPUT_DIR}/logs"
cd "${OUTPUT_DIR}"

echo "Start w1 dt=${DT} s=${S} implicit=${IMP}: $(date)"
python "${TEST_CASES_DIR}/williamson1_convergence.py" "${DT}" "${S}" "${IMP}"
echo "Done: $(date)"