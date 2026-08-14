#!/bin/bash
#SBATCH --job-name=run_dry_baroclinic
#SBATCH --nodes=6
#SBATCH --ntasks-per-node=40
#SBATCH --time=03:00:00
#SBATCH --output=logs/run_dry_baroclinic_%j.log
#SBATCH --mem=220G
#SBATCH --distribution=block:block
#SBATCH --exclusive
set -euo pipefail

# -----------------------------------------
# Modules & environment
# -----------------------------------------
module purge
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
export XDG_CACHE_HOME=/tmp/cache-${SLURM_JOB_ID}
export PYOP2_CACHE_DIR="/tmp/pyop2-cache-${SLURM_JOB_ID}"
export FIREDRAKE_TSFC_KERNEL_CACHE_DIR="/tmp/tsfc-cache-${SLURM_JOB_ID}"
mkdir -p "$XDG_CACHE_HOME" "$PYOP2_CACHE_DIR" "$FIREDRAKE_TSFC_KERNEL_CACHE_DIR"
export LD_LIBRARY_PATH=$PETSC_DIR/$PETSC_ARCH/lib:$LIBSUPERMESH_DIR/lib:$LD_LIBRARY_PATH
export OMP_NUM_THREADS=1
source $GUSTO_ENV/bin/activate

# -----------------------------------------
# Validate injected variables
# -----------------------------------------
if [ -z "${SCHEME:-}" ]; then
  echo "ERROR: SCHEME not set. Use submit_baro.sh to submit this script." >&2
  exit 1
fi

case "${SCHEME}" in
  sdc|sdc33_gauss|sdc22_gauss|sdc22_radau|ark3|ark4|ssp3) ;;
  *)
    echo "ERROR: Unsupported SCHEME='${SCHEME}'." >&2
    echo "Valid values: sdc, sdc33_gauss, sdc22_gauss, sdc22_radau, ark3, ark4, ssp3" >&2
    exit 1
    ;;
esac

# -----------------------------------------
# User configuration
# -----------------------------------------
NX=200
NY=30
NLAYERS=30
DT=1800

NX=200
NY=30
NLAYERS=30
DT=1800
TMAX=1036800
DUMPFREQ=48
DIRNAME="dry_baro_channel_paper"
M=3
K=3
QDELTA_IMP=LU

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

if [[ "${SCHEME}" == sdc* ]]; then
  FAMILY="sdc"
else
  FAMILY="imex"
fi

OUTPUT_DIR="${DATA_ROOT}/baroclinic_wave/${FAMILY}"
mkdir -p "${OUTPUT_DIR}/logs"
cd "${OUTPUT_DIR}"

dt_tag="$(echo "${DT}" | sed 's/\./p/g')"
DIRNAME="dry_baro_channel_paper_nx${NX}_ny${NY}_nl${NLAYERS}_dt${dt_tag}"

RESULTS_CSV="baroclinic_wave_${FAMILY}_timing.csv"
if [ ! -f "${RESULTS_CSV}" ]; then
  echo "scheme,dt_s,tmax_s,nx,ny,nlayers,elapsed_s,ncores_total,M,k,qdelta_imp,quad_type,rtol,ksp_its,snes_its" > "${RESULTS_CSV}"
fi

OUTLOG="logs/dry_baroclinic_${SCHEME}_${SLURM_JOB_ID}.log"
mkdir -p "$(dirname "${OUTLOG}")"

SCHEME_ARGS=()
if [[ "${SCHEME}" == sdc* ]]; then
  SCHEME_ARGS=(--qdelta_imp "${QDELTA_IMP}")
  if [ "${SCHEME}" = "sdc" ]; then
    SCHEME_ARGS+=(--M "${M}" --k "${K}")
  fi
fi

#srun -n 1 python dry_baroclinic_channel.py --scheme "${SCHEME}" --nx 4 --ny 4 --nlayers 8 --dt "${DT}" --tmax 1800 --dumpfreq "${DUMPFREQ}" --dirname dry_baro_channel_warmup "${SCHEME_ARGS[@]}"
# echo "Warming up JIT cache on all allocated nodes..."
# srun -N "${SLURM_NNODES}" --ntasks-per-node=1 python dry_baroclinic_channel.py \
#   --scheme "${SCHEME}" --nx 20 --ny 20 --nlayers 8 --dt "${DT}" \
#   --tmax 1800 --dumpfreq "${DUMPFREQ}" --dirname dry_baro_channel_warmup \
#   "${SCHEME_ARGS[@]}"
# echo "Warmup complete at $(date)"
# echo "Starting dry_baroclinic_channel scheme=${SCHEME} at $(date)"
# echo ">>> nx=${NX} ny=${NY} nlayers=${NLAYERS} dt=${DT} tmax=${TMAX} dumpfreq=${DUMPFREQ}"

srun python "${TEST_CASES_DIR}/dry_baroclinic_channel.py" \
  --scheme   "${SCHEME}"   \
  --nx       "${NX}"       \
  --ny       "${NY}"       \
  --nlayers  "${NLAYERS}"  \
  --dt       "${DT}"       \
  --tmax     "${TMAX}"     \
  --dumpfreq "${DUMPFREQ}" \
  --dirname  "${DIRNAME}"  \
  "${SCHEME_ARGS[@]}"      \
  -log_view \
  2>&1 | tee "${OUTLOG}"

echo "Finished dry_baroclinic_channel scheme=${SCHEME} at $(date)"

if grep -q "^RESULT," "${OUTLOG}"; then
  grep "^RESULT," "${OUTLOG}" | sed 's/^RESULT,//' >> "${RESULTS_CSV}"
else
  echo "WARNING: no RESULT line found in ${OUTLOG}" >&2
fi
