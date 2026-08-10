#!/bin/bash
#SBATCH --job-name=fwsw_fig4_baro
#SBATCH --nodes=6
#SBATCH --ntasks-per-node=40
#SBATCH --time=03:00:00
#SBATCH --output=logs/fig4_dry_baroclinic_%j.log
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
DIRNAME="dry_baro_channel_test"
M=3
K=3
QDELTA_IMP=LU

cd /projects/u35z/brown_sdc_2025_scripts/test_cases

RESULTS_CSV="results_dry_baroclinic.csv"
if [ ! -f "${RESULTS_CSV}" ]; then
  echo "scheme,dt_s,tmax_s,nx,ny,nlayers,elapsed_s,ncores_total,M,k,qdelta_imp,ksp_its" > "${RESULTS_CSV}"
fi

OUTLOG="logs/dry_baroclinic_${SCHEME}_${SLURM_JOB_ID}.log"
mkdir -p "$(dirname "${OUTLOG}")"

SCHEME_ARGS=()
if [ "${SCHEME}" = "sdc" ]; then
  SCHEME_ARGS=(--M "${M}" --k "${K}" --qdelta_imp "${QDELTA_IMP}")
fi

#srun -n 1 python dry_baroclinic_channel.py --scheme "${SCHEME}" --nx 4 --ny 4 --nlayers 8 --dt "${DT}" --tmax 1800 --dumpfreq "${DUMPFREQ}" --dirname dry_baro_channel_warmup "${SCHEME_ARGS[@]}"

echo "Starting dry_baroclinic_channel scheme=${SCHEME} at $(date)"
echo ">>> nx=${NX} ny=${NY} nlayers=${NLAYERS} dt=${DT} tmax=${TMAX} dumpfreq=${DUMPFREQ}"

srun python dry_baroclinic_channel.py \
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
