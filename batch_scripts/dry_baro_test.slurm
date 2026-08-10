#!/bin/bash
#SBATCH --job-name=fwsw_baro_test
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=60
#SBATCH --time=00:30:00
#SBATCH --output=logs/dry_baro_test_%j.log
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
export XDG_CACHE_HOME=/projects/u35z/cache/${SLURM_JOB_ID}
mkdir -p "$XDG_CACHE_HOME"
export LD_LIBRARY_PATH=$PETSC_DIR/$PETSC_ARCH/lib:$LIBSUPERMESH_DIR/lib:$LD_LIBRARY_PATH
export OMP_NUM_THREADS=1
source $GUSTO_ENV/bin/activate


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
TMAX=1800
DUMPFREQ=48
DIRNAME="dry_baro_channel_test"
M=3
K=3
QDELTA_IMP=LU
SCHEME="sdc"

cd /projects/u35z/brown_sdc_2025_scripts/test_cases

RESULTS_CSV="results_dry_baroclinic.csv"
if [ ! -f "${RESULTS_CSV}" ]; then
  echo "scheme,dt_s,tmax_s,nx,ny,nlayers,elapsed_s,ncores_total,M,k,qdelta_imp,ksp_its" > "${RESULTS_CSV}"
fi

OUTLOG="logs/dry_baroclinic_${SCHEME}_${SLURM_JOB_ID}.log"

SCHEME_ARGS=()
if [ "${SCHEME}" = "sdc" ]; then
  SCHEME_ARGS=(--M "${M}" --k "${K}" --qdelta_imp "${QDELTA_IMP}")
fi

srun -n 1 python dry_baroclinic_channel.py --scheme sdc --nx 8 --ny 4 --nlayers 4 --dt 1800 --tmax 1800 --dumpfreq 1 --dirname dry_baro_channel_test_warmup --M 3 --k 3 --qdelta_imp LU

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
  2>&1 | tee "${OUTLOG}"

echo "Finished dry_baroclinic_channel scheme=${SCHEME} at $(date)"

if grep -q "^RESULT," "${OUTLOG}"; then
  grep "^RESULT," "${OUTLOG}" | sed 's/^RESULT,//' >> "${RESULTS_CSV}"
else
  echo "WARNING: no RESULT line found in ${OUTLOG}" >&2
fi
