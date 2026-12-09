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
# SLURM executes a spool copy, so retain the original script directory.
SCRIPT_DIR="${BARO_SCRIPT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
TEST_CASE_DIR="$(cd "$SCRIPT_DIR/../test_cases" && pwd)"

# -----------------------------------------
# Modules & environment
# -----------------------------------------
module purge
module load PrgEnv-gnu
module load cray-python
module swap cray-mpich/9.1.0 cray-mpich/8.1.30
export GUSTO_ENV=~/gusto_apr26/venv-gusto
export GUSTO_DIR=~/gusto_apr26/gusto
export PETSC_DIR=/lfs1i3/home/u35z/alexbrown.u35z/gusto_apr26/petsc
export PETSC_ARCH=arch-firedrake-default
export LIBSUPERMESH_DIR=$GUSTO_ENV/lib/python3.11/site-packages/libsupermesh
export HDF5_MPI=ON
export HDF5_DIR="$PETSC_DIR/$PETSC_ARCH"
export NETCDF4_DIR="$PETSC_DIR/$PETSC_ARCH"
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
case "${DT:-}" in
  1800|900|450) ;;
  *)
    echo "ERROR: DT must be 1800, 900, or 450. Use submit_baro.sh." >&2
    exit 1
    ;;
esac
WALLCLOCK_LIMIT="${WALLCLOCK_LIMIT:-03:00:00}"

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
TMAX=1036800
DUMPFREQ=$((TMAX / DT))  # Field dumps at the end only (plus the initial state).
DIRNAME="dry_baro_channel_paper_dt${DT}_${SLURM_JOB_ID}"
M=3
K=3
QDELTA_IMP=LU

cd "$TEST_CASE_DIR"

RESULTS_CSV="results_dry_baroclinic_timesteps_all_update.csv"

OUTLOG="logs/dry_baroclinic_${SCHEME}_dt${DT}_${SLURM_JOB_ID}.log"
mkdir -p "$(dirname "${OUTLOG}")"

SCHEME_ARGS=()
if [[ "${SCHEME}" == sdc* ]]; then
  SCHEME_ARGS=(--qdelta_imp "${QDELTA_IMP}")
  if [ "${SCHEME}" = "sdc" ]; then
    SCHEME_ARGS+=(--M "${M}" --k "${K}")
  fi
fi

# Warm-up: a few steps in the same allocation to populate node-local JIT caches (untimed, not recorded)
# WARM_STEPS=3
# srun python -u dry_baroclinic_channel.py \
# --scheme   "${SCHEME}"                 \
# --nx       "${NX}"                     \
# --ny       "${NY}"                     \
# --nlayers  "${NLAYERS}"                \
# --dt       "${DT}"                     \
# --tmax     $((WARM_STEPS * DT))        \
# --dumpfreq "${WARM_STEPS}"             \
# --dirname  "${DIRNAME}_warmup"         \
# "${SCHEME_ARGS[@]}"                    \
# > "logs/warmup_${SCHEME}_dt${DT}_${SLURM_JOB_ID}.log" 2>&1

python "$SCRIPT_DIR/capture_baro_csv.py" \
  --log "${OUTLOG}" \
  --output-csv "${OUTLOG%.log}.csv" \
  --results-csv "${RESULTS_CSV}" \
  --job-id "${SLURM_JOB_ID}" \
  --scheme-preset "${SCHEME}" \
  --dumpfreq "${DUMPFREQ}" \
  --wallclock-limit "${WALLCLOCK_LIMIT}" \
  --dirname "${DIRNAME}_${SCHEME}" \
  -- srun python -u dry_baroclinic_channel.py \
  --scheme   "${SCHEME}"   \
  --nx       "${NX}"       \
  --ny       "${NY}"       \
  --nlayers  "${NLAYERS}"  \
  --dt       "${DT}"       \
  --tmax     "${TMAX}"     \
  --dumpfreq "${DUMPFREQ}" \
  --dirname  "${DIRNAME}"  \
  "${SCHEME_ARGS[@]}" \
  -log_view

echo "Finished dry_baroclinic_channel scheme=${SCHEME} at $(date)"
