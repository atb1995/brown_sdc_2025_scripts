#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=10
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --mem=220G
#SBATCH --distribution=block:block
#SBATCH --exclusive
# ── Runs ONE fig3 moist_bf scheme. Job name, script, and CLI args are passed
#    in via `sbatch --job-name=... --export=ALL,SCRIPT=...,ARGS=...`
#    (see submit_fig3_moist_bf.sh). Not meant to be sbatch'd directly without
#    those overrides. ──────────────────────────────────────────────────────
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
# ── Run ───────────────────────────────────────────────────────────────────────
cd /projects/u35z/brown_sdc_2025_scripts/test_cases

if [ -z "$SCRIPT" ]; then
    echo "ERROR: SCRIPT env var not set. Submit via submit_fig3_moist_bf.sh, or:" >&2
    echo "  sbatch --job-name=my_job --export=ALL,SCRIPT=moist_bf.py,ARGS='--supg' run_moist_bf.sbatch" >&2
    exit 1
fi

echo "Starting $SCRIPT $ARGS at $(date)"
srun --ntasks=10 python "$SCRIPT" $ARGS
echo "Finished $SCRIPT $ARGS at $(date)"

