#!/bin/bash
#SBATCH --job-name=fwsw_fig1_w1conv
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --time=01:00:00
#SBATCH --output=logs/fig1_williamson1_convergence_%j.out
#SBATCH --error=logs/fig1_williamson1_convergence_%j.err
#SBATCH --mem=220G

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

echo "Starting fig1_williamson1_convergence at $(date)"
python williamson1_convergence.py
echo "Finished fig1_williamson1_convergence at $(date)"
