#!/bin/bash
#SBATCH --job-name=fwsw_fig2_gw_ref
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=20
#SBATCH --time=12:00:00
#SBATCH --output=logs/fig2_gw_ref_%j.out
#SBATCH --error=logs/fig2_gw_ref_%j.err
#SBATCH --mem=220G
#SBATCH --distribution=block:block
#SBATCH --exclusive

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
# Reference solutions must be generated sequentially (each is expensive;
# running them in parallel within one job avoids queueing overhead).
cd /projects/u35z/brown_sdc_2025_scripts/test_cases

echo "Starting gw_convergence_true order 1 at $(date)"
srun --ntasks=20 python gw_convergence_true.py 1
echo "Finished gw_convergence_true order 1 at $(date)"

echo "Starting gw_convergence_true order 3 at $(date)"
srun --ntasks=20 python gw_convergence_true.py 3
echo "Finished gw_convergence_true order 3 at $(date)"

echo "Starting gw_convergence_true order 5 at $(date)"
srun --ntasks=20 python gw_convergence_true.py 5
echo "Finished gw_convergence_true order 5 at $(date)"

echo "All reference solutions complete at $(date)"
