#!/bin/bash
#SBATCH --job-name=fwsw_gw_ref_o3
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=20
#SBATCH --time=24:00:00
#SBATCH --output=logs/fig2_gw_ref_o3_%j.out
#SBATCH --error=logs/fig2_gw_ref_o3_%j.err
#SBATCH --mem=220G
#SBATCH --distribution=block:block
#SBATCH --exclusive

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

cd /projects/u35z/brown_sdc_2025_scripts/test_cases
echo "Removing old results directory..."
rm -rf results/gravity_wave_imex_sdc_paper_o3_dx_200.0_dt_0.15
echo "Start gw_ref order 3: $(date)"
srun --ntasks=20 python gw_convergence_true.py 3
echo "Done: $(date)"
