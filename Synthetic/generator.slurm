#!/bin/bash
#SBATCH -J numodis
#SBATCH -N 1
#SBATCH -n 80
#SBATCH --time=4:00:00
#SBATCH -p small

module purge 
module load arm
module load acfl/22.1 
module load armpl/22.1.0
module load cmake 
module load hdf5/arm/1.12.2-parallel
module load arm-forge/22.1.4
module load maqao/2.19.0
module li
module load conda
conda activate vtk_9.4

export BINARY=test_LU_f
export SOURCE=test_LU_64

export LAPACK_ROOT=$ARMPL_DIR
export LAPACKE_LIBRARIES="$LAPACK_ROOT/lib/libarmpl_lp64.so"
export LAPACK_LIBRARIES="$LAPACK_ROOT/lib/libarmpl_lp64.so"
export BLAS_LIBRARIES="$LAPACK_ROOT/lib/libarmpl_lp64.so"


export OMP_NUM_THREADS=80

python xml_generator_calmip.py >results.out

  
