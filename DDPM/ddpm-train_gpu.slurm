#!/bin/bash
#SBATCH -J ddpm
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -p shared
#SBATCH --ntasks-per-node=1
#SBATCH --ntasks-per-core=1
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00

ENV_PATH=/tmpdir/m25040mmpf/.conda/envs/ddpm

apptainer exec \
  --nv \
  --bind /tmpdir,/work \
  --env PYTHONUSERBASE=$ENV_PATH \
  --env LD_LIBRARY_PATH=$ENV_PATH/lib:$LD_LIBRARY_PATH \
  /work/conteneurs/sessions-interactives/pytorch-24.02-py3-calmip-si.sif \
  python ddpm-train_gpu.py > results_ddpm.out
