#!/bin/bash
#SBATCH -p gpu-v100-32g,gpu-v100-16g
#SBATCH --gres=gpu:v100:1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 04:00:00
#SBATCH -J gs-splatam
#SBATCH -o logs/%x-%A_%a.out
# Official SplaTAM code and TUM settings. Array index = 3 * sequence + seed.
source ./env.sh; T=$GS_ROOT/third_party
export PYTHONPATH=$T/pkgs:$T/pkgs_rast:$PYTHONPATH WANDB_MODE=disabled TORCH_HOME=$GS_ROOT/.cache/torch
ALL=(fr1_desk fr1_desk2 fr1_room fr3_walking_xyz fr3_walking_static fr3_walking_halfsphere fr3_walking_rpy)
export SEQ=${ALL[$((SLURM_ARRAY_TASK_ID / 3))]} SEED=$((SLURM_ARRAY_TASK_ID % 3)) OUT=${OUT:-$GS_ROOT/results/splatam}
cd $T/SplaTAM && time python -u scripts/splatam.py configs/tum/ours.py
