#!/bin/bash
#SBATCH -p gpu-v100-16g,gpu-v100-32g
#SBATCH --gres=gpu:v100:1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 02:00:00
#SBATCH -J gs-final
#SBATCH --array=0-20
#SBATCH -o logs/%x-%A_%a.out
# Final configuration, 7 sequences x 3 seeds. Array index = 3 * sequence + seed.
source ./env.sh; cd $GS_ROOT
SEQ=(fr1_desk fr1_desk2 fr1_room fr3_walking_xyz fr3_walking_static fr3_walking_halfsphere fr3_walking_rpy)
s=${SEQ[$((SLURM_ARRAY_TASK_ID / 3))]}; seed=$((SLURM_ARRAY_TASK_ID % 3)); people=
[[ $s == *walking* ]] && people=--remove-people
python -u scripts/run_slam.py data/tum/$s --out results/final/${s}_s$seed --seed $seed --feature-init --weight-depth track --exposure --reject-outliers --recover $people
