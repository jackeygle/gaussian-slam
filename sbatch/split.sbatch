#!/bin/bash
#SBATCH -p gpu-v100-16g,gpu-v100-32g
#SBATCH --gres=gpu:v100:1
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH -t 00:25:00
#SBATCH -J gs-split
#SBATCH --array=0-20
#SBATCH -o logs/%x-%A_%a.out
# Array index = 7 * configuration + sequence.
source ./env.sh; cd $GS_ROOT
S=(fr1_desk fr1_desk2 fr1_room fr3_walking_xyz fr3_walking_static fr3_walking_halfsphere fr3_walking_rpy)
C=("--tag t20" "--tag t50 --track-iters 50" "--tag t20_oldmask --mask-delay 5")
python -u scripts/try_split.py data/tum/${S[$((SLURM_ARRAY_TASK_ID % 7))]} ${C[$((SLURM_ARRAY_TASK_ID / 7))]}
