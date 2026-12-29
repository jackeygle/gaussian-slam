#!/bin/bash
#SBATCH -p gpu-v100-16g,gpu-v100-32g
#SBATCH --gres=gpu:v100:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 00:30:00
#SBATCH -J gs-live
#SBATCH --array=0-6
#SBATCH -o logs/%x-%A_%a.out
# One sequence per GPU and nothing beside it, because time is what is measured. Arguments go to scripts/live_tum.py.
source ./env.sh; cd $GS_ROOT
S=(fr3_walking_rpy fr1_desk fr3_walking_xyz fr3_walking_static fr3_walking_halfsphere fr1_desk2 fr1_room)
for s in ${SEEDS:-0 1 2}; do python -u scripts/live_tum.py data/tum/${S[$SLURM_ARRAY_TASK_ID]} --seed $s "$@"; done
