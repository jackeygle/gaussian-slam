#!/bin/bash
#SBATCH -p gpu-v100-16g,gpu-v100-32g
#SBATCH --gres=gpu:v100:1
#SBATCH -c 6
#SBATCH --mem=24G
#SBATCH -t 00:20:00
#SBATCH -J gs-places
#SBATCH --array=0-3
#SBATCH -o logs/%x-%A_%a.out
source ./env.sh; cd $GS_ROOT; S=(fr1_room fr3_walking_xyz fr3_walking_rpy fr3_walking_halfsphere)
python -u scripts/check_places.py data/tum/${S[$SLURM_ARRAY_TASK_ID]}
