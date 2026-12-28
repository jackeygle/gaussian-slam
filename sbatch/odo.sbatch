#!/bin/bash
#SBATCH -c 4
#SBATCH --mem=6G
#SBATCH -t 00:15:00
#SBATCH -J gs-odo
#SBATCH --array=0-2
#SBATCH -o logs/%x-%A_%a.out
source ./env.sh
cd $GS_ROOT
A=("data/tum/fr1_desk" "data/tum/fr3_walking_xyz mask" "data/tum/fr3_walking_xyz")
python scripts/check_odometry.py ${A[$SLURM_ARRAY_TASK_ID]}
