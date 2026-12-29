#!/bin/bash
#SBATCH -p batch-csl,batch-skl
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH -t 00:30:00
#SBATCH -J gs-flow
#SBATCH --array=0-6
#SBATCH -o logs/%x-%A_%a.out
source ./env.sh; cd $GS_ROOT
S=(fr3_walking_rpy fr1_desk fr3_walking_xyz fr3_walking_static fr3_walking_halfsphere fr1_desk2 fr1_room)
python -u scripts/bench_flow.py data/tum/${S[$SLURM_ARRAY_TASK_ID]}
