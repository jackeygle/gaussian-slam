#!/bin/bash
#SBATCH -p batch-csl,batch-skl,batch-milan
#SBATCH -c 16
#SBATCH --mem=32G
#SBATCH -t 00:30:00
#SBATCH -J gs-loop
#SBATCH --array=0-6
#SBATCH -o logs/%x-%A_%a.out
source ./env.sh; cd $GS_ROOT; export OMP_NUM_THREADS=1
ALL=(fr1_desk fr1_desk2 fr1_room fr3_walking_xyz fr3_walking_static fr3_walking_halfsphere fr3_walking_rpy)
python -u scripts/try_posegraph.py ${ALL[$SLURM_ARRAY_TASK_ID]}
