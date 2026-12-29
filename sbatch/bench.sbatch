#!/bin/bash
#SBATCH -p batch-csl,batch-skl,batch-milan
#SBATCH -c 4
#SBATCH --mem=8G
#SBATCH -t 00:20:00
#SBATCH -J gs-bench
#SBATCH --array=0-6
#SBATCH -o logs/%x-%A_%a.out
source ./env.sh; cd $GS_ROOT; export OMP_NUM_THREADS=4
S=(fr1_desk fr1_desk2 fr1_room fr3_walking_xyz fr3_walking_static fr3_walking_halfsphere fr3_walking_rpy)
python -u scripts/bench_fast.py data/tum/${S[$SLURM_ARRAY_TASK_ID]}
