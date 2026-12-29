#!/bin/bash
#SBATCH -p batch-skl,batch-csl,batch-milan
#SBATCH -c 32
#SBATCH --mem=40G
#SBATCH -t 00:40:00
#SBATCH -J gs-loop
#SBATCH -o logs/%x-%j.out
source ./env.sh; cd $GS_ROOT; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -u scripts/loop_offline.py "$@"
