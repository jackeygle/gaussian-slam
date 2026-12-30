#!/bin/bash
#SBATCH -p gpu-debug
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --gpus-per-task=v100:1
#SBATCH -c 8
#SBATCH --mem=100G
#SBATCH -t 00:20:00
#SBATCH -J gs-far
#SBATCH -o logs/%x-%j.out
# scripts/far_loops.py on finished runs, one GPU each
source ./env.sh; cd $GS_ROOT
for r in "$@"; do srun --exact -n1 --gpus-per-task=1 --mem=24G python -u scripts/far_loops.py $r & done; wait
