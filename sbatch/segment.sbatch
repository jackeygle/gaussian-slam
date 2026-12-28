#!/bin/bash
#SBATCH -p gpu-debug
#SBATCH --gres=gpu:v100:1
#SBATCH -c 6
#SBATCH --mem=32G
#SBATCH -t 00:25:00
#SBATCH -J gs-seg
#SBATCH -o logs/%x-%j.out
source ./env.sh
cd $GS_ROOT; pids=()
for s in "$@"; do python -u scripts/segment_people.py data/tum/$s & pids+=($!); done
for p in "${pids[@]}"; do wait $p || exit 1; done
