#!/bin/bash
#SBATCH -p gpu-debug
#SBATCH --gres=gpu:v100:1
#SBATCH -c 6
#SBATCH --mem=24G
#SBATCH -t 00:25:00
#SBATCH -J gs-smoke
#SBATCH -o logs/%x-%j.out
source ./env.sh
export MAX_JOBS=6
cd $GS_ROOT && time python -u scripts/smoke_gsplat.py && python -u scripts/run_slam.py data/tum/fr1_desk --out results/dev/desk60 --frames 60
