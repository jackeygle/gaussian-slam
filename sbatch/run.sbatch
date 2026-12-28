#!/bin/bash
#SBATCH -p gpu-v100-32g
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH -t 03:00:00
#SBATCH -J gs-slam
#SBATCH -o logs/%x-%j.out
# usage: sbatch sbatch/run.sbatch <sequence> <output name> [run_slam.py options]
source ./env.sh
cd $GS_ROOT && python -u scripts/run_slam.py data/tum/$1 --out results/$2 "${@:3}"
