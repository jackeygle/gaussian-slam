#!/bin/bash
#SBATCH -p gpu-debug
#SBATCH --gres=gpu:v100:1
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH -t 00:15:00
#SBATCH -J gs-debug
#SBATCH -o logs/%x-%j.out
source ./env.sh
cd $GS_ROOT && python -u "$@"
