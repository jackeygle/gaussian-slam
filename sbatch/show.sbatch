#!/bin/bash
#SBATCH -p gpu-debug
#SBATCH --gres=gpu:v100:1
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH -t 00:10:00
#SBATCH -J gs-show
#SBATCH -o logs/%x-%j.out
source ./env.sh
cd $GS_ROOT && python -u scripts/show_3d.py $1
