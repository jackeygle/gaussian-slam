#!/bin/bash
#SBATCH -p gpu-debug
#SBATCH --gres=gpu:v100:1
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH -t 00:20:00
#SBATCH -J gs-prof
#SBATCH -o logs/%x-%j.out
source ./env.sh; cd $GS_ROOT
for s in fr1_desk fr3_walking_xyz; do python -u scripts/profile_slam.py data/tum/$s 150; done
