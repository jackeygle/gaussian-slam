#!/bin/bash
#SBATCH -p gpu-debug
#SBATCH --gres=gpu:v100:1
#SBATCH -c 6
#SBATCH --mem=32G
#SBATCH -t 00:15:00
#SBATCH -J gs-dalign
#SBATCH -o logs/%x-%j.out
source ./env.sh; cd $GS_ROOT
for s in fr1_desk fr3_walking_xyz fr3_walking_rpy; do python -u scripts/diag_align.py $s & done; wait
