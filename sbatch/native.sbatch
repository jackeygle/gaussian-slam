#!/bin/bash
#SBATCH -p gpu-debug
#SBATCH --gres=gpu:v100:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 00:20:00
#SBATCH -J gs-native
#SBATCH -o logs/%x-%j.out
source ./env.sh; cd $GS_ROOT
python -u scripts/check_native.py fr1_desk; python -u scripts/check_native.py fr3_walking_xyz
for s in fr3_walking_rpy fr3_walking_halfsphere; do python -u scripts/check_people.py data/tum/$s; done
for w in "" both; do python -u scripts/live_tum.py data/tum/fr3_walking_rpy --frames 110 --tag parts2_${w:-all} --alone "$w"; done
