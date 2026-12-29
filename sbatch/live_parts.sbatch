#!/bin/bash
#SBATCH -p gpu-debug
#SBATCH --gres=gpu:v100:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 00:15:00
#SBATCH -J gs-parts
#SBATCH -o logs/%x-%j.out
source ./env.sh; cd $GS_ROOT; lscpu | grep "Model name"
for w in "" map people both; do echo "background off: ${w:-none}"; python -u scripts/live_tum.py data/tum/fr3_walking_rpy --frames 110 --tag parts_${w:-all} --alone "$w"; done
