#!/bin/bash
#SBATCH -p gpu-debug
#SBATCH --gres=gpu:v100:1
#SBATCH -c 6
#SBATCH --mem=40G
#SBATCH -t 00:12:00
#SBATCH -J gs-find
#SBATCH -o logs/%x-%j.out
source ./env.sh
cd $GS_ROOT; export HF_HUB_OFFLINE=1; pids=()
python -u scripts/find_video.py data/tum/fr1_desk results/fr1_desk_v2 "game controller" "telephone" "christmas card with santa claus" "bag of cookies" "mug" "keyboard" & pids+=($!)
python -u scripts/find_video.py data/tum/fr3_walking_xyz results/walking_xyz_nopeople_v3 "rubber duck" "bottle" "cordless drill" "trash bin" "red tape measure" "keyboard" & pids+=($!)
for p in "${pids[@]}"; do wait $p; done
