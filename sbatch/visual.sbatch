#!/bin/bash
#SBATCH -p gpu-debug
#SBATCH --gres=gpu:v100:1
#SBATCH -c 6
#SBATCH --mem=32G
#SBATCH -t 00:20:00
#SBATCH -J gs-visual
#SBATCH -o logs/%x-%j.out
source ./env.sh
cd $GS_ROOT
python -u scripts/compare_video.py data/tum/fr3_walking_xyz results/walking_xyz_people_v2 results/walking_xyz_nopeople_v3 results/walking_xyz_compare.mp4 &
python -u scripts/show_3d.py results/walking_xyz_nopeople_v3 &
python -u scripts/show_3d.py results/walking_halfsphere_nopeople_v3 & 
python -u scripts/show_3d.py results/fr1_desk_v2 & wait
