#!/bin/bash
#SBATCH -p gpu-debug
#SBATCH --gres=gpu:v100:1
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH -t 00:25:00
#SBATCH -J gs-prep
#SBATCH -o logs/%x-%j.out
source ./env.sh
cd $GS_ROOT
python -u scripts/show_3d.py results/fr1_desk_base; s=$?
set -e
python -u scripts/segment_people.py data/tum/fr3_walking_xyz
python -u scripts/run_slam.py data/tum/fr3_walking_xyz --out results/dev/walk30_masked --frames 30 --remove-people
exit $s
