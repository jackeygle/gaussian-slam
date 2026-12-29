#!/bin/bash
#SBATCH -p gpu-debug,gpu-v100-16g,gpu-v100-32g
#SBATCH --gres=gpu:v100:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 00:30:00
#SBATCH -J gs-resume
#SBATCH -o logs/%x-%j.out
# Continue in a map saved by another recording of the same room (needs the maps of loss.sbatch).
source ./env.sh; cd $GS_ROOT
for s in 0 1 2; do
  python -u scripts/live_tum.py data/tum/fr1_desk2 --seed $s --tag on8_desk --load results/live/n8_fr1_desk_s0
  for q in walking_static walking_halfsphere walking_rpy; do python -u scripts/live_tum.py data/tum/fr3_$q --seed $s --tag on8_xyz --load results/live/n8_fr3_walking_xyz_s0; done
done
