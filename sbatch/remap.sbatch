#!/bin/bash
#SBATCH -p gpu-v100-16g,gpu-v100-32g
#SBATCH --gres=gpu:v100:1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 01:00:00
#SBATCH -J gs-remap
#SBATCH --array=0-41
#SBATCH -o logs/%x-%A_%a.out
# Rebuild the map on the tracked (even index) and loop-closed (odd index) poses of every final run.
source ./env.sh; cd $GS_ROOT
SEQ=(fr1_desk fr1_desk2 fr1_room fr3_walking_xyz fr3_walking_static fr3_walking_halfsphere fr3_walking_rpy)
KIND=(trajectory loop); k=${KIND[$((SLURM_ARRAY_TASK_ID % 2))]}; r=$((SLURM_ARRAY_TASK_ID / 2))
s=${SEQ[$((r / 3))]}; seed=$((r % 3)); people=; [[ $s == *walking* ]] && people=--remove-people
python -u scripts/run_slam.py data/tum/$s --out results/remap/${s}_s${seed}_$k --poses results/final/${s}_s$seed/$k.npz --seed $seed --exposure $people $EXTRA
