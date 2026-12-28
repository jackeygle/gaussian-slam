#!/bin/bash
#SBATCH -p gpu-debug
#SBATCH --gres=gpu:v100:1
#SBATCH -c 6
#SBATCH --mem=48G
#SBATCH -t 00:29:00
#SBATCH -J gs-ablate
#SBATCH -o logs/%x-%j.out
source ./env.sh
cd $GS_ROOT
r() { n=$1; shift; python -u scripts/run_slam.py data/tum/fr3_walking_xyz --out results/dev/win_$n --start 100 --frames 130 --remove-people --feature-init --weight-depth track "$@" > logs/win_$n.log 2>&1; echo "$n exit $?"; }
# Three at a time share the GPU: each needs about 1 GB and one busy core.
r base & r expo --exposure & r reject --reject-outliers & wait
r grow --grow-mask 15 & r expo_reject --exposure --reject-outliers & wait
