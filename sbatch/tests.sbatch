#!/bin/bash
#SBATCH -p gpu-debug,gpu-v100-16g,gpu-v100-32g
#SBATCH --gres=gpu:v100:1
#SBATCH -c 6
#SBATCH --mem=24G
#SBATCH -t 00:20:00
#SBATCH -J gs-tests
#SBATCH -o logs/%x-%j.out
source ./env.sh; cd $GS_ROOT; python -m pytest -q tests "$@"
