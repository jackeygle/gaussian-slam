#!/bin/bash
#SBATCH -p gpu-v100-16g,gpu-v100-32g
#SBATCH --gres=gpu:v100:1
#SBATCH -c 6
#SBATCH --mem=48G
#SBATCH -t 00:30:00
#SBATCH -J gs-model
#SBATCH --array=0-20
#SBATCH -o logs/%x-%A_%a.out
# Array index = 7 * configuration + sequence; six seeds, three at a time share the GPU, so times printed here are too long.
source ./env.sh; cd $GS_ROOT; export OMP_NUM_THREADS=2
S=(fr3_walking_xyz fr3_walking_static fr3_walking_halfsphere fr3_walking_rpy fr1_desk fr1_desk2 fr1_room)
O="--detector 4 --carry --geo-mask --native --n-eff 1000"
C=("--tag r0" "--tag rd --on-depth" "--tag rdf --on-depth --far")
for g in "0 1 2" "3 4 5"; do for s in $g; do python -u scripts/try_model.py data/tum/${S[$((SLURM_ARRAY_TASK_ID % 7))]} ${C[$((SLURM_ARRAY_TASK_ID / 7))]} $O --seed $s & done; wait; done
