#!/bin/bash
#SBATCH -p gpu-debug,gpu-v100-16g,gpu-v100-32g
#SBATCH --gres=gpu:v100:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 00:25:00
#SBATCH -J gs-loss
#SBATCH --array=0-6
#SBATCH -o logs/%x-%A_%a.out
# What happens when things go wrong: normal, camera covered three times (0.5, 1 and 2 s) with and without relocalisation, 30% of images lost.
source ./env.sh; cd $GS_ROOT
S=(fr3_walking_rpy fr1_desk fr3_walking_xyz fr3_walking_static fr3_walking_halfsphere fr1_desk2 fr1_room)
q=data/tum/${S[$SLURM_ARRAY_TASK_ID]}; B=${BLACK:-150:15,280:30,400:60}
WHAT=${WHAT:-normal dark drop}
for s in ${SEEDS:-0 1 2}; do
  [[ $WHAT == *normal* ]] && python -u scripts/live_tum.py $q --seed $s --tag ${TAG:-n11} $ARGS $([ $s = 0 ] && echo --save)
  [[ $WHAT == *dark* ]] && python -u scripts/live_tum.py $q --seed $s --tag dark${TAG:-n11} $ARGS --blackout $B
  [[ $WHAT == *drop* ]] && python -u scripts/live_tum.py $q --seed $s --tag drop${TAG:-n11} $ARGS --drop .3
done; true
