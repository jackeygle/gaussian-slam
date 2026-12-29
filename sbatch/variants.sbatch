#!/bin/bash
#SBATCH -p gpu-debug
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --gpus-per-task=v100:1
#SBATCH -c 8
#SBATCH --mem=120G
#SBATCH -t 00:25:00
#SBATCH -J gs-var
#SBATCH -o logs/%x-%j.out
# Settings side by side on the four sequences with people (or SEQS), one GPU per sequence. Arguments: "tag|options" ...
source ./env.sh; cd $GS_ROOT
for q in ${SEQS:-fr3_walking_rpy fr3_walking_static fr3_walking_xyz fr3_walking_halfsphere}; do
  srun --exact -n1 --gpus-per-task=1 --mem=30G -o logs/%x-%j_$q.out bash -c 'q=$0; for s in '"${SEEDS:-0 1 2}"'; do for v in "$@"; do python -u scripts/live_tum.py data/tum/$q --seed $s --tag ${v%%|*} ${v#*|}; done; done' $q "$@" &
done; wait
[ -n "$TESTS" ] && bash sbatch/tests.sbatch; true
