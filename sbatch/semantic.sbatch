#!/bin/bash
#SBATCH -p gpu-debug
#SBATCH --gres=gpu:v100:1
#SBATCH -c 6
#SBATCH --mem=40G
#SBATCH -t 00:25:00
#SBATCH -J gs-sem
#SBATCH -o logs/%x-%j.out
# args: pairs of <sequence> <run name>; pairs run at the same time
source ./env.sh
cd $GS_ROOT; export HF_HUB_OFFLINE=1; pids=()
while [ $# -gt 1 ]; do
  ( python -u scripts/build_semantics.py data/tum/$1 results/$2 && python -u scripts/query_map.py data/tum/$1 results/$2 --eval ) 2>&1 | sed "s/^/[$1] /" & pids+=($!); shift 2
done
for p in "${pids[@]}"; do wait $p; done
