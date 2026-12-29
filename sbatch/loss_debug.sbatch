#!/bin/bash
#SBATCH -p gpu-debug
#SBATCH --nodes=1
#SBATCH --ntasks=3
#SBATCH --gpus-per-task=v100:1
#SBATCH -c 8
#SBATCH --mem=90G
#SBATCH -t 00:15:00
#SBATCH -J gs-loss
#SBATCH -o logs/%x-%j.out
# loss.sbatch for three sequences side by side (SEQS: their numbers there), one GPU and 8 cores each.
for k in ${SEQS:-4 5 6}; do
  SLURM_ARRAY_TASK_ID=$k srun --exact -n1 --gpus-per-task=1 --mem=30G -o logs/%x-%j_$k.out bash sbatch/loss.sbatch &
done; wait
[ -n "$TESTS" ] && bash sbatch/tests.sbatch; true
