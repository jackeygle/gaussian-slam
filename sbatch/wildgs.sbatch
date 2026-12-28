#!/bin/bash
#SBATCH -p gpu-v100-32g
#SBATCH --gres=gpu:v100:1
#SBATCH -c 6
#SBATCH --mem=60G
#SBATCH -t 05:00:00
#SBATCH -J gs-wildgs
#SBATCH -o logs/%x-%A_%a.out
# Official WildGS-SLAM code and TUM settings (monocular). Array index = sequence. SEED, TAG, OUT and NFRAMES can be set.
G=$PWD; E=$G/third_party/env_wildgs
export HOME=$G/.cache/home; mkdir -p $HOME
export PATH=$E/bin:$PATH CUDA_HOME=$E LD_LIBRARY_PATH=$E/lib PYTHONNOUSERSITE=1 XDG_CACHE_HOME=$G/.cache TORCH_HOME=$G/.cache/torch HF_HOME=$G/.cache/huggingface WANDB_MODE=disabled MPLCONFIGDIR=$G/.cache/mpl
ALL=(walking_xyz walking_static walking_halfsphere walking_rpy); s=${ALL[$SLURM_ARRAY_TASK_ID]}
cd $G/third_party/WildGS-SLAM; mkdir -p configs/ours; c=configs/ours/$s$TAG.yaml
cat > $c <<Y
inherit_from: ./configs/Dynamic/TUM_RGBD/tum_dynamic.yaml
scene: $s
setup_seed: ${SEED:-43}
max_frames: ${NFRAMES:--1}
data:
  input_folder: $G/third_party/tum_links/rgbd_dataset_freiburg3_$s
  output: ${OUT:-$G/results/wildgs}
Y
time python run.py $c
