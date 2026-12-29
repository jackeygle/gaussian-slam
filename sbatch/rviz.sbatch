#!/bin/bash
#SBATCH -p gpu-debug,gpu-v100-16g,gpu-v100-32g
#SBATCH --gres=gpu:v100:1
#SBATCH -c 12
#SBATCH --mem=40G
#SBATCH -t 00:15:00
#SBATCH -J gs-rviz
#SBATCH -o logs/%x-%j.out
# RViz on a virtual display while the ROS 2 system runs. RATE < 1 because drawing in software costs CPU time.
source ./env.sh; cd $GS_ROOT; export ROS_DOMAIN_ID=$((SLURM_JOB_ID % 100)) ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
s=${1:-fr3_walking_xyz}; p=false; [[ $s == *walking* ]] && p=true
timeout 600 bash screen.sh results/rviz/$s bash -c "source ros2_ws/install/setup.bash; ros2 launch gaussian_slam_ros tum.launch.py recording:=$GS_ROOT/data/tum/$s remove_people:=$p rviz:=true rate:=${RATE:-0.5} out:=results/rviz/$s/score ${*:2}"
