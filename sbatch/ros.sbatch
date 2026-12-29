#!/bin/bash
#SBATCH -p gpu-v100-16g,gpu-v100-32g
#SBATCH --gres=gpu:v100:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 00:20:00
#SBATCH -J gs-ros
#SBATCH -o logs/%x-%j.out
# The whole ROS 2 system at true speed. Arguments: sequences (default fr3_walking_rpy). FRAMES=0 plays all images.
source ./env.sh; cd $GS_ROOT; export ROS_DOMAIN_ID=$((SLURM_JOB_ID % 100)) ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
for s in ${@:-fr3_walking_rpy}; do
  p=false; [[ $s == *walking* ]] && p=true
  timeout 400 bash ros_env.sh bash -c "source ros2_ws/install/setup.bash; ros2 launch gaussian_slam_ros tum.launch.py recording:=$GS_ROOT/data/tum/$s remove_people:=$p frames:=${FRAMES:-0} out:=results/ros/$s"
done
