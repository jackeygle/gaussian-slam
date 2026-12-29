#!/bin/bash
# Run a command with ROS 2 Jazzy and this project's Python together: bash ros_env.sh <command ...>
# ROS comes from the container, Python 3.12 + PyTorch from the cluster module; both use the same Python version.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; source "$ROOT/env.sh" 2>/dev/null
export GS_PY_BIN="$(dirname "$(readlink -f "$(command -v python)")"):$ROOT/.pkgs/bin:$(dirname "$(command -v ninja)"):$(dirname "$(command -v nvcc)")" GS_PY_PATH="$PYTHONPATH" GS_CUDA="$CUDA_HOME"
NV=; [ -e /dev/nvidia0 ] && NV=--nv
exec apptainer exec $NV --bind /scratch,/appl,/l "$ROOT/containers/ros_jazzy_desktop.sif" bash -c '
source /opt/ros/jazzy/setup.bash; export PATH="$GS_PY_BIN:$PATH" PYTHONPATH="$GS_PY_PATH:$PYTHONPATH" CUDA_HOME="$GS_CUDA" ROS_LOG_DIR="$GS_ROOT/logs/ros" FASTRTPS_DEFAULT_PROFILES_FILE="$GS_ROOT/ros2_ws/config/fastdds.xml" OMP_NUM_THREADS=2
exec "$@"' _ "$@"
