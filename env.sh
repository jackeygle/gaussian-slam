# Source from bash on our Slurm cluster (adjust the module line elsewhere).
source /etc/profile
module load scicomp-pytorch-env/2026.1
export GS_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONNOUSERSITE=1
export PYTHONPATH="$GS_ROOT:$GS_ROOT/.pkgs"
export PATH="$GS_ROOT/.pkgs/bin:$PATH"
export PIP_CACHE_DIR="$GS_ROOT/.cache/pip" XDG_CACHE_HOME="$GS_ROOT/.cache" MPLCONFIGDIR="$GS_ROOT/.cache/mpl"
export TORCH_EXTENSIONS_DIR="$GS_ROOT/.cache/torch_ext"
export TORCH_CUDA_ARCH_LIST="7.0"
export CUDA_HOME="$(dirname "$(dirname "$(command -v nvcc)")")"
# The module keeps CUDA headers under targets/, where g++ does not look by default.
export CPATH="$CUDA_HOME/targets/x86_64-linux/include${CPATH:+:$CPATH}"
export LIBRARY_PATH="$CUDA_HOME/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
export HF_HOME="$GS_ROOT/.cache/huggingface" HF_HUB_DISABLE_TELEMETRY=1
