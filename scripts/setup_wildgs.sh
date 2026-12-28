#!/bin/bash
# WildGS-SLAM environment, following its README (CUDA 11.8, torch 2.1). Everything stays in the project folder.
set -eo pipefail
G=$(cd "$(dirname "$0")/.." && pwd); W=$G/third_party/WildGS-SLAM; E=$G/third_party/env_wildgs
source /etc/profile; module load mamba
export PYTHONNOUSERSITE=1 PIP_CACHE_DIR=$G/.cache/pip XDG_CACHE_HOME=$G/.cache
[ -x $E/bin/nvcc ] || mamba create -y -q -p $E --override-channels -c "nvidia/label/cuda-11.8.0" -c conda-forge python=3.10 cuda-toolkit pip
[ -x $E/bin/x86_64-conda-linux-gnu-g++ ] || mamba install -y -q -p $E --override-channels -c conda-forge "gxx_linux-64=11.*"
export CC=$E/bin/x86_64-conda-linux-gnu-gcc CXX=$E/bin/x86_64-conda-linux-gnu-g++
ln -sf $CXX $E/bin/g++; ln -sf $CC $E/bin/gcc
P="$E/bin/python -m pip install -q"; export CUDA_HOME=$E PATH=$E/bin:$PATH TORCH_CUDA_ARCH_LIST=7.0
echo "STEP torch"; $P numpy==1.26.3 setuptools==78.1.1 wheel; $P torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu118
$P torch-scatter -f https://data.pyg.org/whl/torch-2.1.0+cu118.html
$P xformers==0.0.22.post7+cu118 --no-deps --index-url https://download.pytorch.org/whl/cu118
echo "STEP extensions"; cd $W
for d in lietorch diff-gaussian-rasterization-w-pose simple-knn; do $P --no-build-isolation ./thirdparty/$d/; echo "built $d"; done
$P --no-build-isolation .; echo "built droid_backends"
echo "STEP requirements"; $P -r requirements.txt "numpy==1.26.3" "setuptools==78.1.1" gdown "huggingface_hub<0.26" safetensors
$P mmcv-full -f https://download.openmmlab.com/mmcv/dist/cu118/torch2.1.0/index.html
mkdir -p pretrained; [ -s pretrained/droid.pth ] || $E/bin/gdown -q 1PpqVt1H4maBa_GbPJp4NwxRsd9jk-elh -O pretrained/droid.pth
cd $G; $E/bin/python -c "import numpy, torch, lietorch, simple_knn, diff_gaussian_rasterization, droid_backends, mmcv, torch_scatter, xformers; print('IMPORT OK', torch.__version__, numpy.__version__)"
ls -la $W/pretrained; du -sh $E
