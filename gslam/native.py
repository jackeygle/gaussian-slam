"""Builds (once) and loads the C++/CUDA alignment core. Needs nvcc, ninja and the Eigen headers in EIGEN_DIR."""
import os
from pathlib import Path
from torch.utils.cpp_extension import load

here = Path(__file__).resolve().parent
core = load("gslam_align", [str(here / "csrc/align.cpp"), str(here / "csrc/align.cu")], extra_cflags=["-O3"], extra_cuda_cflags=["-O3"],
            extra_include_paths=[os.environ.get("EIGEN_DIR", str(here.parent / "third_party/eigen"))])
