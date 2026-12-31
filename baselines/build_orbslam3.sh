#!/bin/bash
# Official ORB-SLAM3 plus our player: first patch_orbslam3.py, then this inside containers/orbslam3_deps.sif, from the project folder.
set -e; cd third_party/ORB_SLAM3; export LC_ALL=C.UTF-8
build() { mkdir -p "$1/build"; (cd "$1/build"; cmake .. -DCMAKE_BUILD_TYPE=Release; make -j8 $2); }
build Thirdparty/DBoW2; build Thirdparty/g2o
[ -f Vocabulary/ORBvoc.txt ] || tar -xf Vocabulary/ORBvoc.txt.tar.gz -C Vocabulary
build . orb_live
