#!/bin/bash
#SBATCH -p batch-skl,batch-csl
#SBATCH -c 8
#SBATCH --mem=24G
#SBATCH -t 00:20:00
#SBATCH -J gs-orb
#SBATCH -o logs/%x-%A_%a.out
# ORB-SLAM3 at true speed; one recording and one repeat per task: --array=0-44 (15 recordings x 3 repeats)
source ./env.sh; cd $GS_ROOT
S=(fr1_desk fr1_desk2 fr1_room fr3_long_office fr3_walking_static fr3_walking_xyz fr3_walking_halfsphere fr3_walking_rpy apt0 apt1 fr2_large_with_loop fr2_large_no_loop fr2_pioneer_slam fr2_pioneer_slam2 fr2_pioneer_slam3)
s=${S[$((SLURM_ARRAY_TASK_ID % 15))]}; r=r$((SLURM_ARRAY_TASK_ID / 15)); o=results/other/orb/$s; O=third_party/ORB_SLAM3
apptainer exec --containall --no-home -B $GS_ROOT:/w --pwd /w --env LD_LIBRARY_PATH=/w/$O/lib:/w/$O/Thirdparty/DBoW2/lib:/w/$O/Thirdparty/g2o/lib:/usr/local/lib containers/orbslam3_deps.sif \
  $O/Examples_old/Stereo-Inertial/orb_live $O/Vocabulary/ORBvoc.txt $o/orb.yaml data/tum/$s $o/images.txt $o/$r ${RATE:-1} > logs/orb_${s}_$r.log 2>&1 || { echo "FAILED $s $r"; tail -5 logs/orb_${s}_$r.log; }
python baselines/score.py orb $o/$r
