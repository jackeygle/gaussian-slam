#!/bin/bash
#SBATCH -p batch-skl,batch-csl
#SBATCH -c 8
#SBATCH --mem=24G
#SBATCH -t 00:20:00
#SBATCH -J gs-rtab
#SBATCH -o logs/%x-%A_%a.out
# RTAB-Map at true speed; one recording and one repeat per task: --array=0-44 (15 recordings x 3 repeats)
source ./env.sh; cd $GS_ROOT
S=(fr1_desk fr1_desk2 fr1_room fr3_long_office fr3_walking_static fr3_walking_xyz fr3_walking_halfsphere fr3_walking_rpy apt0 apt1 fr2_large_with_loop fr2_large_no_loop fr2_pioneer_slam fr2_pioneer_slam2 fr2_pioneer_slam3)
s=${S[$((SLURM_ARRAY_TASK_ID % 15))]}; r=r$((SLURM_ARRAY_TASK_ID / 15)); o=results/other/rtabmap/$s
# Options its authors give for TUM; ResetCountdown lets it go on in a new map after getting lost.
apptainer exec --containall --no-home -B $GS_ROOT:/w --pwd /w containers/rtabmap.sif baselines/rtabmap/build/rtabmap_live data/tum/$s $o/images.txt $o/camera.txt $o/$r ${RATE:-1} \
  Rtabmap/DetectionRate 2 RGBD/LinearUpdate 0 RGBD/AngularUpdate 0 Mem/STMSize 30 Odom/ResetCountdown 1 > logs/rtab_${s}_$r.log 2>&1 || { echo "FAILED $s $r"; tail -5 logs/rtab_${s}_$r.log; }
python baselines/score.py rtabmap $o/$r; tail -1 logs/rtab_${s}_$r.log
