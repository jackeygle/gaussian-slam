#!/bin/bash
#SBATCH -p batch-skl,batch-csl
#SBATCH -c 8
#SBATCH --mem=24G
#SBATCH -t 00:40:00
#SBATCH -J gs-rtabchk
#SBATCH -o logs/%x-%A_%a.out
#SBATCH --array=0-3
# Is our RTAB-Map player fair? The authors' own tool on every image without a clock, on undistorted images as in our player.
source ./env.sh; cd $GS_ROOT; S=(fr2_large_no_loop fr2_large_with_loop fr2_pioneer_slam2 fr1_desk2); s=${S[$SLURM_ARRAY_TASK_ID]}; o=results/other/rtabmap_official/$s; n=${s#fr?_}; w=$o/rgbd_dataset_freiburg${s:2:1}_$n
python - $s $w <<'P'
import sys, cv2, numpy as np
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from gslam.data import TUM
d = TUM("data/tum/" + sys.argv[1]); w = Path(sys.argv[2]); [(w / x).mkdir(parents=True, exist_ok=True) for x in ("rgb_sync", "depth_sync")]
def one(i):
    im, z = d.compact(i); n = f"{d.times[i]:.6f}.png"; cv2.imwrite(str(w / "rgb_sync" / n), im[..., ::-1]); cv2.imwrite(str(w / "depth_sync" / n), z)
list(ThreadPoolExecutor(8).map(one, range(len(d)))); (w / "groundtruth.txt").write_text(Path("data/tum", sys.argv[1], "groundtruth.txt").read_text())
P
apptainer exec --containall --no-home -B $GS_ROOT:/w --pwd /w containers/rtabmap.sif rtabmap-rgbd_dataset --quiet --output $o --Rtabmap/DetectionRate 2 --RGBD/LinearUpdate 0 --RGBD/AngularUpdate 0 --Mem/STMSize 30 --Odom/ResetCountdown 1 $w > $o/log.txt 2>&1
echo "$s official tool:"; grep -E "rmse|ERROR|Total time" $o/log.txt; rm -r $w $o/*.db
