"""What would loop closure do to the paths of finished real-time runs? CPU only: python scripts/loop_offline.py n9_ n10_ ..."""
import os, sys
from multiprocessing import Pool
from pathlib import Path
import cv2, numpy as np
from gslam.data import TUM
from gslam.metrics import ate_rmse
from gslam.posegraph import match_edges, optimise, spread
cv2.setNumThreads(1); V = {f"track {t*1000:g} mm loop {o*1000:g}": (t, o) for t in (.002, .004, .008, .012) for o in (.02, .04)}


def chain(poses, frames, E, tight):
    """Consecutive keyframes; a long gap between them means the camera was lost, so nothing ties them."""
    return [(k, k + 1, np.linalg.inv(poses[k + 1]) @ poses[k], tight if frames[k + 1] - frames[k] < 30 else 1.) for k in range(len(poses) - 1)]


if __name__ == "__main__":
    runs = sorted(r for t in sys.argv[1:] for r in Path("results/live").glob(t + "*")); print("%-30s %6s %5s  " % ("run", "before", "loops"), *V, sep=" | ")
    with Pool(len(os.sched_getaffinity(0))) as pool:
        for r in runs:
            z = np.load(r / "trajectory.npz"); s = r.name.split("_", 1)[1].rsplit("_s", 1)[0]; data = TUM("data/tum/" + s); ok = ~z["missing"] & (z["section"] == 0) if "missing" in z else ~z["lost"]; est, gt, idx = z["final" if "final" in z else "est"][ok], z["gt"][ok], z["frames"][ok]
            pos = np.unique(np.r_[np.searchsorted(idx, np.arange(idx[0], idx[-1], 10))]); fr = idx[pos]; full = np.tile(np.eye(4), (idx[-1] + 1, 1, 1)); full[idx] = est
            E, _ = match_edges(data, fr, full, data.K, "walking" in s, pool=pool); far = [e for e in E if e[1] - e[0] > 3]; row = []
            for t, o in V.values(): X, _ = optimise(est[pos], chain(est[pos], fr, E, t) + [(i, j, T, o) for i, j, T, _ in far]); row.append(100 * ate_rmse(spread(est, pos, X), gt)[0])
            err = [100 * np.linalg.norm((np.linalg.inv(gt[pos[b]]) @ gt[pos[a]] @ np.linalg.inv(T))[:3, 3]) for a, b, T, _ in far]
            print("%-30s %6.2f %5d  " % (r.name, 100 * ate_rmse(est, gt)[0], len(far)), *["%6.2f" % x for x in row], " loop edge error median/90%% %.1f %.1f" % tuple(np.percentile(err, [50, 90])) if err else "", sep=" | ", flush=True)
