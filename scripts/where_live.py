"""Error along a live run, per 25 frames: where_live.py <run folder name> ..."""
import sys
import numpy as np
from gslam.metrics import align
for r in sys.argv[1:]:
    f = np.load(f"results/live/{r}/trajectory.npz"); e, g, i, L = f["est"], f["gt"], f["frames"], f["log"]; n = i < 120; R, t = align(e[n, :3, 3], g[n, :3, 3])
    x = 100 * np.linalg.norm(e[:, :3, 3] @ R.T + t - g[:, :3, 3], axis=1); lost = f["lost"] if "lost" in f else np.zeros(len(i), bool)
    print(r, "aligned on the first 120 frames\n  " + " ".join(f"{a}:{x[(i >= a) & (i < a + 25)].mean():.0f}{'L' if lost[(i >= a) & (i < a + 25)].any() else ''}" for a in range(0, i[-1], 25) if ((i >= a) & (i < a + 25)).any()))
