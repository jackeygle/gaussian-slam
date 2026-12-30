"""Steps of about ten images that went wrong, with what happened there: where_big.py <run folder> ..."""
import sys
import numpy as np
from gslam.data import TUM
from gslam.metrics import ate_rmse
I = np.linalg.inv; deg = lambda T: np.degrees(np.arccos(np.clip((np.trace(T[:3, :3]) - 1) / 2, -1, 1)))
for r in sys.argv[1:]:
    z = np.load(r + "/trajectory.npz"); g, e, f, L, sec, miss = z["gt"], z["final"], z["frames"], z["log"], z["section"], z["missing"]; d = TUM("data/tum/" + r.split("/")[-1].split("_", 1)[1].rsplit("_s", 1)[0]); dt = np.r_[0, np.diff(d.times[f])]; R = []
    for a in range(0, len(f) - 10, 10):
        b = a + 10
        if not np.isfinite(g[[a, b], 0, 3]).all() or sec[a] != sec[b]: continue
        t, x = I(g[a]) @ g[b], I(e[a]) @ e[b]; w = I(t) @ x; s = slice(a + 1, b + 1); R.append((100 * np.linalg.norm(w[:3, 3]), deg(w), f[a], 100 * np.linalg.norm(t[:3, 3]), deg(t), dt[s].max(), L[a:b, 3].min(), int((L[a:b, 4] == 0).sum()), int(miss[s].sum()), sec[a]))
    R = np.array(R); print(f"{r.split('/')[-1]}: {len(R)} steps, error median {np.median(R[:, 0]):.1f} cm {np.median(R[:, 1]):.2f} deg; sum of errors in gaps >.25 s {R[R[:, 5] > .25, 0].sum():.0f}, with lost images {R[(R[:, 5] <= .25) & (R[:, 8] > 0), 0].sum():.0f}, without flow {R[(R[:, 5] <= .25) & (R[:, 8] == 0) & (R[:, 7] > 0), 0].sum():.0f}, rest {R[(R[:, 5] <= .25) & (R[:, 8] == 0) & (R[:, 7] == 0), 0].sum():.0f} cm")
    for q in sorted(set(sec)): k = (sec == q) & ~miss & np.isfinite(g[:, 0, 3]); k.sum() > 20 and print(f"   section {int(q)}: {k.sum()} images, own error {100 * ate_rmse(e[k], g[k])[0]:.1f} cm")
    for x in R[np.argsort(-R[:, 0])[:9]]: print("   image %4d: off by %.0f cm %.1f deg | true motion %.0f cm %.0f deg | longest gap %.2f s | fit %.2f, %d without flow, %d lost, section %d" % (x[2], x[0], x[1], *x[3:]))
