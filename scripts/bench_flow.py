"""Optical flow alone, several settings on the same images, true people masks. Loading images is not timed."""
import sys, time
import cv2, numpy as np
from gslam.data import TUM
from gslam.fast_track import KLT
from gslam.metrics import ate_rmse

cv2.setNumThreads(4)
d = TUM(sys.argv[1]); people = "walking" in sys.argv[1]
V = {"full": {}, "quick": dict(quick_back=True), "quick450": dict(quick_back=True, corners=450)}
frames = []
for i in range(len(d)):
    rgb, dep = d[i]; use = d.valid & ~d.people(i) if people else d.valid
    frames.append((cv2.cvtColor((rgb * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY), dep, use))
rel = lambda T: np.linalg.inv(T[:-1]) @ T[1:]
g = np.array(d.gt)
for name, kw in V.items():
    A, S, ms, bad = [], [], [], 0
    for seed in range(3):
        cv2.setRNGSeed(seed); t = KLT(d.K, on_depth=True, **kw); est = []
        for f in frames:
            t0 = time.perf_counter(); ok = t.step(*f); ms.append(1000 * (time.perf_counter() - t0)); bad += not ok; est.append(np.linalg.inv(t.w2c))
        est = np.array(est); e = np.linalg.inv(rel(g)) @ rel(est)
        A.append(100 * ate_rmse(est, d.gt)[0]); S.append(1000 * np.median(np.linalg.norm(e[:, :3, 3], axis=1)))
    print(f"RESULT {d.root.name:23s} {name:9s} ATE {np.mean(A):6.2f} cm | step error {np.mean(S):5.2f} mm | {np.mean(ms):5.1f} ms, p95 {np.percentile(ms, 95):5.1f} | failed {bad / 3:.0f}/{len(d)}", flush=True)
