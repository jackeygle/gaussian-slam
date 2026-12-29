"""Speed and accuracy of trackers that do not use the Gaussian map. Loading images is not timed."""
import json, sys, time
from pathlib import Path
import cv2, numpy as np
from gslam.data import TUM
from gslam.fast_track import KLT, ORB
from gslam.metrics import ate_rmse
from gslam.odometry import FeatureOdometry

cv2.setNumThreads(4); cv2.setRNGSeed(0)
d = TUM(sys.argv[1]); people = "walking" in sys.argv[1]


class SIFT:
    def __init__(self, K): self.o, self.w2c = FeatureOdometry(K), np.eye(4)
    def step(self, rgb, depth, use):
        p = self.o.estimate(rgb, depth, use); found = p is not None or len(self.o.refs) == 0
        if p is not None: self.w2c = p
        self.o.commit(self.w2c); return found
    keyframes = property(lambda s: len(s.o.refs))


T = {"sift": SIFT(d.K), "orb": ORB(d.K), "klt": KLT(d.K)}
est, sec, bad = ({k: [] for k in T} for _ in range(3))
for i in range(len(d)):
    rgb, dep = d[i]; use = d.valid & ~d.people(i) if people else d.valid
    for k, t in T.items():
        t0 = time.perf_counter()
        im = rgb if k == "sift" else cv2.cvtColor((rgb * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
        ok = t.step(im, dep, use); sec[k].append(time.perf_counter() - t0)
        est[k].append(np.linalg.inv(t.w2c)); bad[k].append(not ok)
out = {}
for k, t in T.items():
    a, e = ate_rmse(np.array(est[k]), d.gt); ms = 1000 * np.array(sec[k])
    out[k] = dict(ate_cm=100 * a, max_cm=100 * e.max(), ms_mean=ms.mean(), ms_p95=np.percentile(ms, 95), failed=int(sum(bad[k])), keyframes=t.keyframes)
    print(f"RESULT {d.root.name:23s} {k:5s} ATE {100 * a:7.2f}  max {100 * e.max():6.1f} cm | {ms.mean():5.1f} ms, p95 {np.percentile(ms, 95):5.1f} | failed {sum(bad[k]):3d}/{len(d)} | keyframes {t.keyframes}", flush=True)
p = Path("results/realtime"); p.mkdir(exist_ok=True); (p / f"bench_{d.root.name}.json").write_text(json.dumps(out, indent=1))
