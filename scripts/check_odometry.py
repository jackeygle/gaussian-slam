"""Accuracy of the feature odometry alone (CPU)."""
import sys, time
import numpy as np
from gslam.data import TUM
from gslam.metrics import ate_rmse
from gslam.odometry import FeatureOdometry
d = TUM(sys.argv[1]); mask = len(sys.argv) > 2
o = FeatureOdometry(d.K); T = np.eye(4); est, lost, inl = [], 0, []; t0 = time.time()
for i in range(len(d)):
    rgb, dep = d[i]; use = d.valid & ~d.people(i) if mask else d.valid
    p = o.estimate(rgb, dep, use)
    if p is None: lost += i > 0
    else: T = p; inl.append(o.inliers)
    o.commit(T); est.append(np.linalg.inv(T))
est = np.array(est); rel = lambda T: np.linalg.inv(T[:-1]) @ T[1:]
s = 100 * np.linalg.norm((np.linalg.inv(rel(d.gt)) @ rel(est))[:, :3, 3], axis=1)
a, e = ate_rmse(est, d.gt)
print(f"{sys.argv[1:]} ATE {100*a:.2f} cm max {100*e.max():.1f} | step err median {np.median(s):.2f} p95 {np.percentile(s,95):.2f} max {s.max():.1f} cm | no estimate {lost} | inliers median {np.median(inl):.0f} min {min(inl)} | {(time.time()-t0)/len(d):.3f} s/frame")
