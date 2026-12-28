"""Table of trajectory errors for finished runs: python scripts/compare.py name [name ...]"""
import json, sys
from pathlib import Path
import numpy as np
from gslam.metrics import ate_rmse
rel = lambda T: np.linalg.inv(T[:-1]) @ T[1:]
print(f"{'run':34s} {'ATE':>7s} {'median':>7s} {'max':>7s} {'@frame':>6s} | step {'median':>6s} {'p95':>6s} {'max':>6s} | PSNR")
for n in sys.argv[1:]:
    p = Path("results") / n
    if not (p / "metrics.json").exists():
        print(f"{n:34s} missing"); continue
    z = np.load(p / "trajectory.npz"); m = json.loads((p / "metrics.json").read_text()); a, e = ate_rmse(z["est"], z["gt"])
    s = np.linalg.norm((np.linalg.inv(rel(z["gt"])) @ rel(z["est"]))[:, :3, 3], axis=1)
    print(f"{n:34s} {100*a:7.2f} {100*np.median(e):7.2f} {100*e.max():7.1f} {e.argmax():6d} |      {100*np.median(s):6.2f} {100*np.percentile(s,95):6.2f} {100*s.max():6.1f} | {m.get('psnr_static_depth_pixels', 0):.2f}")
