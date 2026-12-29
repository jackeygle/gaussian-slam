"""Simulate the split system frame by frame: a map correction started at frame k is used from frame k + every.

Reported poses are causal (never revised later). Mask delay: the person mask in use is that many frames old.
"""
import argparse, json, time
from pathlib import Path
import cv2, numpy as np, torch
from gslam.data import TUM
from gslam.fast_track import KLT
from gslam.metrics import ate_rmse
from gslam.realtime import MapSide

p = argparse.ArgumentParser(); p.add_argument("seq"); p.add_argument("--every", type=int, default=10)
p.add_argument("--track-iters", type=int, default=20); p.add_argument("--map-iters", type=int, default=15)
p.add_argument("--mask-delay", type=int, default=0); p.add_argument("--seed", type=int, default=0); p.add_argument("--tag", default="")
a = p.parse_args(); torch.manual_seed(a.seed); cv2.setRNGSeed(a.seed); cv2.setNumThreads(4)
d = TUM(a.seq); people = "walking" in a.seq
front, back = KLT(d.K), MapSide(d.K, d.valid, a.track_iters, a.map_iters, a.seed)
X, pending, est, raw, tf, tb = np.eye(4), None, [], [], [], []
for i in range(len(d)):
    rgb, dep = d[i]
    use = d.valid & ~d.people(max(0, i - a.mask_delay)) if people else d.valid
    t = time.perf_counter()
    front.step(cv2.cvtColor((rgb * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY), dep, use); O = np.linalg.inv(front.w2c)
    tf.append(time.perf_counter() - t)
    if i % a.every == 0:
        if pending is not None: X = pending                       # the previous correction arrives now
        t = time.perf_counter()
        M = back.process(rgb, dep, d.people(i) if people else None, X @ O); torch.cuda.synchronize(); tb.append(time.perf_counter() - t)
        pending = M @ np.linalg.inv(O)
    est.append(X @ O); raw.append(O)
est = np.array(est); ate, err = ate_rmse(est, d.gt); r0 = ate_rmse(np.array(raw), d.gt)[0]; ms = 1000 * np.array(tb[2:])
r = dict(ate_cm=100 * ate, max_cm=100 * err.max(), front_only_ate_cm=100 * r0, front_ms=1000 * np.mean(tf), back_ms=ms.mean(), back_ms_p95=np.percentile(ms, 95),
         budget_ms=1000 * a.every / 30, args=vars(a))
print(f"RESULT {a.tag:12s} {d.root.name:23s} ATE {100 * ate:6.2f} (tracker alone {100 * r0:6.2f}) max {100 * err.max():6.1f} cm | tracker {r['front_ms']:.0f} ms | map side {ms.mean():.0f} ms, p95 {r['back_ms_p95']:.0f}, budget {r['budget_ms']:.0f}", flush=True)
o = Path(f"results/realtime/{a.tag}_{d.root.name}_s{a.seed}"); o.mkdir(parents=True, exist_ok=True)
(o / "metrics.json").write_text(json.dumps(r, indent=1)); np.savez(o / "trajectory.npz", est=est, gt=d.gt)
