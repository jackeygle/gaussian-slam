"""Look up images in places remembered with true poses: how often recognised, how far off, how long it takes."""
import sys, time
import cv2, numpy as np, torch
from gslam.data import TUM
from gslam.places import Places
V = [dict(), dict(per=1000), dict(per=1000, fast=4), dict(per=1500, fast=4)]
for seq, kw in ((q, k) for q in sys.argv[1:] for k in V):
    d = TUM(seq); G = np.linalg.inv(d.gt[0]) @ d.gt; p = Places(d.K, **kw); gray = lambda x: cv2.cvtColor((x * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY); ppl = "walking" in seq
    for i in range(0, len(d), 10): c, z = d[i]; p.add(gray(c), z, d.valid & ~d.people(i) if ppl else d.valid, G[i])
    e, ms, m, n = [], [], [], 0
    for i in range(5, len(d), 10):
        c, z = d[i]; g = gray(c); torch.cuda.synchronize(); t = time.perf_counter(); w, k = p.find(g, d.valid, min_inliers=10); ms.append(1000 * (time.perf_counter() - t)); n += 1; m.append(k)
        if w is not None: e.append((k, 100 * np.linalg.norm(w[:3, 3] - G[i][:3, 3])))
    e = np.array(e).reshape(-1, 2); print(f"RESULT {d.root.name:23s} {str(kw):28s} {np.mean(ms):3.0f} ms | " + " | ".join(f">={m}: {(e[:, 0] >= m).sum()}/{n}, wrong {((e[:, 0] >= m) & (e[:, 1] > 20)).sum()}" for m in (10, 15, 20, 30)), flush=True)
