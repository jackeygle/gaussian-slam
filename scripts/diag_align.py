"""Test the aligner alone: finished map, start pose moved by a known amount, does it come back?

Reference = the pose the slow system used to build that same map.
"""
import sys
import numpy as np, torch
from gslam.align import Model, align, se3_exp
from gslam.data import TUM
from gslam.slam import GaussianSLAM

seq = sys.argv[1]; d = TUM(f"data/tum/{seq}"); K = torch.tensor(d.K, device="cuda"); run = f"results/final/{seq}_s0/"
s = GaussianSLAM(d.K, d.valid); s.H, s.W = 480, 640
s.map = {k: v.cuda() for k, v in torch.load(run + "map.pt").items()}; ref = np.load(run + "trajectory.npz")["est"]
V = {"colour .05 all": dict(sigma_i=(.05,) * 4), "to .02": dict(sigma_i=(.05, .05, .02, .02)), "to .005": dict(), "to .005, depth/3": dict(sigma_z=.015),
     "to .005, depth/10": dict(sigma_z=.05), "to .002, depth/3": dict(sigma_i=(.05, .03, .01, .002), sigma_z=.015)}
import time; clock = []
g = torch.Generator().manual_seed(0); frames = range(30, len(d), max(1, len(d) // 40))
E = {(v, m): [] for v in V for m in (0, 3)}
for i in frames:
    rgb, dep = d[i]; use = d.valid & ~d.people(i) if "walking" in seq else d.valid
    rgb, dep, use = (torch.as_tensor(x, device="cuda") for x in (rgb, dep, use)); G = torch.tensor(ref[i], dtype=torch.float32, device="cuda")
    for m in (0, 3):                                   # m centimetres and m degrees
        x = torch.randn(6, generator=g); x[:3] *= .01 * m / x[:3].norm(); x[3:] *= np.radians(m) / x[3:].norm()
        P = se3_exp(x.cuda()); start = G @ P
        with torch.no_grad():
            im, z, a = s.render(torch.linalg.inv(start))
            for v, o in V.items():
                torch.cuda.synchronize(); t0 = time.perf_counter(); T, _ = align(Model(im, z, a, K), rgb, dep, use, **o); clock.append(time.perf_counter() - t0); D = P @ torch.tensor(T, dtype=torch.float32, device='cuda')            # identity if recovered
                E[v, m].append((100 * D[:3, 3].norm().item(), torch.rad2deg(torch.arccos(((D[:3, :3].trace() - 1) / 2).clamp(-1, 1))).item()))
for (v, m), e in E.items():
    e = np.array(e); print(f"RESULT {seq:22s} {v:20s} start off {m} cm {m} deg -> median {np.median(e[:, 0]):5.2f} cm {np.median(e[:, 1]):.2f} deg, p90 {np.percentile(e[:, 0], 90):6.2f} cm, within 1 cm {100 * (e[:, 0] < 1).mean():.0f}%", flush=True)
print(f"RESULT {seq:22s} zz time per alignment {1000 * np.median(clock):.1f} ms")
