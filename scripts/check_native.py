"""The C++/CUDA aligner must give the Python one's answer; also times both, alone on the GPU."""
import sys, time
import numpy as np, torch
from gslam.align import Model, align, se3_exp
from gslam.data import TUM
from gslam.slam import GaussianSLAM
seq = sys.argv[1]; d = TUM(f"data/tum/{seq}"); K = torch.tensor(d.K, device="cuda"); run = f"results/final/{seq}_s0/"
s = GaussianSLAM(d.K, d.valid); s.H, s.W = 480, 640; s.map = {k: v.cuda() for k, v in torch.load(run + "map.pt").items()}
ref = np.load(run + "trajectory.npz")["est"]; clock = {k: [] for k in ("draw", "prepare", "prepare_native", "python", "native")}; gap = []; off_by = 0.


def timed(k, f):
    torch.cuda.synchronize(); t = time.perf_counter(); r = f(); torch.cuda.synchronize(); clock[k].append(1000 * (time.perf_counter() - t)); return r


g = torch.Generator().manual_seed(0)
with torch.no_grad():
    for i in range(30, 430, 8):
        rgb, dep = (torch.as_tensor(x, device="cuda") for x in d[i]); use = torch.as_tensor(d.valid, device="cuda")
        off = se3_exp((torch.randn(6, generator=g) * .008).cuda()); w2c = torch.linalg.inv(torch.tensor(ref[i], dtype=torch.float32, device="cuda") @ off)
        im, z, a = timed("draw", lambda: s.render(w2c)); m = timed("prepare", lambda: Model(im, z, a, K)); m2 = timed("prepare_native", lambda: Model(im, z, a, K, native=True)); off_by = max(off_by, max((x[2] - y[2]).abs().max().item() for x, y in zip(m.levels, m2.levels))); dep = torch.where((dep == 0) & (a > .95), -z / a.clamp(min=1e-6), dep) if i % 16 == 14 else dep; o = dict(prior=(.01, .01), n_eff=1000)
        A, sa = timed("python", lambda: align(m, rgb, dep, use, **o)); B, sb = timed("native", lambda: align(m2, rgb, dep, use, native=True, **o))
        gap.append((1000 * np.linalg.norm(A[:3, 3] - B[:3, 3]), 1000 * np.abs(A[:3, :3] - B[:3, :3]).max(), abs(sa - sb)))
print(f"RESULT {seq}: python vs native, largest gap {np.max(gap, 0)[0]:.3f} mm, {np.max(gap, 0)[1]:.3f} mrad, share {np.max(gap, 0)[2]:.4f} over {len(gap)} frames; prepared planes differ by at most {off_by:.2g}")
print("RESULT ", "  ".join(f"{k} {np.median(v[3:]):.1f} ms (p95 {np.percentile(v[3:], 95):.1f})" for k, v in clock.items()))
