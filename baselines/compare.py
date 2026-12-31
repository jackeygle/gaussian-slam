"""Our real-time runs against another system. compare.py orb|rtabmap [our tag]
Because a system that gives up on the hard part gets a small error, both are also scored on exactly the same images."""
import glob, json, sys
from pathlib import Path
import numpy as np
from gslam.data import nearest
from gslam.metrics import ate_rmse
who, tag = sys.argv[1], (sys.argv[2:] or ["v6d"])[0]
NAMES = "fr1_desk fr1_desk2 fr1_room fr3_long_office fr3_walking_static fr3_walking_xyz fr3_walking_halfsphere fr3_walking_rpy apt0 apt1 fr2_large_with_loop fr2_large_no_loop fr2_pioneer_slam fr2_pioneer_slam2 fr2_pioneer_slam3".split()
f = lambda x: f"{np.mean(x):6.1f} [{min(x):5.1f},{max(x):5.1f}]"


def theirs(p, times, tracked):
    F = np.loadtxt(p); j = nearest(F[:, 0], times)[0]; good = np.isin(j, tracked); F, j = F[good], j[good]; j, u = np.unique(j, return_index=True); F = F[u]
    maps, count = np.unique(F[:, 8], return_counts=True); main = F[:, 8] == maps[count.argmax()]; P = np.full((len(times), 4, 4), np.nan); P[j[main]] = np.eye(4); P[j[main], :3, 3] = F[main, 1:4]; return P


def ours(r, n):
    z = np.load(r / "trajectory.npz"); P = np.full((n, 4, 4), np.nan); ok = ~z["missing"] & (z["section"] == 0); P[z["frames"][ok]] = z["final"][ok]; return P


err = lambda P, gt, use: 100 * ate_rmse(P[use], gt[use])[0]
print(f"{'corrected path, cm':23s} | {who:>21s} share | {'ours':>21s} share | same images: {who:>14s} {'ours':>21s} | runs")
for n in NAMES:
    d = Path("results/other") / who / n; z = np.load(d / "truth.npz"); gt, times = z["gt"], z["times"]; true = np.isfinite(gt[:, 0, 3]); A, B = [], []
    for p in sorted(d.glob("r?_final.txt")):
        L = np.loadtxt(str(p).replace("_final", "_live")); A.append(theirs(p, times, L[L[:, 1] == 2, 0].astype(int)))
    for r in sorted(glob.glob(f"results/live/{tag}_{n}_s?")): B.append(ours(Path(r), len(times)))
    if not A or not B: print(n, "missing", len(A), len(B)); continue
    has = lambda P: np.isfinite(P[:, 0, 3]); pairs = [(err(a, gt, u), err(b, gt, u)) for a in A for b in B for u in [has(a) & has(b) & true]]
    print(f"{n:23s} | {f([err(a, gt, has(a) & true) for a in A])} {np.mean([has(a).mean() for a in A]):5.0%} | {f([err(b, gt, has(b) & true) for b in B])} {np.mean([has(b).mean() for b in B]):5.0%} | {f([x for x, _ in pairs])} {f([y for _, y in pairs])} | {len(A)} {len(B)}")
