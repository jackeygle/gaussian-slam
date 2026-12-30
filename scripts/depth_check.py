"""Can the depth images tell right from wrong far links? depth_check.py <run folder> ... (CPU)"""
import os, pickle, sys
from multiprocessing import Pool
import numpy as np
from gslam.data import TUM
I = np.linalg.inv


def seen_from(da, db, T, K, step=6):
    """Points of depth image a moved to camera b: (share of a's points that land on measured depth, agree, in front of what b sees, behind it)."""
    v, u = np.mgrid[0:da.shape[0]:step, 0:da.shape[1]:step]; z = da[::step, ::step]; ok = (z > .1) & (z < 7); z = z[ok]
    p = np.c_[(u[ok] - K[0, 2]) / K[0, 0] * z, (v[ok] - K[1, 2]) / K[1, 1] * z, z] @ T[:3, :3].T + T[:3, 3]; q = p[p[:, 2] > .2]
    x, y = np.round(q[:, 0] / q[:, 2] * K[0, 0] + K[0, 2]).astype(int), np.round(q[:, 1] / q[:, 2] * K[1, 1] + K[1, 2]).astype(int); k = (x >= 0) & (y >= 0) & (x < db.shape[1]) & (y < db.shape[0]); d = db[y[k], x[k]]; m = (d > .1) & (d < 7); r = (q[k, 2] - d)[m]; tol = .10 + .03 * d[m]
    n = max(m.sum(), 1); return m.sum() / max(len(z), 1), (abs(r) < tol).sum() / n, (r < -tol).sum() / n, (r > tol).sum() / n


def one(r):
    name = r.rstrip("/").split("/")[-1].split("_", 1)[1].rsplit("_s", 1)[0]; z = np.load(r + "/trajectory.npz"); g, f = z["gt"], z["frames"]; d = TUM("data/tum/" + name); L = pickle.load(open(r + "/loops.pkl", "rb")); out = []; D = {}
    for a, b, T, s, ro in L["links"]:
        if ro or max(a, b) >= len(g) or not np.isfinite(g[[a, b], 0, 3]).all(): continue
        for i in (a, b): i in D or D.__setitem__(i, d[f[i]][1])
        e = 100 * np.linalg.norm((I(T) @ I(g[b]) @ g[a])[:3, 3]); p, q = seen_from(D[a], D[b], T, d.K), seen_from(D[b], D[a], I(T), d.K); t = I(g[b]) @ g[a]; w = seen_from(D[a], D[b], t, d.K)
        out.append((e, min(p[0], q[0]), min(p[1], q[1]), max(p[2], q[2]), w[1], a, b))
    return r, out


if __name__ == "__main__":
    with Pool(len(os.sched_getaffinity(0))) as p: R = p.map(one, sys.argv[1:], chunksize=1)
    A = np.array([x for _, o in R for x in o]); print(len(A), "far links with known truth"); lo = [0, 10, 20, 30, 50, 75, 400]
    for a, b in zip(lo, lo[1:]):
        x = A[(A[:, 0] >= a) & (A[:, 0] < b)]
        if len(x): print(f"error {a}-{b} cm: {len(x)} | overlap 10/50% {np.percentile(x[:, 1], 10):.2f} {np.median(x[:, 1]):.2f} | depth agrees 5/10/50/90% " + " ".join("%.2f" % v for v in np.percentile(x[:, 2], [5, 10, 50, 90])) + " | in front 50/90% " + " ".join("%.2f" % v for v in np.percentile(x[:, 3], [50, 90])) + f" | with the true pose {np.median(x[:, 4]):.2f}")
    for t in (.4, .5, .6, .7): print(f"asking for {t}: drops {(A[A[:, 0] < 30, 2] < t).mean():.0%} of links right within 30 cm, {(A[A[:, 0] > 60, 2] < t).mean():.0%} of those wrong by >60 cm")
