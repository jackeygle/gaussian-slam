"""Which trust in far places and in tracking gives the best path? Solves the saved graphs of finished runs again: graph_weights.py <run folder> ... (CPU)"""
import os, pickle, sys
from multiprocessing import Pool
import numpy as np
from gslam.metrics import ate_rmse
from gslam.posegraph import optimise, spread
V = {"tracking only": (None, None, 1), "as run": (1, 1, 1), "near x2": (2, 1, 1), "near x4": (4, 1, 1), "near x8": (8, 1, 1), "near depth^2": ("sq", 1, 1), "track x2": (1, 1, 2), "track x4": (1, 1, 4), "track /2": (1, 1, .5), "near x2 track /2": (2, 1, .5)}      # factors on the expected errors of near links, far links, tracking


def one(r):
    z = np.load(r + "/trajectory.npz"); g, e = z["gt"], z["final"]; L = pickle.load(open(r + "/loops.pkl", "rb")); W = np.array(sorted(L["nodes"])); W = W[W < len(g)]; k = {w: i for i, w in enumerate(W)}; out = []
    ok = np.isfinite(g[:, 0, 3]) & (z["section"] == 0) & ~z["missing"]; X = e[W]; out.append(100 * ate_rmse(e[ok], g[ok])[0])
    for near, far, c in V.values():
        E = [(k[a], k[b], T, (max(s, .1) if not ro else s * s / .02 if near == "sq" else s * near), True) for a, b, T, s, ro in L["links"] if a in k and b in k and near]
        for a, b, T, s, ro in L["chain"]:
            if a not in k or b not in k: continue
            if not ro and s >= .3 and sum(min(i, j) <= a and max(i, j) >= b for i, j, *_ in L["links"]) < 3 and near: s, ro = 1., True
            E.append((k[a], k[b], T, s if s >= .3 else s * c, ro))
        tied = {x[:2] for x in E}; E += [(i, i + 1, np.linalg.inv(X[i + 1]) @ X[i], 1., True) for i in range(len(X) - 1) if (i, i + 1) not in tied]
        Y, _ = optimise(X, E, 60); out.append(100 * ate_rmse(spread(e, W, Y)[ok], g[ok])[0])
    return r.split("/")[-1], out


if __name__ == "__main__":
    with Pool(len(os.sched_getaffinity(0))) as p: R = p.map(one, sys.argv[1:], chunksize=1)
    print("%-32s" % "", *["%s" % x for x in ["before", *V]], sep=" | ")
    for n, o in R: print("%-32s" % n, *["%5.1f" % x for x in o], sep=" | ")
    print("%-32s" % "mean", *["%5.2f" % x for x in np.mean([o for _, o in R], 0)], sep=" | ")
