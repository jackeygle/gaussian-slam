"""Where do several runs of one recording part? where_differ.py <sequence> <run folder> ...: motion over pieces of the path, compared with the median run and the truth."""
import sys
import numpy as np
I = np.linalg.inv; n = lambda T: 100 * np.linalg.norm(T[:3, 3]); deg = lambda T: np.degrees(np.arccos(np.clip((np.trace(T[:3, :3]) - 1) / 2, -1, 1)))
R = []
for r in sys.argv[1:]:
    z = np.load(r + "/trajectory.npz"); m = z["frames"].max() + 1; P = np.full((m, 4, 4), np.nan); G = P.copy(); L = np.full((m, 2), np.nan); f = z["frames"]; P[f] = z["final"]; G[f] = z["gt"]; L[f[-len(z["log"]):]] = z["log"][:, 3:5]; R.append((P, G, L))
m = min(len(x[0]) for x in R); S = 50; rows = []
near = lambda P, i: next((j for j in range(i, min(i + 9, len(P))) if np.isfinite(P[j, 0, 3])), None)
for a in range(0, m - S - 9, S):
    M, T = [], []
    for P, G, L in R:
        i, j = near(P, a), near(P, a + S); M.append(I(P[i]) @ P[j] if None not in (i, j) else None); T.append(I(G[i]) @ G[j] if None not in (i, j) and np.isfinite(G[[i, j], 0, 3]).all() else None)
    if any(x is None for x in M): continue
    D = np.array([[n(I(x) @ y) for y in M] for x in M]); A = np.array([[deg(I(x) @ y) for y in M] for x in M]); c = int(D.sum(1).argmin())
    fit = [np.nanmedian(L[a:a + S, 0]) for *_, L in R]; nof = [int((L[a:a + S, 1] == 0).sum()) for *_, L in R]
    rows.append((D[c].mean(), a, D[c], A[c], n(M[c]), deg(M[c]), fit, nof, [n(I(t) @ x) if t is not None else np.nan for t, x in zip(T, M)]))
print("sum of typical spread %.0f cm over %d pieces" % (sum(r[0] for r in rows), len(rows)))
for r in sorted(rows, key=lambda r: -r[0])[:14]: print("image %4d-%4d: runs apart cm %s deg %s | moves %.0f cm %.0f deg | map fit %s | no flow %s | true error %s" % (r[1], r[1] + S, np.round(r[2]).astype(int), np.round(r[3], 1), r[4], r[5], np.round(r[6], 1), r[7], np.round(r[8])))
