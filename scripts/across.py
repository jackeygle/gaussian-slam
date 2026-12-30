"""Why are two maps not joined? across.py <run folder>: matches between keyframes of different sections, one step after the other."""
import sys
import cv2, numpy as np, torch
from gslam.data import TUM
from gslam.fast_track import _Tracker
from gslam.places import Places
I = np.linalg.inv; n = lambda T: 100 * np.linalg.norm(T[:3, 3])
r = sys.argv[1]; name = r.rstrip("/").split("/")[-1].split("_", 1)[1].rsplit("_s", 1)[0]; z = np.load(r + "/trajectory.npz"); g, f, sec, lost = z["gt"], z["frames"], z["section"], z["missing"]; d = TUM("data/tum/" + name)
key = [i for i in range(5, len(f), 10) if not lost[i]]; P = Places(d.K, z_max=9.); uv = []
for i in key:
    rgb, depth = d[f[i]]; k = P.add(cv2.cvtColor((rgb * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY), depth, d.valid, np.eye(4), i); x = P.points[k]; uv.append((x[:, :2] / np.maximum(x[:, 2:], 1e-6)) * d.K[[0, 1], [0, 1]] + d.K[:2, 2])
D = P.known[0]; old = [k for k, i in enumerate(key) if sec[i] == 0]; new = [k for k, i in enumerate(key) if sec[i] == 1]; print(name, len(old), "keyframes in map 0,", len(new), "in map 1"); rows = []
for a in new:
    q = D[a, :len(P.points[a])]; S = []
    for b in old:
        s = (256 - q @ D[b, :len(P.points[b])].T).float() / 2; v, i = s.topk(2, dim=1, largest=False); u, j = s.T.topk(2, dim=1, largest=False); S.append([x.cpu().numpy() for x in ((v[:, 0] < 64) & (v[:, 0] < .8 * v[:, 1]), i[:, 0], (u[:, 0] < 64) & (u[:, 0] < .8 * u[:, 1]), j[:, 0])])
    for k in np.argsort([-s[0].sum() for s in S])[:4]:
        b = old[k]; G, i, H, j = S[k]; t = _Tracker(d.K, min_inliers=12); x = t.solve(P.points[a][G], uv[b][i[G]]); T = t.w2c.copy(); y = t.solve(P.points[b][H], uv[a][j[H]]); U = t.w2c.copy()
        A = I(g[key[b]]) @ g[key[a]]; e = lambda T, x, A: (0, None) if x is None else (len(x), float(np.round(n(I(T) @ A))))
        rows.append((key[a], key[b], float(np.round(n(A))), int(G.sum()), *e(T, x, A), int(H.sum()), *e(U, y, I(A)), None if x is None or y is None else round(n(T @ U)), round(float(np.median(P.points[a][:, 2])), 1)))
rows.sort(key=lambda r: -min(r[4], r[7])); print("image, place, true distance cm | matches, inliers, error cm | back: matches, inliers, error cm | disagreement cm | depth m")
for x in rows[:40]: print("  ", x)
