"""Could places be recognised by looks alone, wherever we think we are? far_loops.py <run folder> ...

Every keyframe of a finished real-time run is matched with all older ones; what passes the geometric check is compared with the truth."""
import pickle, sys, time
import numpy as np, torch
from gslam.data import TUM
import cv2
from gslam.places import Places
from gslam.posegraph import between
I = np.linalg.inv; n = lambda T: 100 * np.linalg.norm(T[:3, 3]); deg = lambda T: np.degrees(np.arccos(np.clip((np.trace(T[:3, :3]) - 1) / 2, -1, 1)))
for r in sys.argv[1:]:
    name = r.rstrip("/").split("/")[-1].split("_", 1)[1].rsplit("_s", 1)[0]; z = np.load(r + "/trajectory.npz"); g, e, f, sec = z["gt"], z["final"], z["frames"], z["section"]; d = TUM("data/tum/" + name)
    key = [i for i in range(5, len(f), 10)]; P = Places(d.K, z_max=9.); t = time.time(); uv = []
    for i in key:
        rgb, depth = d[f[i]]; k = P.add(cv2.cvtColor((rgb * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY), depth, d.valid, np.eye(4), i); x = P.points[k]; uv.append((x[:, :2] / np.maximum(x[:, 2:], 1e-6)) * d.K[[0, 1], [0, 1]] + d.K[:2, 2])
    D = P.known[0]; L = []; ms = []
    for a in range(10, len(key)):
        m = len(P.points[a])
        if m < 40: continue
        t0 = time.perf_counter(); score = []
        for part in range(0, a - 5, 40):
            B = D[part:min(part + 40, a - 5)]; s = (256 - torch.einsum("qb,npb->nqp", D[a, :m], B).float()) / 2; v, _ = s.topk(2, dim=2, largest=False); score.append(((v[..., 0] < 64) & (v[..., 0] < .8 * v[..., 1])).sum(1))
        score = torch.cat(score); top = score.topk(min(4, len(score))).indices.tolist(); score = score.tolist(); torch.cuda.synchronize(); ms.append(1000 * (time.perf_counter() - t0))
        for b in top:
            if score[b] < 30: continue
            same = (256 - D[a, :m] @ D[b].T).float() / 2; q = [((v[:, 0] < 64) & (v[:, 0] < .8 * v[:, 1]), i[:, 0]) for v, i in (same.topk(2, dim=1, largest=False), same.T.topk(2, dim=1, largest=False))]
            (ga, wa), (gb, wb) = [[x.cpu().numpy() for x in y] for y in q]
            for need in (40, 25):
                T = between(d.K, P.points[a], uv[a], P.points[b], uv[b], np.nonzero(ga)[0], wa[ga], wb[gb], np.nonzero(gb)[0], need)
                if T is not None: L.append((key[a], key[b], T, need, score[b])); break
    pickle.dump(L, open(r + "/far.pkl", "wb"))
    print(f"## {name}: {len(key)} keyframes, {len(L)} links, search {np.median(ms):.0f} ms, all {time.time() - t:.0f} s")
    bad = lambda i, j, T: I(T) @ I(g[j]) @ g[i]      # T takes points of camera i to camera j
    R = np.array([(i, j, need, s, n(bad(i, j, T)), deg(bad(i, j, T)), n(I(T) @ I(e[j]) @ e[i]), sec[i] != sec[j]) for i, j, T, need, s in L if np.isfinite(g[[i, j], 0, 3]).all()] or np.zeros((0, 8)))
    for need in (40, 25):
        for what, k in (("believed near", R[:, 6] < 150), ("believed far", (R[:, 6] >= 150) & (R[:, 7] == 0)), ("other section", R[:, 7] == 1)):
            x = R[k & (R[:, 2] == need) & (R[:, 0] - R[:, 1] > 60)]
            if len(x): print(f"  {need}+ matches, {what}: {len(x)} links, error median {np.median(x[:, 4]):.1f} 90% {np.percentile(x[:, 4], 90):.1f} max {x[:, 4].max():.0f} cm, wrong by >30 cm: {(x[:, 4] > 30).sum()}", *([" wrong ones (image, place, need, score, cm, deg): " + str([tuple(int(v) for v in y[:6]) for y in x[x[:, 4] > 30][:8]])] if (x[:, 4] > 30).any() else []))
    # agreement: the same correction seen from several keyframes
    N = [(i, j, T) for i, j, T, *_ in L if i - j > 60]
    print("  links between far apart in belief:", [(i, j, int(n(I(T) @ I(e[j]) @ e[i])), int(n(bad(i, j, T))) if np.isfinite(g[[i, j], 0, 3]).all() else None) for i, j, T in N if n(I(T) @ I(e[j]) @ e[i]) > 100][:40], flush=True)
