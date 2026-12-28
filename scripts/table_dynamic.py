"""Walking sequences: all methods on the same frames, scored rigidly and with scale alignment.

WildGS-SLAM is monocular, so its scale is only defined by the alignment; the scale-aligned
columns are the ones to compare with it.
"""
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from gslam.data import TUM, nearest, read_list
from gslam.metrics import align
from table import ours, splatam

SEQ = ["walking_xyz", "walking_static", "walking_halfsphere", "walking_rpy"]


def loader_times(root, rate):
    """Image time of every frame used by the other methods' TUM loaders (they differ only in `rate`)."""
    t = read_list(root / "rgb.txt")[0]
    ok = [np.abs(read_list(root / f)[0][None] - t[:, None]).min(1) < .08 for f in ("depth.txt", "groundtruth.txt")]
    t = t[ok[0] & ok[1]]; keep = [0]
    for i in range(1, len(t)):
        if t[i] - t[keep[-1]] > 1 / rate: keep.append(i)
    return t[keep]


def ate(e, g, scale):
    R, t = align(e, g); s = 1.
    if scale:                                             # Umeyama scale for the same rotation
        a, b = (e - e.mean(0)) @ R.T, g - g.mean(0); s = (a * b).sum() / (a * a).sum()
    d = s * (e - e.mean(0)) @ R.T + g.mean(0) - g
    return 100 * np.sqrt((d ** 2).sum(1).mean()), s


out = {}
for q in SEQ:
    data = TUM(f"data/tum/fr3_{q}")
    wild = [np.loadtxt(f) for f in sorted(Path("results").glob(f"wildgs*/{q}/traj/est_poses_full.txt"))]; w = wild[0]
    tw, ts = loader_times(data.root, 60), loader_times(data.root, 32); assert len(tw) == len(w), (q, len(tw), len(w))
    (i, dt), (k, dk) = nearest(data.times, tw), nearest(data.times, ts); use = (dt < 1e-4) & (dk < 1e-4); gt = data.gt[:, :3, 3]
    print(f"\n{q}: {use.sum()} common frames of {len(data)} ours / {len(w)} WildGS")
    runs = {"SplaTAM": [splatam(d)[0] for d in sorted(Path("results/splatam").glob(f"fr3_{q}_s?")) if (d / "params.npz").exists()],
            "WildGS-SLAM": wild,
            "ours": [ours(d)[0] for d in sorted(Path("results/final").glob(f"fr3_{q}_s?"))],
            "ours + loop": [np.load(d / "loop.npz")["est"] for d in sorted(Path("results/final").glob(f"fr3_{q}_s?"))]}
    for m, es in runs.items():
        v = []
        for e in es:
            if m == "SplaTAM": assert len(e) == len(ts), (len(e), len(ts))
            p = e[i[use], 1:4] if m == "WildGS-SLAM" else e[k[use] if m == "SplaTAM" else use, :3, 3]
            v.append((*ate(p, gt[use], False), ate(p, gt[use], True)[0], ate(p, gt[use], True)[1]))
        v = np.array(v); out[f"{q}/{m}"] = v.tolist()
        r = "   -  " if m.startswith("Wild") else f"{v[:, 0].mean():6.2f}"
        print(f"  {m:12s} n={len(v)}  rigid {r}   scaled {v[:, 2].mean():6.2f} [{v[:, 2].min():.2f}, {v[:, 2].max():.2f}]   scale {v[:, 3].mean():.3f}")
Path("results/table_dynamic.json").write_text(json.dumps(out, indent=1))
