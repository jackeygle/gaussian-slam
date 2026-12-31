"""Score runs of other systems with the same measure as ours. score.py orb results/other/orb/<recording>/<prefix> ..."""
import json, sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from gslam.data import nearest
from gslam.metrics import ate_rmse
for p in map(Path, sys.argv[2:]):
    z = np.load(p.parent / "truth.npz"); gt, times = z["gt"], z["times"]; L = np.loadtxt(f"{p}_live.txt"); i, ok = L[:, 0].astype(int), L[:, 1] == 2
    P = np.tile(np.eye(4), (len(L), 1, 1)); P[:, :3] = L[:, 4:].reshape(-1, 3, 4); at_once = 100 * ate_rmse(P[ok], gt[i[ok]])[0]
    F = np.loadtxt(f"{p}_final.txt"); j = nearest(F[:, 0], times)[0]; good = np.isin(j, i[ok]); F, j = F[good], j[good]; j, u = np.unique(j, return_index=True); F = F[u]
    maps, count = np.unique(F[:, 8], return_counts=True); main = F[:, 8] == maps[count.argmax()]; Q = np.tile(np.eye(4), (main.sum(), 1, 1)); Q[:, :3, 3] = F[main, 1:4]; Q[:, :3, :3] = Rotation.from_quat(F[main, 4:8]).as_matrix()
    r = dict(recording=p.parent.name, run=p.name, at_once_cm=at_once, corrected_cm=100 * ate_rmse(Q, gt[j[main]])[0], tracked=ok.sum() / len(times), in_main_map=main.sum() / len(times), scored=int(np.isfinite(gt[j[main], 0, 3]).sum()), true_poses=int(np.isfinite(gt[:, 0, 3]).sum()), maps=len(maps), dropped=(len(times) - len(L)) / len(times), track_ms=L[:, 2].mean(), track_p95=np.percentile(L[:, 2], 95), delay_ms=L[:, 3].mean())
    Path(f"{p}_score.json").write_text(json.dumps({k: v if isinstance(v, str) else float(v) for k, v in r.items()}, indent=1))
    print(f"{r['recording']:23s} {r['run']:4s} at once {at_once:7.1f} | corrected {r['corrected_cm']:6.1f} cm over {r['in_main_map']:.0%} of the images ({r['scored']}/{r['true_poses']} true poses), {len(maps)} maps | tracked {r['tracked']:.0%} dropped {r['dropped']:.1%} | {r['track_ms']:.0f} ms (p95 {r['track_p95']:.0f})")
