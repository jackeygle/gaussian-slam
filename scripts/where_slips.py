"""Where a run loses the camera: error growth, real rotation speed and people share, per 30 frames."""
import sys, numpy as np
from gslam.data import TUM
seq, tags = sys.argv[1], sys.argv[2:]
d = TUM(seq); g = d.gt; rel = lambda T: np.linalg.inv(T[:-1]) @ T[1:]
R = rel(g); ang = np.degrees(np.arccos(np.clip((np.trace(R[:, :3, :3], axis1=1, axis2=2) - 1) / 2, -1, 1)))
ppl = np.array([d.people(i)[::8, ::8].mean() for i in range(len(d))]); hole = np.array([(d[i][1][::8, ::8] == 0).mean() for i in range(len(d))])
runs = {}
for t in tags:
    for s in range(3):
        e = np.load(f"results/realtime/{t}_{d.root.name}_s{s}/trajectory.npz")["est"]
        runs[f"{t}/{s}"] = np.linalg.inv(R) @ rel(e)
print("frames    deg/f people nodepth | drift over the block, cm:", *runs)
for a in range(0, len(g) - 1, 30):
    b = min(a + 30, len(g) - 1); out = []
    for t in tags:
        for s in range(3):
            e = np.load(f"results/realtime/{t}_{d.root.name}_s{s}/trajectory.npz")["est"]
            out.append(100 * np.linalg.norm((np.linalg.inv(np.linalg.inv(g[a]) @ g[b]) @ np.linalg.inv(e[a]) @ e[b])[:3, 3]))
    print(f"{a:4d}-{b:4d} {ang[a:b].mean():5.2f} {ppl[a:b].mean():6.2f} {hole[a:b].mean():6.2f} |", *(f"{x:6.1f}" for x in out))
