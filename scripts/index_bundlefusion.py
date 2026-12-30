"""Make a BundleFusion recording readable by gslam.data.TUM: index_bundlefusion.py <folder with frame-*.color.jpg> ...
Its poses were estimated by BundleFusion from the same images, not measured from outside."""
import sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
for d in map(Path, sys.argv[1:]):
    info = dict(l.split(" = ", 1) for l in (d / "info.txt").read_text().splitlines() if " = " in l); K = np.array(info["m_calibrationColorIntrinsic"].split(), float).reshape(4, 4); names = sorted(x.name[:-len(".color.jpg")] for x in d.glob("*.color.jpg")); L = [[], [], []]
    for i, n in enumerate(names):
        t = f"{i / 30:.6f}"; L[0].append(f"{t} {n}.color.jpg"); L[1].append(f"{t} {n}.depth.png")
        try: P = np.array((d / f"{n}.pose.txt").read_text().split(), float).reshape(4, 4); assert np.isfinite(P).all(); L[2].append(" ".join([t, *(f"{x:.6f}" for x in (*P[:3, 3], *Rotation.from_matrix(P[:3, :3]).as_quat()))]))
        except (ValueError, AssertionError): pass
    for name, x in zip(("rgb", "depth", "groundtruth"), L): (d / f"{name}.txt").write_text("\n".join(x) + "\n")
    (d / "calib.txt").write_text(f"{K[0, 0]} {K[1, 1]} {K[0, 2]} {K[1, 2]} {info['m_depthShift']}\n"); print(d, len(names), "images,", len(L[2]), "poses")
