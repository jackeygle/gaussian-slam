"""Image list and camera settings of a recording for the other systems: exactly the images our own runs get."""
import sys
from pathlib import Path
import numpy as np
from gslam.data import TUM
seq, out = sys.argv[1], Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True); d = TUM(seq); own = (d.root / "calib.txt").exists()
limit = int(13 * d.per_metre) if d.per_metre != 5000 else 0            # same far limit as in gslam/data.py
(out / "images.txt").write_text("".join(f"{t:.6f} {a} {b} {limit}\n" for t, a, b, _ in d.frames)); np.savez(out / "truth.npz", gt=d.gt, times=d.times)
name = d.root.name; base = Path("third_party/ORB_SLAM3/Examples/RGB-D") / f"TUM{3 if own else name[2]}.yaml"; s = base.read_text()      # the authors' own settings where they exist
if own:
    new = {"Camera1.fx": d.K[0, 0], "Camera1.fy": d.K[1, 1], "Camera1.cx": d.K[0, 2], "Camera1.cy": d.K[1, 2], "RGBD.DepthMapFactor": d.per_metre}
    s = "\n".join(next((f"{k}: {float(v):.4f}" for k, v in new.items() if l.startswith(k + ":")), l) for l in s.split("\n"))
(out / "orb.yaml").write_text(s)
(out / "camera.txt").write_text(" ".join(f"{float(x):.6f}" for x in (d.K[0, 0], d.K[1, 1], d.K[0, 2], d.K[1, 2], *(d.dist if d.dist is not None else [0] * 5), d.per_metre)) + "\n")
