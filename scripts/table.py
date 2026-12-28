"""One table for all finished runs, every method scored with the same ATE code."""
import json, sys
from pathlib import Path
import numpy as np, torch
from gslam.metrics import ate_rmse
from gslam.slam import quat_to_R

SEQ = ["fr1_desk", "fr1_desk2", "fr1_room", "fr3_walking_xyz", "fr3_walking_static", "fr3_walking_halfsphere", "fr3_walking_rpy"]
TUNED = {"fr1_desk", "fr3_walking_xyz", "fr3_walking_rpy"}


def ours(d):
    z = np.load(d / "trajectory.npz"); return z["est"], z["gt"]


def splatam(d):
    p = np.load(d / "params.npz"); q, t = p["cam_unnorm_rots"][0].T, p["cam_trans"][0].T
    w = np.tile(np.eye(4), (len(q), 1, 1)); w[:, :3, 3] = t
    w[:, :3, :3] = np.stack([quat_to_R(torch.tensor(x)).numpy() for x in q])
    return np.linalg.inv(w), np.linalg.inv(p["gt_w2c_all_frames"])


if __name__ == "__main__":
    if len(sys.argv) > 1:                                 # score one SplaTAM folder
        e, g = splatam(Path(sys.argv[1])); print(len(e), "frames, ATE", 100 * ate_rmse(e, g)[0], "cm"); sys.exit()
    out = {}
    print(f"{'ATE RMSE, cm':26s}{'SplaTAM':>28s}{'ours':>28s}")
    for s in SEQ:
        cells = []
        for name, load in (("splatam", splatam), ("final", ours)):
            v = [100 * ate_rmse(*load(d))[0] for d in sorted(Path("results", name).glob(f"{s}_s?"))
                 if (d / ("params.npz" if name == "splatam" else "metrics.json")).exists()]
            out[f"{name}/{s}"] = v
            cells.append(f"{np.mean(v):.2f} [{min(v):.2f}, {max(v):.2f}] n={len(v)}" if v else "-")
        print(f"{s + (' *' if s in TUNED else ''):26s}{cells[0]:>28s}{cells[1]:>28s}")
    print("mean [min, max] over seeds; * = used while tuning our settings")
    Path("results/table.json").write_text(json.dumps(out, indent=1))
