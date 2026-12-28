"""Loop closure for finished runs of one sequence, from stored match edges. Ground truth is used for scoring only."""
import pickle, sys
from pathlib import Path
import numpy as np
from gslam.metrics import ate_rmse
from gslam.posegraph import optimise, spread, tracking_edges

for run in sorted(Path("results/final").glob(sys.argv[1] + "_s?")):
    z = np.load(run / "trajectory.npz"); est, gt = z["est"].astype(float), z["gt"]
    fr, E = pickle.load(open(run / "edges.pkl", "rb"))          # written by diag_loop.py
    new, ok = optimise(est[fr], tracking_edges(est[fr], E, tight=.005, loose=.05) + [(i, j, T, .02) for i, j, T, _ in E])
    out = spread(est, fr, new); np.savez(run / "loop.npz", est=out, gt=gt)
    print(f"RESULT {run.name}: {100 * ate_rmse(est, gt)[0]:.2f} -> {100 * ate_rmse(out, gt)[0]:.2f} cm", flush=True)
