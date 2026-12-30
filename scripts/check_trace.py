"""Were recognised places right? check_trace.py <run folder> ...: true error of the recognised pose and after alignment with the map."""
import pickle, sys
import numpy as np
from gslam.data import TUM
I = np.linalg.inv; n = lambda T: 100 * np.linalg.norm(T[:3, 3]); deg = lambda T: np.degrees(np.arccos(np.clip((np.trace(T[:3, :3]) - 1) / 2, -1, 1)))
for r in sys.argv[1:]:
    z = np.load(r + "/trajectory.npz"); g = z["gt"]; print(r)
    for i, k, a, b, m, w, there, T, share, lost in pickle.load(open(r + "/trace.pkl", "rb")):
        if w < 0 or w >= len(g): continue
        t = I(g[w]) @ g[i]; e, f = I(t) @ there, I(t) @ there @ T
        print(f"  image {i} (recognised {i - k} ago) section {a}->{b} place {w} matches {m} share {share:.2f} lost {lost} | place distance {n(t):.0f} cm | recognised: {n(e):.1f} cm {deg(e):.1f} deg | after alignment {n(f):.1f} cm {deg(f):.1f} deg | moved {n(T):.1f} cm {deg(T):.1f} deg")
