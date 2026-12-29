"""Person masks at smaller network sizes against the stored ones (size 800): overlap, missed pixels, time."""
import sys, time, numpy as np, torch
from gslam.data import TUM
from gslam.people import PeopleDetector
d = TUM(sys.argv[1]); I = range(0, len(d), 12); im = [d[i][0] for i in I]; ref = [d.people(i) for i in I]
for size in (800, 600, 480, 360):
    f = PeopleDetector(size=size); [f(x) for x in im[:5]]; t = time.perf_counter(); m = [f(x) for x in im]; ms = 1000 * (time.perf_counter() - t) / len(im)
    A, B = np.array(m), np.array(ref); print(f"RESULT {d.root.name} size {size}: {ms:.0f} ms, overlap (IoU) {(A & B).sum() / (A | B).sum():.3f}, person pixels missed {(B & ~A).sum() / B.sum():.3f}, extra {(A & ~B).sum() / B.sum():.3f}", flush=True)
