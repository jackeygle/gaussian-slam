"""Seeds side by side for the runs of scripts/try_model.py. Arguments: tags."""
import json, sys
from pathlib import Path
import numpy as np
S = ["fr1_desk", "fr1_desk2", "fr1_room", "fr3_walking_xyz", "fr3_walking_static", "fr3_walking_halfsphere", "fr3_walking_rpy"]
for t in sys.argv[1:]:
    for q in S:
        r = [json.loads(p.read_text()) for p in sorted(Path("results/realtime").glob(f"{t}_{q}_s?/metrics.json"))]
        if r: print(f"{t:10s} {q:23s} ATE mean {np.mean([x['ate_cm'] for x in r]):6.2f}  " + " ".join(f"{x['ate_cm']:6.2f}" for x in r) + "   jumps " + " ".join(f"{x['jumps']:4d}" for x in r))
