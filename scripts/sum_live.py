"""Table of live runs, mean over seeds: sum_live.py <tag> ..."""
import json, sys
from pathlib import Path
import numpy as np
S = "fr1_desk fr1_desk2 fr1_room fr3_walking_static fr3_walking_xyz fr3_walking_halfsphere fr3_walking_rpy".split()
for tag in sys.argv[1:]:
    for q in S:
        r = [json.loads(p.read_text()) for p in sorted(Path("results/live").glob(f"{tag}_{q}_s?/metrics.json"))]
        if not r: print(f"{tag:9s} {q:23s} no result"); continue
        f = lambda k: [x[k] for x in r]
        line = f"{tag:9s} {q:23s} ATE {np.mean(f('ate_cm')):6.2f} ({' '.join(f'{x:.1f}' for x in f('ate_cm'))}) | track {np.mean(f('track_ms')):.0f} p95 {np.mean(f('track_p95')):.0f} ms | dropped {100 * np.mean([x['dropped'] / x['frames'] for x in r]):.1f}%"
        if any(f_ for f_ in (x.get("lost") for x in r)) and "after_cm" not in r[0] and "after_cm" not in r[-1]: line += f" | lost {[x.get('lost', 0) for x in r]} frames, without them {np.mean([x.get('tracked_ate_cm', x['ate_cm']) for x in r]):.2f}"
        if "after_cm" in r[0]: line += f" | after {' '.join('-' if x is None else f'{x:.1f}' for x in f('after_cm'))} cm | wait {f('frames_to_recover')} | usable {np.mean(f('share_after')):.2f}"
        if "end_cm" in r[0]: line += f" | at the end {' '.join('-' if x is None else f'{x:.1f}' for x in f('end_cm'))} cm of {np.mean(f('end_share')):.2f}, whole path {' '.join(f"{x.get('end_ate_cm', -1):.1f}" for x in r)} cm, sections {f('sections')} joins {f('joins')}"
        print(line)
