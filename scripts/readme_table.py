"""Fill the walking table of README.md from results/table_dynamic.json."""
import json, re
import numpy as np
r = json.load(open("results/table_dynamic.json")); rows = []
for q, star in (("walking_xyz", " *"), ("walking_static", ""), ("walking_halfsphere", ""), ("walking_rpy", " *")):
    vs = [np.array(r[f"{q}/{m}"])[:, 2] for m in ("SplaTAM", "WildGS-SLAM", "ours", "ours + loop")]
    best = min(round(v.mean(), 2) for v in vs)
    c = [(f"**{v.mean():.2f}**" if round(v.mean(), 2) == best else f"{v.mean():.2f}") + (f" [{v.min():.2f}, {v.max():.2f}]" if len(v) > 1 else "") + (f" (n={len(v)})" if len(v) < 3 else "") for v in vs]
    rows.append(f"| {q}{star} | " + " | ".join(c) + " |")
s = open("README.md").read()
s = re.sub(r"<!-- walking -->\n(\| walking.*\n)*", lambda _: "<!-- walking -->\n" + "\n".join(rows) + "\n", s)
open("README.md", "w").write(s); print("\n".join(rows))
