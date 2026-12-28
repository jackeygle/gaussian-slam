"""Stage A: SAM 2 masks + SigLIP 2 vectors for selected views. Stage B: fuse into 3D objects."""
import json, sys, time
from pathlib import Path
import cv2, numpy as np, torch
from gslam.data import TUM
from gslam.semantics import SAM, Encoder, fuse, visible_pixels

seq, run, nviews = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 60
data = TUM(seq); g = {k: v.cuda() for k, v in torch.load(run / "map.pt").items()}
w2c = torch.linalg.inv(torch.tensor(np.load(run / "trajectory.npz")["est"], dtype=torch.float32)).cuda()
K = torch.tensor(data.K).cuda(); H, W = 480, 640
lost = set(json.loads((run / "metrics.json").read_text()).get("lost_frames", []))
held = [int(k) for k in json.loads(Path("scripts/semantic_queries.json").read_text()).get(data.root.name, {})]
raw = run / "semantic_views.pt"
t0 = time.time()
if not raw.exists():
    from transformers import pipeline
    from PIL import Image
    sam = pipeline("mask-generation", model=SAM, device=0, points_per_batch=128)
    enc = Encoder(); print(f"models loaded {time.time() - t0:.0f} s", flush=True)
    views = []
    for chunk in np.array_split(np.arange(len(data)), nviews):
        chunk = [i for i in chunk if i not in lost and all(abs(i - h) > 5 for h in held)]
        if not chunk:
            continue
        # The sharpest frame of each stretch: hand-held video has motion blur.
        i = max(chunk, key=lambda j: cv2.Laplacian(cv2.imread(str(data.root / data.frames[j][1]), 0), cv2.CV_64F).var())
        rgb = data[i][0]; use = data.valid.copy(); person = data.people(i)
        if person is not None:
            use &= ~person
        ms = sam(Image.fromarray((rgb * 255).astype(np.uint8)))["masks"]
        ms = [np.asarray(m, bool) for m in ms]
        ms = [m & use for m in ms if 80 < m.sum() < .5 * H * W and (m & ~use).sum() < .2 * m.sum()]
        if not ms:
            continue
        ms = torch.tensor(np.stack(ms)).cuda()
        f = enc.crops(torch.tensor(rgb).cuda(), ms)
        views.append((int(i), visible_pixels(g, w2c[i], K, H, W).int().cpu(), ms.flatten(1).cpu(), f.cpu()))
        if len(views) % 10 == 1:
            print(f"view {len(views)} frame {i}: {len(ms)} masks, {time.time() - t0:.0f} s", flush=True)
    torch.save(views, raw)
else:
    views = torch.load(raw)
t1 = time.time()
member, feat, count = fuse([(p.long(), m, f) for _, p, m, f in views], len(g["xyz"]))
torch.save(dict(member=[torch.nonzero(m)[:, 0].cpu() for m in member], feat=feat.cpu(), views=count.cpu()), run / "objects.pt")
print(f"{len(views)} views, {sum(len(v[2]) for v in views)} masks -> {len(member)} objects; fuse {time.time() - t1:.0f} s; "
      f"mem {torch.cuda.max_memory_allocated() / 2**30:.1f}G\nBUILD OK")
