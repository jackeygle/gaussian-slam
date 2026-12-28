"""Find things in the map by text. With --eval, score against hand-drawn boxes."""
import argparse, json
from pathlib import Path
import cv2, numpy as np, torch
from gslam.data import TUM
from gslam.semantics import Encoder, draw, visible_pixels

p = argparse.ArgumentParser(); p.add_argument("seq"); p.add_argument("run")
p.add_argument("--text", nargs="*", default=[]); p.add_argument("--eval", action="store_true")
p.add_argument("--score", choices=["plain", "centred", "contrast"], default="plain")
a = p.parse_args(); run = Path(a.run); data = TUM(a.seq)
g = {k: v.cuda() for k, v in torch.load(run / "map.pt").items()}
w2c = torch.linalg.inv(torch.tensor(np.load(run / "trajectory.npz")["est"], dtype=torch.float32)).cuda()
K = torch.tensor(data.K).cuda(); H, W = 480, 640
obj = torch.load(run / "objects.pt"); feat = obj["feat"].cuda()
member = torch.zeros(len(feat), len(g["xyz"]), dtype=torch.bool, device="cuda")
for i, m in enumerate(obj["member"]):
    member[i, m.cuda()] = True
enc = Encoder()
BANK = """table desk floor wall ceiling window door cabinet shelf box paper book cable screen keyboard mouse chair bottle cup
poster lamp phone bag bin plant toy tool pen laptop machine pipe beam cloth sofa clock picture shoe rope plug""".split()
bank = feat @ enc.text(BANK).T
stuff = feat @ enc.text(["object", "things", "stuff", "texture"]).T


def score(q, kind):
    """plain: cosine. centred: minus the object's mean similarity to common nouns (some
    objects match every phrase). contrast: how much better the phrase fits than vague words."""
    s = feat @ enc.text([q])[0]
    return s if kind == "plain" else s - (bank.mean(1) if kind == "centred" else stuff.max(1).values)


def highlight(o, i):
    grey = g["rgb"].clamp(0, 1).mean(1, keepdim=True).expand(-1, 3) * .45 + .25
    col = torch.where(member[o][:, None], torch.tensor([1., .15, .1], device="cuda") * .75 + g["rgb"].clamp(0, 1) * .25, grey)
    im = draw(g, w2c[i], K, H, W, rgb=col, bg=1.)[0]
    return np.ascontiguousarray((im.detach().clamp(0, 1).cpu().numpy() * 255).astype(np.uint8))


def text(im, s, colour=(20, 20, 20)):
    cv2.rectangle(im, (0, 0), (W, 34), (255, 255, 255), -1)
    cv2.putText(im, s, (8, 25), cv2.FONT_HERSHEY_SIMPLEX, .7, colour, 2, cv2.LINE_AA); return im


for q in a.text:
    s = score(q, a.score); top = s.topk(3)
    for r, (v, o) in enumerate(zip(*top)):
        xyz = g["xyz"][member[o]]; lo, hi = xyz.quantile(.05, 0), xyz.quantile(.95, 0)
        print(f"{q!r} #{r + 1} object {o.item()} score {v:.3f} centre {[round(x, 2) for x in xyz.median(0).values.tolist()]} m "
              f"size {[round(x, 2) for x in (hi - lo).tolist()]} m views {int(obj['views'][o])}")
for kind in ["plain", "centred", "contrast"] if a.eval else []:
        rows, tiles = [], []
        for frame, qs in json.loads(Path("scripts/semantic_queries.json").read_text())[data.root.name].items():
            i = int(frame); pix = visible_pixels(g, w2c[i], K, H, W); vis = pix >= 0
            n_vis = (member & vis).sum(1); cand = torch.nonzero(n_vis >= 15)[:, 0]
            for q, boxes in qs.items():
                s = score(q, kind)[cand]; order = cand[s.argsort(descending=True)]
                res, place = [], []
                for o in order.tolist():
                    px = pix[member[o] & vis]; u, v = (px % W).float(), (px // W).float()
                    cu, cv_ = u.median().item(), v.median().item()
                    b = [u.quantile(.05).item(), v.quantile(.05).item(), u.quantile(.95).item(), v.quantile(.95).item()]
                    best, inside = 0, False
                    for x0, y0, x1, y1 in boxes:
                        if x0 - 8 <= cu <= x1 + 8 and y0 - 8 <= cv_ <= y1 + 8:
                            inside = True
                            inter = max(0, min(x1, b[2]) - max(x0, b[0])) * max(0, min(y1, b[3]) - max(y0, b[1]))
                            best = max(best, inter / ((x1 - x0) * (y1 - y0) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-6))
                    res.append(best); place.append(inside)                         # IoU of a hit, 0 for a wrong place
                good = [k + 1 for k, x in enumerate(res) if x > .25]
                rows.append(dict(frame=i, query=q, iou_top1=round(res[0], 3), right_place=place[0], first_good_rank=good[0] if good else None, visible_objects=len(res)))
                if kind == a.score:
                    print(f"frame {i:4d} {q:32s} top-1 IoU {res[0]:.2f}  first good rank {rows[-1]['first_good_rank']} of {len(res)}")
                if kind != a.score:
                    continue
                h = highlight(order[0].item(), i)
                for b in boxes:
                    cv2.rectangle(h, tuple(b[:2]), tuple(b[2:]), (0, 170, 0), 2)
                tiles.append(text(h, f"{q} [{i}]", (0, 130, 0) if res[0] > .25 else (200, 0, 0)))
        n = len(rows); hit = lambda k: sum(r["first_good_rank"] is not None and r["first_good_rank"] <= k for r in rows)
        where = sum(r["right_place"] for r in rows)
        out = dict(score=kind, queries=n, right_place=where, top1=hit(1), top3=hit(3), found_at_any_rank=hit(10**9), rows=rows)
        (run / f"semantic_eval_{kind}.json").write_text(json.dumps(out, indent=1))
        print(f"SUMMARY {data.root.name} {kind}: right place {where}/{n}, top-1 IoU>0.25 {hit(1)}/{n}, top-3 {hit(3)}/{n}, object exists {hit(10**9)}/{n}")
        if kind != a.score:
            continue
        while len(tiles) % 4:
            tiles.append(np.full_like(tiles[0], 255))
        cv2.imwrite(str(run / "semantic_eval.png"), np.vstack([np.hstack(tiles[k:k + 4]) for k in range(0, len(tiles), 4)])[..., ::-1])
print("QUERY OK")
