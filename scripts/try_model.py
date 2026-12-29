"""Simulate tracking every frame against the map while the map itself is always one keyframe interval old.

Reported poses are causal. `--init velocity` drops the optical-flow tracker.
"""
import argparse, json, time
from pathlib import Path
import cv2, numpy as np, torch
import torch.nn.functional as F
from gslam.align import Model, align
from gslam.data import TUM
from gslam.fast_track import KLT, carry_mask
from gslam.metrics import ate_rmse
from gslam.realtime import MapSide

p = argparse.ArgumentParser(); p.add_argument("seq"); p.add_argument("--every", type=int, default=10)
p.add_argument("--map-iters", type=int, default=15); p.add_argument("--init", choices=["klt", "velocity"], default="klt")
p.add_argument("--n-eff", type=float, default=0, help="0: no fusion, the alignment replaces the flow pose")
p.add_argument("--geo-mask", action="store_true", help="leave out what stood in front of the map in the last frame")
p.add_argument("--detector", type=int, default=0, help="live detector: starts every N frames, answers N frames later")
p.add_argument("--carry", action="store_true", help="move late masks with the camera and drop points that were on people")
p.add_argument("--fill", action="store_true", help="where the sensor has no depth, compare brightness at the depth of the map")
p.add_argument("--on-depth", action="store_true"); p.add_argument("--far", action="store_true", help="see KLT")
p.add_argument("--native", action="store_true"); p.add_argument("--mask-delay", type=int, default=0); p.add_argument("--seed", type=int, default=0); p.add_argument("--tag", required=True)
a = p.parse_args(); torch.manual_seed(a.seed); cv2.setRNGSeed(a.seed); cv2.setNumThreads(4)
d = TUM(a.seq); people = "walking" in a.seq; K = torch.tensor(d.K, device="cuda")
front, back = KLT(d.K, on_depth=a.on_depth, far=a.far), MapSide(d.K, d.valid, 0, a.map_iters, a.seed); s = back.s
sync = torch.cuda.synchronize
cur, est, tk, tg, tb, rejected, shares = None, [], [], [], [], 0, []
O0 = np.eye(4); moving = None; log = []                 # per frame: inlier share, flow points kept, no-depth share, part of that the map covers


def in_front(z, alpha, depth):
    """Where the camera sees something clearly nearer than the map; lone pixels removed, the rest grown."""
    z, alpha, depth = (x[2::4, 2::4] for x in (z, alpha, depth))
    m = ((alpha > .95) & (depth > 0) & (z / alpha.clamp(min=1e-6) - depth > .1 * depth.clamp(min=1) ** 2)).float()[None, None]
    m = -F.max_pool2d(-m, 3, 1, 1); m = F.max_pool2d(m, 9, 1, 4)
    return F.interpolate(m, scale_factor=4)[0, 0].cpu().numpy() > 0


for i in range(len(d)):
    rgb, dep = d[i]
    use = d.valid & ~(d.people(max(0, i - a.mask_delay)) if a.mask_delay >= 0 else np.zeros_like(d.valid)) if people else d.valid
    if people and a.detector:
        use = d.valid; k = (i // a.detector - 1) * a.detector               # newest frame with an answer
        if k >= 0:
            mask = d.people(k)
            if a.carry:
                if i % a.detector == 0: front.forget(k, mask)
                last = est[-1] @ (np.linalg.inv(est[-2]) @ est[-1])          # where the camera should be now
                mask = carry_mask(mask, d[k][1], d.K, np.linalg.inv(last) @ est[k])
            use = use & ~mask
    if moving is not None: use = use & ~moving
    t = time.perf_counter(); O = np.eye(4)
    if a.init == "klt":
        flow = front.step(cv2.cvtColor((rgb * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY), dep, use); O = np.linalg.inv(front.w2c)
    tk.append(time.perf_counter() - t); t = time.perf_counter()
    if i == 0:
        pose = np.eye(4)
    else:
        step = np.linalg.inv(O0) @ O if a.init == "klt" else (np.linalg.inv(est[-2]) @ est[-1] if i > 1 else np.eye(4))
        guess = est[-1] @ step
        with torch.no_grad():
            newest, s.map = s.map, cur
            im, z, al = s.render(torch.tensor(np.linalg.inv(guess), dtype=torch.float32, device="cuda")); s.map = newest
            seen = torch.as_tensor(dep, device="cuda"); hole = (seen == 0) & (al > .95)
            if a.fill: seen = torch.where(hole, -z / al.clamp(min=1e-6), seen)
            T, share = align(Model(im, z, al, K, native=a.native), torch.as_tensor(rgb, device="cuda"), seen, torch.as_tensor(use, device="cuda"),
                             **(dict(prior={"pose": (.005, .003), "turn": (.015, .004), "": (.03, .03)}[flow], n_eff=a.n_eff) if a.n_eff else {}), native=a.native)
            if a.geo_mask: moving = in_front(z, al, torch.as_tensor(dep, device="cuda"))
        shares.append(share); log.append((i, share, front.inliers, (dep == 0).mean(), hole.float().mean().item()))
        fine = share > .3 and np.linalg.norm(T[:3, 3]) < .10 and np.trace(T[:3, :3]) > 1 + 2 * np.cos(np.radians(10))
        rejected += not fine; pose = guess @ T if fine else guess
        U, _, Vt = np.linalg.svd(pose[:3, :3]); pose[:3, :3] = U @ Vt      # keep it a rotation after many products
    est.append(pose); O0 = O; sync(); tg.append(time.perf_counter() - t)
    if i % a.every == 0:
        t = time.perf_counter()
        cur = s.map if s.map is not None else None
        back.process(rgb, dep, d.people(i) if people else None, pose); sync(); tb.append(time.perf_counter() - t)
        if cur is None: cur = s.map
est = np.array(est); rel = lambda T: np.linalg.inv(T[:-1]) @ T[1:]
jumps = int((np.linalg.norm((np.linalg.inv(rel(d.gt)) @ rel(est))[:, :3, 3], axis=1) > .03).sum()); ate, err = ate_rmse(est, d.gt); ms = lambda x: 1000 * np.array(x[5:])
r = dict(jumps=jumps, ate_cm=100 * ate, max_cm=100 * err.max(), klt_ms=ms(tk).mean(), align_ms=ms(tg).mean(), align_ms_p95=np.percentile(ms(tg), 95), map_ms=ms(tb).mean(),
         map_ms_p95=np.percentile(ms(tb), 95), budget_ms=1000 * a.every / 30, rejected=int(rejected), gaussians=len(s.map["xyz"]), args=vars(a))
print(f"RESULT {a.tag:12s} {d.root.name:23s} s{a.seed} ATE {100 * ate:6.2f} max {100 * err.max():6.1f} cm | flow {r['klt_ms']:.0f} + align {r['align_ms']:.0f} ms (p95 {r['align_ms_p95']:.0f}) | map {r['map_ms']:.0f} ms, p95 {r['map_ms_p95']:.0f}, budget {r['budget_ms']:.0f} | rejected {rejected} | jumps {jumps}", flush=True)
o = Path(f"results/realtime/{a.tag}_{d.root.name}_s{a.seed}"); o.mkdir(parents=True, exist_ok=True)
(o / "metrics.json").write_text(json.dumps(r, indent=1)); np.savez(o / "trajectory.npz", est=est, gt=d.gt, log=np.array(log))
