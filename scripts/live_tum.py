"""Play a recording at its true speed into the parallel system, as a camera would; measure delay, drops and accuracy.

Images arrive on the clock of the recording. When tracking is still busy, only the newest waiting image is kept.
--rate 0 feeds every image as soon as the last is done (no drops), to separate speed from accuracy.
"""
import argparse, json, threading, time
from pathlib import Path
import cv2, numpy as np, torch
from gslam.data import TUM
from gslam.live import LiveSLAM
from gslam.metrics import ate_rmse

p = argparse.ArgumentParser(); p.add_argument("seq"); p.add_argument("--rate", type=float, default=1.); p.add_argument("--every", type=int, default=10)
p.add_argument("--map-iters", type=int, default=15); p.add_argument("--seed", type=int, default=0); p.add_argument("--tag", required=True)
p.add_argument("--alone", choices=["", "map", "people", "both"], default="", help="switch background work off, to see what it costs the tracker")
p.add_argument("--frames", type=int, default=0); p.add_argument("--blackout", default="", help="camera covered: first:length,first:length")
p.add_argument("--drop", type=float, default=0, help="share of images lost at random on the way"); p.add_argument("--no-sections", action="store_true"); p.add_argument("--no-relocalise", action="store_true"); p.add_argument("--recheck", action="store_true"); p.add_argument("--turn", action="store_true"); p.add_argument("--doubt", type=float, nargs=2, default=(.75, .9), help="share of the image explained by the map: below the first the optical flow alone counts, above the second the map; 0 0: always the map"); p.add_argument("--far", type=float, default=9.); p.add_argument("--no-loops", action="store_true"); p.add_argument("--quick", choices=["no", "only", "both"], default="only", help="mask of a small network for every image; both: together with the last large-network mask"); p.add_argument("--masks-on-time", action="store_true", help="tracking gets the precomputed mask of the same image: shows what late masks cost")
p.add_argument("--save", action="store_true", help="keep the map in the output folder"); p.add_argument("--load", default="", help="output folder of an earlier run to continue from"); a = p.parse_args()
cv2.setNumThreads(4); torch.set_num_threads(2); d = TUM(a.seq); n = min(a.frames or len(d), len(d)); people = "walking" in a.seq
import concurrent.futures as cf; data = list(cf.ThreadPoolExecutor(6).map(d.compact, range(n))); full = lambda i: (data[i][0].astype(np.float32) / 255, data[i][1].astype(np.float32) / 5000); find = quick = None; ready = [d.people(i) for i in range(n)] if a.masks_on_time else None                       # in memory first: the disk is not what we measure
dark = [tuple(map(int, x.split(":"))) for x in a.blackout.split(",") if x]
for f, m in dark:
    for i in range(f, min(f + m, n)): data[i] = tuple(np.zeros_like(x) for x in data[i])
lose = np.random.default_rng(a.seed).random(n) < a.drop
if people:
    from gslam.people import PeopleDetector, QuickPeople
    find = PeopleDetector(); quick = QuickPeople() if a.quick != "no" else None
warm = LiveSLAM(d.K, d.valid, find, seed=a.seed, quick_people=quick); warm.start(*full(0)); [warm.track(*full(k)) for k in range(1, 25)]; warm.close(); del warm   # compile kernels, fill caches
s = LiveSLAM(d.K, d.valid, find, a.every, a.map_iters, seed=a.seed, relocalise=not a.no_relocalise, recheck=a.recheck, new_after=0 if a.no_sections else 30, close_loops=not a.no_loops, far=a.far, doubt=tuple(a.doubt) if a.doubt[1] else None, turn=a.turn, quick_people=quick, carry=a.quick != "only")
if a.load:
    from gslam.store import load
    load(Path(a.load) / "map.npz", s)
r0 = s.start(*full(0), d.times[0])
if a.alone in ("map", "both"): s.back.process = lambda *x: time.sleep(.2)      # the map stays as it is
if a.alone in ("people", "both") and find: fixed = s.mask; s.find_people = lambda x: (time.sleep(.13), fixed)[1]
est, idx, log, lost, sec = [r0.pose], [0], [], [r0.lost], [r0.section]
new, slot, over = threading.Condition(), [None], [False]


def camera():
    t0 = time.perf_counter()
    for i in range(1, n):
        x = full(i); wait = t0 + (d.times[i] - d.times[0]) / a.rate - time.perf_counter()
        if wait > 0: time.sleep(wait)
        if lose[i]: continue
        with new: slot[0] = i, time.perf_counter(), x; new.notify()
    with new: over[0] = True; new.notify()


if a.rate:
    threading.Thread(target=camera, daemon=True).start()
i = 0
while True:
    if a.rate:
        with new:
            while slot[0] is None and not over[0]: new.wait()
            if slot[0] is None: break
            (i, came, image), slot[0] = slot[0], None
    else:
        i += 1; came = time.perf_counter()
        if i == n: break
        image = full(i)
    if a.masks_on_time and people:
        with s.wake: s.mask, s.mask_frame = ready[i], i
    t = time.perf_counter(); r = s.track(*image, d.times[i]); done = time.perf_counter()
    est.append(r.pose); idx.append(i); lost.append(r.lost); sec.append(r.section); log.append((i, 1000 * (done - t), 1000 * (done - came), r.share, r.flow == "pose"))
s.close(); est, gt, L = np.array(est), d.gt[idx], np.array(log); rel = lambda T: np.linalg.inv(T[:-1]) @ T[1:]
ate, err = ate_rmse(est, gt); dt = np.diff(d.times[:n]); m = lambda x: float(np.mean(x)) if len(x) else 0.; q = lambda x: float(np.percentile(x, 95)) if len(x) else 0.
out = dict(ate_cm=100 * ate, max_cm=100 * err.max(), frames=n, scored=int(np.isfinite(gt[:, 0, 3]).sum()), keyframes=len(s.back.s.keyframes), gpu_gb=torch.cuda.max_memory_allocated() / 1e9, dropped=n - len(idx), track_ms=m(L[:, 1]), track_p95=q(L[:, 1]), delay_ms=m(L[:, 2]), delay_p95=q(L[:, 2]), delay_max=float(L[:, 2].max()),
           map_ms=m(s.map_ms), map_p95=q(s.map_ms), maps=len(s.map_ms), people_ms=m(s.people_ms), mask_lag=m(s.mask_lag), camera_hz=float(1 / np.median(dt)), gaussians=len(s.snapshot["xyz"]), args=vars(a), gpu=torch.cuda.get_device_name())
print(f"RESULT {a.tag:8s} {d.root.name:23s} s{a.seed} ATE {out['ate_cm']:6.2f} cm | track {out['track_ms']:.0f} (p95 {out['track_p95']:.0f}) delay {out['delay_ms']:.0f} (p95 {out['delay_p95']:.0f}, max {out['delay_max']:.0f}) ms | dropped {out['dropped']}/{n} | map {out['map_ms']:.0f} ms x{out['maps']} | people {out['people_ms']:.0f} ms, mask {out['mask_lag']:.1f} frames old", flush=True)
print(f"  {out['scored']} of {len(idx)} images have a true pose; {out['keyframes']} keyframes, {out['gaussians'] / 1e6:.2f} M Gaussians, GPU memory {out['gpu_gb']:.1f} GB", flush=True)
print("  steps, ms: " + "  ".join(f"{k} {x:.1f}" for k, x in zip(("mask", "flow", "draw", "prepare", "align", "in front"), np.mean(s.parts, 0))), flush=True)
if s.fixed or s.look_ms: print(f"  drift corrected {[(k, round(100 * x, 1)) for k, x in s.fixed]} cm; looking up {m(s.look_ms):.0f} ms", flush=True)
if s.loop_ms: print(f"  loops: {len(s.sections[0].loops.links)} links, { {k: round(m(v)) for k, v in s.sections[0].loops.ms.items()} } ms, computed {len(s.loop_ms)}x in {m(s.loop_ms):.0f} ms (max {max(s.loop_ms):.0f}), corrections (frame, links, cm) {s.bends}", flush=True)
missing = np.array(lost); lost, idx, extra = missing | (np.array(sec) > 0), np.array(idx), {}     # a pose in a separate section is no use yet
if len(s.sections) > 1: print(f"  sections {len(s.sections)}, joined (frame, from, into): {s.joins}, images in separate sections at the time {int((np.array(sec) > 0).sum())}, still separate at the end {sum(x > 0 for x in s.sec_of)}, sightings {s.sightings[:12]}", flush=True)
if dark or a.load:                                                   # is it back at the right place? align on what came before only
    if a.load: f = np.load(Path(a.load) / "trajectory.npz"); A, B, after = f["est"], f["gt"], np.ones(len(idx), bool)
    else: A, B, after = est[idx < dark[0][0]], gt[idx < dark[0][0]], idx >= sum(dark[-1])
    from gslam.metrics import align
    R, t = align(A[:, :3, 3], B[:, :3, 3]); e = np.linalg.norm(est[:, :3, 3] @ R.T + t - gt[:, :3, 3], axis=1); e = e[after & ~lost]
    back = [next((int(i - f - m) for i, x in zip(idx, lost) if i >= f + m and not x), None) for f, m in (dark or [(0, 0)])]
    extra = dict(after_cm=100 * float(np.sqrt((e ** 2).mean())) if len(e) else None, after_max=100 * float(e.max()) if len(e) else None, frames_to_recover=back, lost=int(lost.sum()), found=s.found, share_after=float((after & ~lost).sum() / after.sum()))
    P, ok = np.array(s.poses[-len(idx):]), after & ~missing & (np.array(s.sec_of[-len(idx):]) == 0)      # the path as known at the end, joined sections included
    e2 = np.linalg.norm(P[:, :3, 3] @ R.T + t - gt[:, :3, 3], axis=1)[ok]
    extra |= dict(end_cm=100 * float(np.sqrt((e2 ** 2).mean())) if len(e2) else None, end_share=float(ok.sum() / after.sum()), end_ate_cm=100 * ate_rmse(P[(np.array(s.sec_of[-len(idx):]) == 0) & ~missing], gt[(np.array(s.sec_of[-len(idx):]) == 0) & ~missing])[0], sections=len(s.sections), joins=len(s.joins))
    print("RECOVER " + " ".join(f"{k}={v:.2f}" if isinstance(v, float) else f"{k}={v}" for k, v in extra.items()), flush=True)
elif lost.any():
    extra = dict(lost=int(lost.sum()), tracked_ate_cm=100 * ate_rmse(est[~lost], gt[~lost])[0])
    print(f"  without lost frames ATE {extra['tracked_ate_cm']:.2f} cm"); print(f"  lost in {lost.sum()} frames: {idx[lost][:20]}, found {s.found[:10]}", flush=True)
out |= extra; F = np.array(s.poses[-len(idx):]); home = ~missing & (np.array(s.sec_of[-len(idx):]) == 0); out["final_ate_cm"] = 100 * ate_rmse(F[home], gt[home])[0]; out["bends"] = len(s.bends)
print(f"FINAL path as known at the end: {out['final_ate_cm']:.2f} cm over {home.mean():.2f} of the images, {len(s.bends)} corrections", flush=True)
o = Path(f"results/live/{a.tag}_{d.root.name}_s{a.seed}"); o.mkdir(parents=True, exist_ok=True); (o / "metrics.json").write_text(json.dumps(out, indent=1)); np.savez(o / "trajectory.npz", lost=lost, final=np.array(s.poses[-len(idx):]), section=np.array(s.sec_of[-len(idx):]), missing=missing, est=est, gt=gt, frames=idx, log=L)
import pickle; pickle.dump(s.trace, open(o / "trace.pkl", "wb")); L0 = s.sections[0].loops; pickle.dump(dict(nodes={w: s.places.poses[n] for w, n in L0.nodes.items()}, chain=L0.chain, links=L0.links), open(o / "loops.pkl", "wb"))
if a.save:
    from gslam.store import save
    t = time.perf_counter(); save(o / "map.npz", s); print(f"  map saved in {time.perf_counter() - t:.1f} s, {(o / 'map.npz').stat().st_size / 1e6:.0f} MB, {len(s.snapshot['xyz'])} Gaussians, {len(s.places.points)} places")
