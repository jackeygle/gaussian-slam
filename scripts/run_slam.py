"""Run SLAM on a TUM sequence; write trajectory, metrics, figures and the map."""
import argparse, json, time
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cv2, numpy as np, torch
from gslam.data import TUM
from gslam.metrics import align, ate_rmse
from gslam.slam import GaussianSLAM, make_w2c

p = argparse.ArgumentParser()
p.add_argument("seq"); p.add_argument("--out", required=True)
p.add_argument("--frames", type=int, default=0, help="0 = all")
p.add_argument("--track-iters", type=int, default=200)
p.add_argument("--map-iters", type=int, default=30)
p.add_argument("--feature-init", action="store_true")
p.add_argument("--weight-depth", choices=["none", "track", "both"], default="none")
p.add_argument("--exposure", action="store_true"); p.add_argument("--reject-outliers", action="store_true")
p.add_argument("--start", type=int, default=0, help="first frame, for short tests")
p.add_argument("--grow-mask", type=int, default=0, help="extra dilation of people masks, pixels")
p.add_argument("--recover", action="store_true", help="detect tracking loss and relocalise")
p.add_argument("--poses", help="npz with camera-to-world matrices `est`: rebuild the map on them, no tracking")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--remove-people", action="store_true")
a = p.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
torch.manual_seed(a.seed); cv2.setRNGSeed(a.seed)
data = TUM(a.seq); data.frames, data.gt, data.times = data.frames[a.start:], data.gt[a.start:], data.times[a.start:]
n = min(a.frames or len(data), len(data))
slam = GaussianSLAM(data.K, data.valid, a.track_iters, a.map_iters, feature_init=a.feature_init, weight_depth=a.weight_depth,
                    exposure=a.exposure, reject_outliers=a.reject_outliers, recover=a.recover, seed=a.seed)
fixed = np.load(a.poses)["est"] if a.poses else None
held = set()              # frames whose pose was only held while lost: neither mapped nor scored
if a.poses:
    held = set(json.loads((Path(a.poses).parent / "metrics.json").read_text())["lost_frames"])
t0 = time.time()
for i in range(n):
    ignore = data.people(i) if a.remove_people else None
    if a.remove_people and ignore is None:
        raise FileNotFoundError("run scripts/segment_people.py first")
    if a.grow_mask and ignore is not None:
        ignore = cv2.dilate(ignore.astype(np.uint8), np.ones((2 * a.grow_mask + 1,) * 2, np.uint8)) > 0
    if i in held:
        slam.poses.append(slam.poses[-1]); slam.gains.append(slam.gains[-1])
        continue
    slam.step(*data[i], ignore, None if fixed is None else fixed[i])
    if i % 10 == 0 or i == n - 1:
        ate = ate_rmse(slam.trajectory(), data.gt[:i + 1])[0] if i > 2 else 0
        print(f"{i + 1}/{n} ATE {100 * ate:.2f} cm  gaussians {len(slam.map['xyz'])}  "
              f"{(time.time() - t0) / (i + 1):.2f} s/frame  mem {torch.cuda.max_memory_allocated() / 2**30:.1f}G", flush=True)
sec = time.time() - t0
est, gt = slam.trajectory(), data.gt[:n]
ate, err = ate_rmse(est, gt)
np.savez(out / "trajectory.npz", est=est, gt=gt, times=data.times[:n])
torch.save({k: v.cpu() for k, v in slam.map.items()}, out / "map.pt")

show = np.linspace(0, n - 1, 4).astype(int)
psnr, derr, fig = [], [], plt.figure(figsize=(16, 8))
for i in range(0, n, 5):
    if i in held:
        continue
    im, dep, _ = slam.render(make_w2c(*slam.poses[i]))
    im = (im * slam.gains[i]).detach().clamp(0, 1).cpu().numpy(); dep = dep.detach().cpu().numpy()
    # Score every variant on the same pixels: static scene with measured depth.
    person = data.people(i)
    rgb, depth = data[i]
    ok = depth > 0 if person is None else (depth > 0) & ~person
    derr.append(np.abs(dep - depth)[ok].mean())
    psnr.append(-10 * np.log10(((im - rgb)[ok] ** 2).mean()))
for c, i in enumerate(show):
    im = (slam.render(make_w2c(*slam.poses[i]))[0] * slam.gains[i]).detach().clamp(0, 1).cpu().numpy()
    for r, (x, name) in enumerate([(data[i][0], "camera"), (im, "rendered map")]):
        ax = fig.add_subplot(2, 4, r * 4 + c + 1); ax.imshow(x); ax.set_title(f"{name}, frame {i}"); ax.axis("off")
fig.tight_layout(); fig.savefig(out / "renders.png", dpi=90)
R, t = align(est[:, :3, 3], gt[:, :3, 3]); e = est[:, :3, 3] @ R.T + t
fig, ax = plt.subplots(figsize=(6, 6))
ax.plot(gt[:, 0, 3], gt[:, 1, 3], "k", label="ground truth"); ax.plot(e[:, 0], e[:, 1], "r", label="estimated")
ax.set_aspect("equal"); ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.legend(); ax.set_title(f"ATE RMSE {100 * ate:.2f} cm")
fig.savefig(out / "trajectory.png", dpi=120)
m = dict(seq=a.seq, frames=n, ate_rmse_cm=100 * ate, ate_max_cm=100 * float(err.max()), psnr_static_depth_pixels=float(np.mean(psnr)), depth_l1_cm=100 * float(np.mean(derr)),
         feature_init_share=float(np.mean([k == "features" for k in slam.init_used])) if slam.init_used else None,
         lost_frames=slam.lost, gaussians=len(slam.map["xyz"]), sec_per_frame=sec / n, gpu=torch.cuda.get_device_name(), args=vars(a))
(out / "metrics.json").write_text(json.dumps(m, indent=1)); print(json.dumps(m, indent=1))
