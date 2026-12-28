"""Side-by-side video: camera | map with people | map without people, plus top-view trajectories."""
import subprocess, sys
import cv2, numpy as np, torch
from gslam.data import TUM
from gslam.metrics import align
from gslam.slam import GaussianSLAM
seq, a_dir, b_dir, out = sys.argv[1:5]
d = TUM(seq); W, H, P = 640, 480, 420
def load(p):
    s = GaussianSLAM(d.K, d.valid); s.H, s.W = H, W
    s.map = {k: v.cuda() for k, v in torch.load(f"{p}/map.pt").items()}
    z = np.load(f"{p}/trajectory.npz"); return s, z["est"]
runs = [load(a_dir), load(b_dir)]
gt = d.gt[:, :3, 3]; paths = []
for _, est in runs:
    R, t = align(est[:, :3, 3], gt); paths.append(est[:, :3, 3] @ R.T + t)
ax = np.argsort(-np.ptp(gt, axis=0))[:2]; lo, hi = gt[:, ax].min(0), gt[:, ax].max(0); mid, span = (lo + hi) / 2, (hi - lo).max() * 1.5
def text(im, s, org=(12, 32), c=(20, 20, 20), k=.8): cv2.putText(im, s, org, cv2.FONT_HERSHEY_SIMPLEX, k, c, 2, cv2.LINE_AA)
def plot(path, i, name, col):
    im = np.full((P, W, 3), 255, np.uint8); px = lambda q: ((q[:, ax] - mid) / span * P + [W / 2, P / 2]).astype(np.int32)
    cv2.polylines(im, [px(gt)], False, (200, 200, 200), 2, cv2.LINE_AA)
    cv2.polylines(im, [px(path[:i + 1])], False, col, 2, cv2.LINE_AA); cv2.circle(im, tuple(map(int, px(path[i:i + 1])[0])), 6, col, -1)
    text(im, name); text(im, f"error {100 * np.linalg.norm(path[i] - gt[i]):.1f} cm", (12, P - 16), col); return im
def head(im, s):
    b = np.full((44, W, 3), 255, np.uint8); text(b, s); return np.vstack([b, im])
ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{3 * W}x{44 + H + P}", "-r", "30", "-i", "-",
     "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "21", "-movflags", "+faststart", out], stdin=subprocess.PIPE)
for i in range(len(d)):
    rgb = (d[i][0] * 255).astype(np.uint8); ims = []
    for s, est in runs:
        im = s.render(torch.tensor(np.linalg.inv(est[i]), dtype=torch.float32).cuda(), detach=True)[0]
        ims.append((im.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8))
    note = np.full((P, W, 3), 255, np.uint8); text(note, "Grey: true camera path"); text(note, f"frame {i + 1} / {len(d)}", (12, 72))
    ff.stdin.write(np.vstack([np.hstack([head(rgb, "Camera"), head(ims[0], "Final map, people kept"), head(ims[1], "Final map, people removed")]),
                   np.hstack([note, plot(paths[0], i, "Camera path, people kept", (210, 60, 40)), plot(paths[1], i, "Camera path, people removed", (30, 110, 200))])]).tobytes())
ff.stdin.close(); assert ff.wait() == 0; print("VIDEO OK")
