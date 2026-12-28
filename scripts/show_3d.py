"""Show a finished map as a 3D object, from viewpoints the camera never visited.

Writes novel_views.png, what_is_a_gaussian.png and orbit.mp4 next to the map.
Ground truth is used only to turn the display upright.
"""
import subprocess, sys
from pathlib import Path
import cv2, numpy as np, torch
from gsplat import rasterization
from gslam.metrics import align

out = Path(sys.argv[1]); W, H, F = 960, 720, 800.
g = {k: v.cuda() for k, v in torch.load(out / "map.pt").items()}
z = np.load(out / "trajectory.npz")
R, t = align(z["est"][:, :3, 3], z["gt"][:, :3, 3])
cams = z["est"][:, :3, 3] @ R.T + t
look = z["est"][:, :3, 2] @ R.T                      # viewing directions
xyz = g["xyz"] @ torch.tensor(R.T, dtype=torch.float32).cuda() + torch.tensor(t, dtype=torch.float32).cuda()
quat = torch.zeros(len(xyz), 4).cuda(); quat[:, 0] = 1
K = torch.tensor([[F, 0, W / 2], [0, F, H / 2], [0, 0, 1]]).cuda()

# Aim at what the camera mostly looked at: the typical surface point along its mean view direction.
pts = xyz.cpu().numpy(); mid = np.median(cams, 0); axis = look.mean(0) / np.linalg.norm(look.mean(0))
ray = pts - mid; along = ray @ axis
cone = (along > .3) & (along < 5) & (np.linalg.norm(ray - along[:, None] * axis, axis=1) < .35 * along)
dist = np.median(along[cone]); centre = mid + dist * axis
zoom = max(1.0, dist / 1.3)          # keep the framing similar for near and far scenes
az0 = np.arctan2(*(mid - centre)[[1, 0]])
print("centre", centre, "camera azimuth", np.degrees(az0), "mean look", look.mean(0))


def view(az, el, r):
    r = r * zoom
    eye = centre + r * np.array([np.cos(az) * np.cos(el), np.sin(az) * np.cos(el), np.sin(el)])
    f = (centre - eye) / r; s = np.cross(f, [0, 0, 1]); s /= np.linalg.norm(s)
    M = np.eye(4); M[:3, :3] = np.stack([s, np.cross(f, s), f]); M[:3, 3] = -M[:3, :3] @ eye
    return M


def draw(M, size=1.0, path=False, opaque=False):
    op = torch.ones(len(xyz)).cuda() if opaque else g["opacity"].sigmoid()
    im, alpha, _ = rasterization(xyz, quat, (g["scale"].exp() * size).expand(-1, 3), op, g["rgb"].clamp(0, 1),
                             torch.tensor(M, dtype=torch.float32).cuda()[None], K[None], W, H, near_plane=.05)
    im = im + 1 - alpha                               # white background
    im = np.ascontiguousarray((im[0].clamp(0, 1).detach().cpu().numpy() * 255).astype(np.uint8))
    if path:
        c = cams @ M[:3, :3].T + M[:3, 3]; p = c[:, :2] / c[:, 2:] * F + [W / 2, H / 2]
        for i in range(len(p) - 1):
            if min(c[i, 2], c[i + 1, 2]) > .1:
                cv2.line(im, tuple(map(int, p[i])), tuple(map(int, p[i + 1])), (230, 30, 30), 2, cv2.LINE_AA)
    return im


def label(im, s):
    cv2.rectangle(im, (0, 0), (W, 44), (255, 255, 255), -1)
    cv2.putText(im, s, (12, 31), cv2.FONT_HERSHEY_SIMPLEX, .9, (20, 20, 20), 2, cv2.LINE_AA); return im


save = lambda name, rows: cv2.imwrite(str(out / name), np.vstack([np.hstack(r) for r in rows])[..., ::-1])
d = np.radians
save("novel_views.png", [
    [label(draw(view(az0 + d(a), d(e), r), path=True), s) for a, e, r, s in row] for row in (
        [(0, 35, 2.6, "front (red = camera path)"), (60, 35, 2.6, "60 deg to one side"), (-60, 35, 2.6, "60 deg to the other side")],
        [(0, 80, 3.2, "from above"), (120, 35, 2.6, "120 deg"), (180, 35, 2.6, "from behind")])])
M = view(az0, d(35), 1.6)
save("what_is_a_gaussian.png", [[label(draw(M, .25), "1. centres only"), label(draw(M, .6), "2. blobs at 60% size"),
                                 label(draw(M), "3. full size = the map")]])
cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", "30", "-i", "-",
       "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart", str(out / "orbit.mp4")]
ff = subprocess.Popen(cmd, stdin=subprocess.PIPE)
for i in range(360):                                  # sweep side to side while rising and closing in
    a = 2 * np.pi * i / 360
    ff.stdin.write(draw(view(az0 + d(65) * np.sin(a), d(42 - 14 * np.cos(a)), 2.3 - .5 * np.sin(a / 2))).tobytes())
ff.stdin.close(); assert ff.wait() == 0
print("SHOW OK")
