"""Demo: type a phrase, the view flies to the object and lights it up. Writes find.mp4 and find.png."""
import subprocess, sys
from pathlib import Path
import cv2, numpy as np, torch
from scipy.spatial.transform import Rotation, Slerp
from gslam.data import TUM
from gslam.semantics import Encoder, draw, visible_pixels

data, run, queries = TUM(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:]
S = 1.5; W, H = 960, 720
g = {k: v.cuda() for k, v in torch.load(run / "map.pt").items()}
c2w = np.load(run / "trajectory.npz")["est"]
w2c = torch.linalg.inv(torch.tensor(c2w, dtype=torch.float32)).cuda()
K0 = torch.tensor(data.K).cuda(); K = K0.clone(); K[:2] *= S
obj = torch.load(run / "objects.pt"); feat = obj["feat"].cuda(); enc = Encoder()
rgb = g["rgb"].clamp(0, 1); red = torch.tensor([1., .12, .08], device="cuda")
cand = list(range(0, len(c2w), max(1, len(c2w) // 60)))
pixels = {i: visible_pixels(g, w2c[i], K0, 480, 640) for i in cand}


def frame(pose, zoom, aim, member, glow, caption):
    grey = rgb.mean(1, keepdim=True) * .5 + .2
    col = rgb * (1 - .85 * glow) + grey * .85 * glow
    col[member] = rgb[member] * (1 - .8 * glow) + red * .8 * glow
    k = K.clone(); k[:2] *= zoom
    k[0, 2] += aim[0] * (W / 2 - zoom * aim[1])   # bring the object to the image centre
    k[1, 2] += aim[0] * (H / 2 - zoom * aim[2])
    M = torch.linalg.inv(torch.tensor(pose, dtype=torch.float32)).cuda()
    im = np.ascontiguousarray((draw(g, M, k, H, W, rgb=col, bg=1.)[0].detach().clamp(0, 1).cpu().numpy() * 255).astype(np.uint8))
    im[:56] = 255
    cv2.putText(im, caption, (16, 38), cv2.FONT_HERSHEY_SIMPLEX, .95, (20, 20, 20), 2, cv2.LINE_AA)
    return im


def blend(a, b, s):
    p = np.eye(4); p[:3, 3] = (1 - s) * a[:3, 3] + s * b[:3, 3]
    p[:3, :3] = Slerp([0, 1], Rotation.from_matrix(np.stack([a[:3, :3], b[:3, :3]])))(s).as_matrix(); return p


ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", "30", "-i", "-",
                       "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart", str(run / "find.mp4")], stdin=subprocess.PIPE)
ease = lambda x: x * x * (3 - 2 * x)
pose, stills = c2w[0], []
for q in queries:
    o = (feat @ enc.text([q])[0]).argmax().item(); m = obj["member"][o].cuda()
    # Fly to the recorded pose that sees most of the object, away from the image edge.
    def seen(i):
        p = pixels[i][m]; p = p[p >= 0]; u, v = p % 640, p // 640
        return ((u > 60) & (u < 580) & (v > 60) & (v < 420)).sum().item()
    to = c2w[max(cand, key=seen)]
    c = g["xyz"][m].median(0).values.cpu().numpy()
    cam = np.linalg.inv(to) @ np.append(c, 1); d = np.linalg.norm(cam[:3])
    px = (K.cpu().numpy() @ cam[:3])[:2] / cam[2]
    e = (g["xyz"][m] - g["xyz"][m].median(0).values).norm(dim=1).quantile(.9).item()
    zoom = float(np.clip(.22 * W / (K[0, 0].item() * e / d), 1, 2.6))
    print(f"{q!r}: object {o}, {d:.2f} m from the camera, zoom {zoom:.1f}")
    for k in range(125):
        fly, near, glow = ease(min(k / 40, 1)), ease(np.clip((k - 40) / 25, 0, 1) * np.clip((124 - k) / 20, 0, 1)), np.clip((k - 30) / 15, 0, 1) * np.clip((124 - k) / 12, 0, 1)
        s = f'find: "{q[:max(1, k // 1)]}"' + (f"   {d:.2f} m away" if k > 50 else "")
        im = frame(blend(pose, to, fly), 1 + (zoom - 1) * near, (near, px[0], px[1]), m, glow, s)
        ff.stdin.write(im.tobytes())
        if k == 90:
            stills.append(im)
    pose = to
ff.stdin.close(); assert ff.wait() == 0
while len(stills) % 3:
    stills.append(np.full_like(stills[0], 255))
cv2.imwrite(str(run / "find.png"), np.vstack([np.hstack(stills[i:i + 3]) for i in range(0, len(stills), 3)])[::2, ::2, ::-1])
print("FIND OK")
