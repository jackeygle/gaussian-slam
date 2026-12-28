"""Does the tracking objective prefer the true pose? Runs SLAM and compares losses at each frame."""
import sys
from pathlib import Path
import cv2, numpy as np, torch
from scipy.spatial.transform import Rotation
from gslam.data import TUM
from gslam.slam import GaussianSLAM, make_w2c
d = TUM("data/tum/fr3_walking_xyz"); out = Path("results/dev/diag"); out.mkdir(parents=True, exist_ok=True)
s = GaussianSLAM(d.K, d.valid, feature_init=True); G0 = d.gt[0]
def terms(w2c, rgb, dep, lo=0, hi=99):
    im, z, a = s.render(w2c.float(), detach=True); m = (a > .99) & (dep > lo) & (dep < hi)
    return (z - dep).abs()[m].mean().item(), (im - rgb).abs()[m].sum(1).mean().item(), m.float().mean().item(), im, z
for i in range(182):
    rgb, dep = d[i]; ign = d.people(i)
    if i >= 140 and i % 3 == 0:
        r, z = torch.tensor(rgb).cuda(), torch.tensor(np.where(ign, 0, dep)).cuda()
        gt = torch.tensor(np.linalg.inv(np.linalg.inv(G0) @ d.gt[i]), dtype=torch.float32).cuda()
        q, t = s.track(r, z, torch.tensor(~ign).cuda()); s.init_used.pop(); w = make_w2c(q, t)
        err = 100 * (torch.linalg.inv(w)[:3, 3] - torch.linalg.inv(gt)[:3, 3]).norm().item()
        keep = s.predict
        g = (torch.tensor(Rotation.from_matrix(gt[:3, :3].cpu().numpy()).as_quat()[[3, 0, 1, 2]], dtype=torch.float32).cuda(), gt[:3, 3])
        s.predict = lambda: g; odo, s.odometry = s.odometry, None
        w2 = make_w2c(*s.track(r, z, None)); s.init_used.pop(); s.predict, s.odometry = keep, odo
        e2 = 100 * (torch.linalg.inv(w2)[:3, 3] - torch.linalg.inv(gt)[:3, 3]).norm().item()
        A, B, C = terms(w, r, z), terms(gt, r, z), terms(gt, r, z, 0, 4)
        print(f"{i} err {err:5.1f} cm (from GT start: {e2:5.1f}) | tracked depth {A[0]:.3f} rgb {A[1]:.3f} cover {A[2]:.2f} | truth depth {B[0]:.3f} rgb {B[1]:.3f} cover {B[2]:.2f} | truth <4m depth {C[0]:.3f} rgb {C[1]:.3f}", flush=True)
        if i in (155, 164, 176):
            pic = [r, A[3].clamp(0, 1), B[3].clamp(0, 1)] + [(x[..., None].expand(-1, -1, 3) / 8).clamp(0, 1) for x in (z, A[4], B[4])]
            pic = [p.cpu().numpy()[::2, ::2] for p in pic]
            cv2.imwrite(str(out / f"{i}.png"), (np.vstack([np.hstack(pic[:3]), np.hstack(pic[3:])])[..., ::-1] * 255).astype(np.uint8))
    s.step(rgb, dep, ign)
