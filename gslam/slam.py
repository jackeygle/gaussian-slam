"""RGB-D Gaussian splatting SLAM (isotropic Gaussians, SplaTAM-style alternation).

Each frame: optimise the camera pose with the map fixed, add Gaussians where the
map does not explain the image, then optimise the map over a window of keyframes.
Ground-truth poses are never read here.
"""
import numpy as np
import torch
import torch.nn.functional as F
from gsplat import rasterization
from scipy.spatial.transform import Rotation

from .odometry import FeatureOdometry

LR = dict(xyz=1e-4, rgb=2.5e-3, opacity=0.05, scale=1e-3)


def depth_confidence(z):
    """Structured-light depth noise grows with range squared, so far pixels count less."""
    return 1 / z.clamp(min=1.0) ** 2


def pose_from_matrix(w2c):
    q = Rotation.from_matrix(w2c[:3, :3]).as_quat()[[3, 0, 1, 2]]
    return tuple(torch.tensor(x, dtype=torch.float32, device="cuda") for x in (q, w2c[:3, 3]))


def motion(a, b):
    """Metres and degrees between two (quat, trans) world-to-camera poses."""
    cos = (((quat_to_R(a[0]) @ quat_to_R(b[0]).T).trace() - 1) / 2).clamp(-1, 1)
    ca, cb = (torch.linalg.inv(make_w2c(*p))[:3, 3] for p in (a, b))
    return (ca - cb).norm().item(), torch.rad2deg(torch.arccos(cos)).item()


def quat_to_R(q):
    w, x, y, z = F.normalize(q, dim=0)
    return torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]).view(3, 3)


def make_w2c(q, t):
    bottom = torch.tensor([[0., 0., 0., 1.]], device=q.device)
    return torch.cat([torch.cat([quat_to_R(q), t[:, None]], 1), bottom])


def ssim(a, b, win=11):
    """Mean SSIM of two HxWx3 images with a uniform window."""
    a, b = a.permute(2, 0, 1)[None], b.permute(2, 0, 1)[None]
    m = lambda x: F.avg_pool2d(x, win, 1)
    ma, mb = m(a), m(b)
    va, vb, cov = m(a * a) - ma ** 2, m(b * b) - mb ** 2, m(a * b) - ma * mb
    return (((2 * ma * mb + 1e-4) * (2 * cov + 9e-4)) / ((ma ** 2 + mb ** 2 + 1e-4) * (va + vb + 9e-4))).mean()


class GaussianSLAM:
    def __init__(self, K, valid, track_iters=200, map_iters=30, kf_every=5, window=20, seed=0, feature_init=False,
                 weight_depth="none", exposure=False, reject_outliers=False, recover=False,
                 max_step=0.10, max_turn=10.0):
        self.K = torch.as_tensor(K, device="cuda")
        self.valid = torch.as_tensor(valid, device="cuda")  # pixels with real colour
        self.track_iters, self.map_iters = track_iters, map_iters
        self.kf_every, self.window = kf_every, window
        self.odometry = FeatureOdometry(K) if feature_init else None
        assert weight_depth in ("none", "track", "both")
        self.weight_track, self.weight_map = weight_depth != "none", weight_depth == "both"
        self.fit_exposure, self.reject_outliers = exposure, reject_outliers
        assert feature_init or not recover, "relocalisation needs the feature odometry"
        self.recover, self.max_step, self.max_turn = recover, max_step, max_turn
        self.lost = []        # frames where tracking was judged lost
        self.gains = []       # per-frame colour gain: camera = gain * map
        self.init_used = []   # which initial guess won, per frame
        self.map, self.keyframes, self.poses = None, [], []  # poses: (quat, trans) world-to-camera
        self.rng, self.now = torch.Generator().manual_seed(seed), 0     # now: frame number given to new Gaussians

    def render(self, w2c, detach=False, scene=None):
        """RGB, depth (alpha-accumulated) and alpha images. scene: draw these Gaussians instead of the current map."""
        g = scene or self.map
        g = {k: v.detach() for k, v in g.items()} if detach else g
        n = len(g["xyz"])
        quat = torch.zeros(n, 4, device="cuda"); quat[:, 0] = 1
        out, alpha, _ = rasterization(
            g["xyz"], quat, g["scale"].exp().expand(-1, 3), g["opacity"].sigmoid(), g["rgb"],
            w2c[None], self.K[None], self.W, self.H, near_plane=0.01, far_plane=100., render_mode="RGB+D")
        return out[0, ..., :3], out[0, ..., 3], alpha[0, ..., 0]

    def backproject(self, rgb, depth, w2c, mask):
        v, u = torch.nonzero(mask, as_tuple=True)
        z = depth[v, u]
        K = self.K
        cam = torch.stack([(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z], 1)
        world = (cam - w2c[:3, 3]) @ w2c[:3, :3]  # R^T (x - t)
        return dict(xyz=world, rgb=rgb[v, u], opacity=torch.zeros_like(z),
                    scale=(z / (0.5 * (K[0, 0] + K[1, 1]))).log()[:, None],
                    born=torch.full((len(z),), self.now, device="cuda"))

    def predict(self):
        """Constant-velocity guess from the previous two poses."""
        if len(self.poses) < 2 or (self.lost and self.lost[-1] >= len(self.poses) - 2):
            return self.poses[-1]
        (q1, t1), (q0, t0) = self.poses[-1], self.poses[-2]
        q0 = q0 if (q0 * q1).sum() > 0 else -q0
        return F.normalize(2 * q1 - q0, dim=0), 2 * t1 - t0

    @torch.no_grad()
    def exposure(self, im, rgb, m):
        """Per-channel gain taking map colour to camera colour (the camera has auto exposure)."""
        m = m & (rgb < 0.98).all(-1)      # saturated pixels say nothing about the gain
        if not self.fit_exposure or m.sum() < 1000:
            return torch.ones(3, device="cuda")
        a, b = im[m], rgb[m]
        return ((a * b).sum(0) / (a * a).sum(0).clamp(min=1e-6)).clamp(0.4, 2.5)

    def track_loss(self, q, t, rgb, depth):
        """Mean photometric + depth error, or None if the map covers no usable pixel."""
        im, d, a = self.render(make_w2c(q, t), detach=True)
        # Only trust pixels the map already covers and the sensor measured.
        m = ((a > 0.99) & (depth > 0)).detach()
        # Mean, not sum: a sum rewards poses that slide off the map and leave fewer pixels.
        if not m.any():
            return None
        im = im * self.exposure(im.detach(), rgb, m)
        if self.reject_outliers:
            # Unmasked moving parts and depth edges: few pixels, metre-sized errors.
            r = (d.detach() - depth).abs() * depth_confidence(depth)
            m = m & (r < 10 * r[m].median())
        e = (d - depth).abs()[m]
        if self.weight_track:
            e = e * depth_confidence(depth[m])
        return e.mean() + 0.5 * (im - rgb).abs()[m].sum(1).mean()

    def initial_pose(self, rgb, depth, use):
        """Constant velocity, or the feature-based pose when that explains the image better."""
        guesses = {"velocity": self.predict()}
        if self.odometry is not None:
            w2c = self.odometry.estimate(rgb.cpu().numpy(), depth.cpu().numpy(), use.cpu().numpy())
            if w2c is not None:
                guesses["features"] = pose_from_matrix(w2c)
        with torch.no_grad():
            cost = {k: self.track_loss(*g, rgb, depth) for k, g in guesses.items()}
        best = min(cost, key=lambda k: float("inf") if cost[k] is None else cost[k].item())
        self.init_used.append(best)
        return guesses[best]

    def track(self, rgb, depth, use):
        return self.refine(self.initial_pose(rgb, depth, use), rgb, depth)

    def refine(self, pose, rgb, depth):
        q, t = (x.clone().requires_grad_() for x in pose)
        opt = torch.optim.Adam([q, t], lr=2e-3)
        best = (float("inf"), None)
        for _ in range(self.track_iters):
            loss = self.track_loss(q, t, rgb, depth)
            if loss is None:
                break
            val = loss.item()
            if val < best[0]:
                best = (val, (q.detach().clone(), t.detach().clone()))
            opt.zero_grad(); loss.backward(); opt.step()
        if best[1] is None and self.recover:
            return self.poses[-1]
        if best[1] is None:
            raise RuntimeError("tracking lost: map covers no valid pixel")
        q, t = best[1]
        return F.normalize(q, dim=0), t

    def plausible(self, pose):
        """A hand-held or robot camera cannot jump: bound the motion since the last frame."""
        if self.lost and self.lost[-1] == len(self.poses) - 1:
            return False              # once lost, only relocalisation may end it
        m, deg = motion(pose, self.poses[-1])
        return m < self.max_step and deg < self.max_turn

    def relocalise(self, rgb, depth):
        """Pose from stored references, refined on the map. Returns (pose, success)."""
        w2c = self.odometry.relocalise()
        if w2c is None:
            return self.poses[-1], False
        guess = pose_from_matrix(w2c)
        refined = self.refine(guess, rgb, depth)
        m, deg = motion(refined, guess)
        # The two estimates are independent enough to check each other.
        return (refined, True) if m < self.max_step and deg < self.max_turn else (guess, True)

    @torch.no_grad()
    def densify(self, rgb, depth, w2c):
        _, d, a = self.render(w2c)
        err = (d - depth).abs()
        valid = depth > 0
        in_front = (depth < d) & (err > 50 * err[valid].median())
        new = self.backproject(rgb, depth, w2c, valid & ((a < 0.5) | in_front))
        self.map = {k: torch.cat([self.map[k], new[k]]) for k in self.map}

    @torch.no_grad()
    def select_keyframes(self, depth, w2c):
        """Keyframes sharing the most view with the current frame, plus the latest one."""
        if len(self.keyframes) <= self.window - 2:
            return list(self.keyframes)
        pts = self.backproject(depth[..., None].expand(-1, -1, 3), depth, w2c, depth > 0)["xyz"]
        pts = pts[torch.randint(len(pts), (1600,), generator=self.rng).to(pts.device)]
        score = []
        for _, _, kw, *_ in self.keyframes[:-1]:
            c = pts @ kw[:3, :3].T + kw[:3, 3]
            uv = c @ self.K.T
            uv = uv[:, :2] / uv[:, 2:].clamp(min=1e-6)
            inside = (c[:, 2] > 0) & (uv > 20).all(1) & (uv[:, 0] < self.W - 20) & (uv[:, 1] < self.H - 20)
            score.append(inside.float().mean().item())
        cand = [i for i, s in enumerate(score) if s > 0]
        pick = [cand[j] for j in torch.randperm(len(cand), generator=self.rng)[:self.window - 2].tolist()]
        return [self.keyframes[i] for i in pick] + [self.keyframes[-1]]

    def optimise_map(self, views, iters):
        self.map = {k: v.detach().requires_grad_(k in LR) for k, v in self.map.items()}
        opt = torch.optim.Adam([dict(params=[self.map[k]], lr=LR[k]) for k in LR], eps=1e-15)
        for _ in range(iters):
            rgb, depth, w2c, use, gain = views[torch.randint(len(views), (1,), generator=self.rng).item()]
            im, d, _ = self.render(w2c)
            m = depth > 0
            im = im * gain
            im = torch.where(use[..., None], im, rgb)  # no gradient from border or ignored pixels
            e = (d - depth).abs()[m]
            if self.weight_map:
                e = e * depth_confidence(depth[m])
            loss = e.mean() + 0.5 * (0.8 * (im - rgb).abs().mean() + 0.2 * (1 - ssim(im, rgb)))
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            keep = self.map["opacity"].sigmoid() > 0.005
            self.map = {k: v.detach()[keep] for k, v in self.map.items()}

    def step(self, rgb, depth, ignore=None, fixed=None):
        """Process one frame (numpy arrays); returns the estimated world-to-camera matrix.

        fixed: known camera-to-world matrix; tracking is skipped and only the map is built.

        ignore: boolean image of pixels on moving objects. They are used neither
        for tracking nor for mapping.
        """
        rgb, depth = (torch.as_tensor(x, device="cuda") for x in (rgb, depth))
        use = self.valid
        if ignore is not None:
            use = use & ~torch.as_tensor(ignore, device="cuda")
            depth = torch.where(use, depth, 0.)
        i = self.now = len(self.poses)
        if i == 0:
            self.H, self.W = depth.shape
            pose = (torch.tensor([1., 0, 0, 0], device="cuda"), torch.zeros(3, device="cuda"))
            w2c = make_w2c(*pose)
            gain = torch.ones(3, device="cuda")
            self.map = self.backproject(rgb, depth, w2c, depth > 0)
        elif fixed is not None:
            pose = pose_from_matrix(np.linalg.inv(fixed))
            w2c = make_w2c(*pose)
            with torch.no_grad():
                im, _, a = self.render(w2c)
                gain = self.exposure(im, rgb, (a > 0.99) & (depth > 0))
            self.densify(rgb / gain, depth, w2c)
        else:
            pose = self.track(rgb, depth, use)
            if self.recover and not self.plausible(pose):
                pose, found = self.relocalise(rgb, depth)
                if not found:
                    # Hold the last pose and leave the map alone until we know where we are.
                    self.lost.append(i)
                    self.poses.append(pose); self.gains.append(self.gains[-1])
                    return make_w2c(*pose)
            w2c = make_w2c(*pose)
            with torch.no_grad():
                im, _, a = self.render(w2c)
                gain = self.exposure(im, rgb, (a > 0.99) & (depth > 0))
            self.densify(rgb / gain, depth, w2c)   # the map keeps the first frame's exposure
        self.poses.append(pose); self.gains.append(gain)
        if self.odometry is not None and fixed is None:
            if i == 0:
                self.odometry.estimate(rgb.cpu().numpy(), depth.cpu().numpy(), use.cpu().numpy())
            self.odometry.commit(w2c.cpu().numpy())
        view = (rgb, depth, w2c, use, gain)
        self.optimise_map(self.select_keyframes(depth, w2c) + [view], self.map_iters)
        if i % self.kf_every == 0:
            self.keyframes.append(view)
        return w2c

    def trajectory(self):
        """Estimated camera-to-world matrices, Nx4x4."""
        return torch.stack([torch.linalg.inv(make_w2c(q, t)) for q, t in self.poses]).cpu().numpy()
