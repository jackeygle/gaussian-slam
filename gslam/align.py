"""Frame-to-model alignment: draw the map once, then solve the pose by Gauss-Newton.

Every camera pixel with depth is moved into the drawn view, where it should lie on the
drawn surface (point-to-plane) and have the drawn brightness. Pixels far from the surface,
such as a person now standing in front of it, are left out. A negative depth marks a pixel
the sensor could not measure, with the map's depth put in: only its brightness is compared.
"""
import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial.transform import Rotation

GRAY = torch.tensor([.299, .587, .114])


def small_motion(x):
    """4x4 rigid motion for a twist (translation, rotation), numpy."""
    M = np.eye(4); M[:3, :3] = Rotation.from_rotvec(x[3:]).as_matrix(); M[:3, 3] = x[:3]
    return M


def se3_exp(x):
    """4x4 matrix of a small twist (translation, rotation)."""
    M = torch.zeros(4, 4, dtype=x.dtype, device=x.device)
    M[0, 1], M[0, 2], M[1, 0], M[1, 2], M[2, 0], M[2, 1] = -x[5], x[4], x[5], -x[3], -x[4], x[3]
    M[:3, 3] = x[:3]
    return torch.linalg.matrix_exp(M)


def shrink(im, k):
    return F.avg_pool2d(im[None], k)[0] if k > 1 else im


class Model:
    """A drawn view prepared for alignment: vertices, normals, brightness and its gradient per level."""

    def __init__(self, rgb, depth, alpha, K, strides=(8, 4, 2, 1), native=False):
        self.levels, self.fxy = [], [float(K[i, j]) for i, j in ((0, 0), (1, 1), (0, 2), (1, 2))]
        if native:
            from .native import core
            rgb = rgb.contiguous(); self.levels = [(s, None, core.drawn(rgb, depth.contiguous(), alpha.contiguous(), self.fxy, s)) for s in strides]
            return
        gray = (rgb @ GRAY.to(rgb.device))[None]
        depth = depth / alpha.clamp(min=1e-6)
        for s in strides:
            k = K.clone(); k[:2] /= s; k[:2, 2] -= .5 * (1 - 1 / s)   # pixel centres of averaged blocks
            z = depth[s // 2::s, s // 2::s]; a = alpha[s // 2::s, s // 2::s]; g = shrink(gray, s)[0]
            h, w = z.shape
            v, u = torch.meshgrid(torch.arange(h, device=z.device), torch.arange(w, device=z.device), indexing="ij")
            V = torch.stack([(u - k[0, 2]) / k[0, 0] * z, (v - k[1, 2]) / k[1, 1] * z, z])
            du, dv = torch.zeros_like(V), torch.zeros_like(V)
            du[:, :, 1:-1] = V[:, :, 2:] - V[:, :, :-2]; dv[:, 1:-1] = V[:, 2:] - V[:, :-2]
            n = torch.cross(du, dv, dim=0); size = n.norm(dim=0)
            edge = torch.maximum(du[2].abs(), dv[2].abs()) > .1 * z
            ok = (a > .95) & (size > 0) & ~edge; ok[[0, -1]] = False; ok[:, [0, -1]] = False
            gx, gy = torch.zeros_like(g), torch.zeros_like(g)
            gx[:, 1:-1] = (g[:, 2:] - g[:, :-2]) / 2; gy[1:-1] = (g[2:] - g[:-2]) / 2
            self.levels.append((s, k, torch.cat([V, n / size.clamp(min=1e-12), g[None], gx[None], gy[None], ok.float()[None]])))


def align(model, rgb, depth, use, iters=(10, 8, 6, 4), sigma_i=(.05, .05, .02, .005), sigma_z=.015, max_gap=.10, prior=None, n_eff=300, native=False):
    """(T, inlier share): T maps camera points into the drawn view's camera.

    Depth pulls the pose in from far away but is biased by sensor error; brightness is sharper
    but only works from close by. So brightness counts more from level to level.

    prior: (metres, radians) by which the start pose may be wrong. Neighbouring pixels share
    their errors, so all pixels together only count as n_eff independent measurements.
    native: run the same steps in C++/CUDA (gslam/csrc).
    """
    if native:
        from .native import core
        T, share, p = np.eye(4), 0., [0.] * 6 if prior is None else np.repeat(1 / np.square(prior), 3).tolist()
        for (s, _, M), n, sig in zip(model.levels, iters, sigma_i):
            fx, fy, cx, cy = model.fxy; c = .5 * (1 - 1 / s)
            T, share, fine = core.level(M, core.seen(rgb, depth, use, model.fxy, s), T.reshape(-1).tolist(), [fx / s, fy / s, cx / s - c, cy / s - c], n, sig, sigma_z, max_gap, p, n_eff)
            T = np.array(T).reshape(4, 4)
            if not fine:
                return T, 0.
        return T, share
    dev = depth.device; T = np.eye(4); gray = (rgb @ GRAY.to(dev))[None]; share = 0.
    for (s, k, M), n, sig in zip(model.levels, iters, sigma_i):
        z = depth[s // 2::s, s // 2::s].reshape(-1); lent = z < 0; z = z.abs(); m = (z > .1) & (z < 6) & use[s // 2::s, s // 2::s].reshape(-1)
        h, w = M.shape[1:]; I = shrink(gray, s)[0].reshape(-1); fx, fy, cx, cy = (float(k[i, j]) for i, j in ((0, 0), (1, 1), (0, 2), (1, 2)))
        v, u = torch.meshgrid(torch.arange(h, device=dev), torch.arange(w, device=dev), indexing="ij")
        P = torch.stack([(u.reshape(-1) - cx) / fx * z, (v.reshape(-1) - cy) / fy * z, z])
        far = z.clamp(min=1); weight = 1 / (sigma_z * far ** 2); lit0 = I < .97; near_m, photo_m = M[None, [0, 1, 2, 3, 4, 5, 9]], M[None, 6:9]
        for _ in range(n):
            Tg = torch.tensor(T, dtype=torch.float32, device=dev)
            X, Y, Z = Tg[:3, :3] @ P + Tg[:3, 3:]; q = Z.clamp(min=.05)
            grid = torch.stack([2 * (fx * X / q + cx) / (w - 1) - 1, 2 * (fy * Y / q + cy) / (h - 1) - 1], 1)[None, None]
            Vx, Vy, Vz, a, b, c, ok = F.grid_sample(near_m, grid, mode="nearest", align_corners=True)[0, :, 0]
            Im, gx, gy = F.grid_sample(photo_m, grid, mode="bilinear", align_corners=True)[0, :, 0]
            seen = m & (ok > .5); good = seen & ((Z - Vz).abs() < max_gap * far); lit = good & lit0
            r1 = ((X - Vx) * a + (Y - Vy) * b + (Z - Vz) * c) * weight; w1 = ((good & ~lent) / (1 + r1 * r1)).nan_to_num()
            gain = (I * Im * lit).sum() / (I * I * lit).sum().clamp(min=1e-6)
            r2 = (Im - gain * I) / sig; w2 = (lit / (1 + r2 * r2)).nan_to_num()
            J1 = torch.stack([a, b, c, Y * c - Z * b, Z * a - X * c, X * b - Y * a, r1 / weight]) * weight
            A, B = gx * fx / q, gy * fy / q; C = -(A * X + B * Y) / q
            J2 = torch.stack([A, B, C, Y * C - Z * B, Z * A - X * C, X * B - Y * A, r2 * sig]) / sig
            H = (J1 * w1) @ J1.T + (J2 * w2) @ J2.T                 # 7x7: normal matrix with the right side attached
            out = torch.cat([H.reshape(-1), (good & ~lent).sum()[None], (seen & ~lent).sum()[None], (good & lent).sum()[None]]).double().cpu().numpy()   # the only wait per step
            H, n_good, n_seen = out[:49].reshape(7, 7), out[49], out[50]; share = n_good / max(n_seen, 1); n_good += out[51]
            if n_seen + out[51] < .02 * h * w or n_good < 100 or not np.isfinite(H).all():
                return T, 0.
            D, g = H[:6, :6] + np.diag(1e-4 * np.diag(H)[:6] + 1e-3), H[:6, 6]
            if prior is not None:
                p = np.repeat(1 / np.square(prior), 3); x = np.r_[T[:3, 3], Rotation.from_matrix(T[:3, :3]).as_rotvec()]
                D, g = D * n_eff / n_good + np.diag(p), g * n_eff / n_good + p * x
            d = -np.linalg.solve(D, g); T = small_motion(d) @ T
            if np.abs(d).max() < 2e-5:
                break
    return T, share
