"""Split SLAM: a fast tracker on every frame, the Gaussian map correcting it now and then.

The tracker lives in its own drifting world. The map side returns one rigid correction
per keyframe, so the two only exchange a pose and a 4x4 matrix and can run in parallel.
"""
import numpy as np
import torch

from .slam import GaussianSLAM, make_w2c, pose_from_matrix


class MapSide:
    """Refines a keyframe pose on the map, then extends and optimises the map."""

    def __init__(self, K, valid, track_iters=20, map_iters=15, seed=0):
        self.s = GaussianSLAM(K, valid, track_iters, map_iters, kf_every=1, weight_depth="track",
                              exposure=True, reject_outliers=True, seed=seed)

    def process(self, rgb, depth, ignore, guess):
        """guess and result: camera-to-world matrices in the map's world."""
        s = self.s
        rgb, depth = (torch.as_tensor(x, device="cuda") for x in (rgb, depth))
        use = s.valid if ignore is None else s.valid & ~torch.as_tensor(ignore, device="cuda")
        depth = torch.where(use, depth, 0.)
        w2c, gain = torch.tensor(np.linalg.inv(guess), dtype=torch.float32, device="cuda"), torch.ones(3, device="cuda")
        if s.map is None:
            s.H, s.W = depth.shape
            s.map = s.backproject(rgb, depth, w2c, depth > 0)
        else:
            if s.track_iters:                 # 0: trust the given pose
                w2c = make_w2c(*s.refine(pose_from_matrix(w2c.cpu().numpy()), rgb, depth))
            with torch.no_grad():
                im, _, a = s.render(w2c); gain = s.exposure(im, rgb, (a > .99) & (depth > 0))
            s.densify(rgb / gain, depth, w2c)
        view = (rgb, depth, w2c, use, gain)
        s.optimise_map(s.select_keyframes(depth, w2c) + [view], s.map_iters)
        s.keyframes.append(view)
        return np.linalg.inv(w2c.double().cpu().numpy())
