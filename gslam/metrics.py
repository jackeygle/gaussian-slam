"""Absolute trajectory error after rigid (no scale) alignment."""
import numpy as np


def align(est, gt):
    """R, t minimising |R est + t - gt| for Nx3 point sets."""
    me, mg = est.mean(0), gt.mean(0)
    U, _, Vt = np.linalg.svd((gt - mg).T @ (est - me))
    R = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
    return R, mg - R @ me


def ate_rmse(est_c2w, gt_c2w):
    """Images without a measured pose (NaN) are left out."""
    e, g = est_c2w[:, :3, 3], gt_c2w[:, :3, 3]; known = np.isfinite(g).all(1); e, g = e[known], g[known]
    R, t = align(e, g)
    err = np.linalg.norm(e @ R.T + t - g, axis=1)
    return float(np.sqrt((err ** 2).mean())), err
