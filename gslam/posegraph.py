"""Loop closure: pose graph over keyframes with feature-based relative poses.

Tracking only ever compares a frame with the recent map, so small errors add up.
When the camera returns to a place, matching the two views directly gives a
constraint that spans the whole detour. All keyframe poses are then adjusted
together; a robust loss lets the many consistent edges outvote bad ones.
"""
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation as Rot

from .fast_track import _Tracker
from .odometry import FeatureOdometry


def match_edges(data, frames, c2w, K, ignore, max_dist=1.5, max_angle=60.0, neighbours=3, min_inliers=40, pool=None):
    """Relative poses (i, j, T_ij, inliers); T_ij maps points in camera i to camera j."""
    args = [(data, f, K, ignore) for f in frames]
    feats = pool.map(_features, args) if pool else [_features(a) for a in args]
    todo = []
    for a in range(len(frames)):
        for b in range(a + 1, len(frames)):
            A, B = c2w[frames[a]], c2w[frames[b]]
            near = np.linalg.norm(A[:3, 3] - B[:3, 3]) < max_dist and A[:3, 2] @ B[:3, 2] > np.cos(np.radians(max_angle))
            if b - a <= neighbours or (near and (b - a) % 2 == 0):       # every other far pair is plenty
                todo.append((a, b, feats[a], feats[b], K, min_inliers))
    out = pool.map(_edge, todo, chunksize=16) if pool else [_edge(t) for t in todo]
    return [e for e in out if e is not None], len(todo)


def _features(args):
    data, f, K, ignore = args
    rgb, depth = data[f]; use = data.valid.copy()
    if ignore:
        use &= ~data.people(f)
    o = FeatureOdometry(K)
    uv, des, z = o._features(rgb, np.where(use, depth, 0), use)
    ok = (z > .1) & (z < 5)
    pts = np.c_[(uv - o.K[:2, 2]) / o.K[[0, 1], [0, 1]], np.ones(len(uv))] * z[:, None]
    return uv, des, pts, ok


def _edge(args):
    """PnP in both directions; keep the edge only if the two answers agree."""
    a, b, fa, fb, K, min_inliers = args
    T, n = [], []
    for s, d in ((fa, fb), (fb, fa)):
        o = FeatureOdometry(K); o.last = d[0], d[1], None
        w, k = o._match((s[2][s[3]], s[1][s[3]], np.eye(4)))
        if w is None or k < min_inliers:
            return None
        T.append(w); n.append(k)
    gap = T[0] @ T[1]
    if np.linalg.norm(gap[:3, 3]) > .05 or np.degrees(Rot.from_matrix(gap[:3, :3]).magnitude()) > 2:
        return None
    back = np.linalg.inv(T[1]); m = np.eye(4)            # average the two estimates
    m[:3, 3] = (T[0][:3, 3] + back[:3, 3]) / 2
    m[:3, :3] = Rot.from_matrix(np.stack([T[0][:3, :3], back[:3, :3]])).mean().as_matrix()
    return a, b, m, min(n)


def between(K, Pa, uva, Pb, uvb, ia, ib, ja, jb, min_inliers=40, loose=1.):
    """4x4 taking points of camera a to camera b from matches ia-ib (solved with a's depth) and ja-jb (with b's).

    P: points in their own camera; uv: their pixels. None unless both directions agree (within 5 cm and 2 degrees, times loose).
    """
    t = _Tracker(K, min_inliers=min_inliers)
    if t.solve(Pa[ia], uvb[ib]) is None: return None
    T = t.w2c
    if t.solve(Pb[jb], uva[ja]) is None: return None
    gap = T @ t.w2c
    return T if np.linalg.norm(gap[:3, 3]) < .05 * loose and np.trace(gap[:3, :3]) > 1 + 2 * np.cos(np.radians(2 * loose)) else None


def between_far(K, Pa, uva, Pb, uvb, ia, ib, ja, jb, min_inliers=25, loose=1.):
    """Like between, for places seen from far away or from another side, where depth noise lets the two directions differ.

    Solves once more with the points of both together. Returns (4x4, how far the two directions were apart in metres) or None.
    """
    t = _Tracker(K, min_inliers=min_inliers); x = t.solve(Pa[ia], uvb[ib]); T = t.w2c.copy()
    if x is None: return None
    y = t.solve(Pb[jb], uva[ja]); gap = T @ t.w2c; apart = float(np.linalg.norm(gap[:3, 3]))
    if y is None or apart > min(.15 * loose, .6) or np.trace(gap[:3, :3]) < 1 + 2 * np.cos(np.radians(min(4 * loose, 12))): return None
    f, c = K[[0, 1], [0, 1]], K[:2, 2]; A, a, B, b = Pa[ia][x], uvb[ib][x], Pb[jb][y], uva[ja][y]
    def off(p):
        R = Rot.from_rotvec(p[:3]).as_matrix(); u, v = A @ R.T + p[3:], (B - p[3:]) @ R
        return np.r_[(u[:, :2] / np.maximum(u[:, 2:], .1) * f + c - a).ravel(), (v[:, :2] / np.maximum(v[:, 2:], .1) * f + c - b).ravel()]
    p = least_squares(off, np.r_[Rot.from_matrix(T[:3, :3]).as_rotvec(), T[:3, 3]], loss="soft_l1", f_scale=1.5, max_nfev=30).x
    T = np.eye(4); T[:3, :3], T[:3, 3] = Rot.from_rotvec(p[:3]).as_matrix(), p[3:]; return T, apart


def tracking_edges(poses, edges, tight=.003, loose=.05):
    """Edges between consecutive keyframes from tracking itself.

    Dense tracking is far more precise than one feature match, except where the
    views shared too few features: there it had nothing to hold on to.
    """
    held = np.zeros(len(poses) - 1, bool)
    for a, b, *_ in edges:
        if b - a <= 3:
            held[a:b] = True
    return [(k, k + 1, np.linalg.inv(poses[k + 1]) @ poses[k], tight if held[k] else loose) for k in range(len(held))]


def optimise(poses, edges, iters=60, rad_per_m=.5):
    """Gauss-Newton with Cauchy weights.

    poses: Nx4x4 camera-to-world; edges: (i, j, T_ij, sigma) or (i, j, T_ij, sigma, robust), sigma being the
    expected translation error in metres (rotation: rad_per_m times that). robust=False: never treated as an outlier.
    """
    X = poses.copy(); I, J = (np.array([e[k] for e in edges]) for k in (0, 1))
    Z = np.stack([e[2] for e in edges]); sig = np.array([e[3] for e in edges], float)[:, None]; w0 = np.ones(len(edges)); N = len(X); hard = np.array([len(e) > 4 and not e[4] for e in edges])

    def boxplus(X, d):
        Y = X.copy(); Y[:, :3, 3] += d[:, :3]; Y[:, :3, :3] = Rot.from_rotvec(d[:, 3:]).as_matrix() @ X[:, :3, :3]; return Y

    def residual(A, B):                                   # A, B: E x 4 x 4 poses of the two ends
        D = Z @ np.linalg.inv(A) @ B                      # identity when the edge is satisfied
        return np.c_[D[:, :3, 3] / sig, Rot.from_matrix(D[:, :3, :3]).as_rotvec() / (sig * rad_per_m)]

    def cost(X):
        r2 = (residual(X[I], X[J]) ** 2).sum(1); return (w0 * np.where(hard, r2, np.log1p(r2))).sum()

    lam, c = 1e-4, cost(X); rows, cols = (np.broadcast_to(x, (len(I), 6, 6)) for x in (np.arange(6)[:, None], np.arange(6)[None]))
    for _ in range(iters):
        A, B = X[I], X[J]; r = residual(A, B); w = w0 / np.where(hard, 1, 1 + (r ** 2).sum(1)); h = 1e-6
        JA, JB = np.zeros((len(r), 6, 6)), np.zeros((len(r), 6, 6))
        for k in range(6):
            d = np.zeros((len(r), 6)); d[:, k] = h
            JA[:, :, k] = (residual(boxplus(A, d), B) - r) / h; JB[:, :, k] = (residual(A, boxplus(B, d)) - r) / h
        g, parts = np.zeros((N, 6)), []                   # sparse: a keyframe is tied to few others
        for P, p in ((JA, I), (JB, J)):
            np.add.at(g, p, np.einsum("e,eki,ek->ei", w, P, r))
            for Q, q in ((JA, I), (JB, J)):
                parts.append((np.einsum("e,eki,ekj->eij", w, P, Q).ravel(), (6 * p[:, None, None] + rows).ravel(), (6 * q[:, None, None] + cols).ravel()))
        v, a, b = (np.concatenate(x) for x in zip(*parts)); H = coo_matrix((v, (a, b)), (6 * N, 6 * N)).tocsc()[6:, 6:]; g = g.reshape(-1)[6:]      # the first pose stays fixed
        while True:
            d = -spsolve(H + lam * diags(H.diagonal() + 1e-9, format="csc"), g)
            Y = boxplus(X, np.r_[np.zeros(6), d].reshape(N, 6)); cy = cost(Y)
            if cy < c or lam > 1e8:
                break
            lam *= 10
        if cy >= c:
            break
        done = (c - cy) < 1e-7 * c
        X, c, lam = Y, cy, lam / 10
        if done:
            break
    r = residual(X[I], X[J])
    return X, (r ** 2).sum(1) < 9


def spread(c2w, frames, new):
    """Carry keyframe corrections to the frames in between by interpolating them."""
    from scipy.spatial.transform import Slerp
    old = c2w[frames]; fix = new @ np.linalg.inv(old)     # world-side correction per keyframe
    n = np.arange(len(c2w)); s = np.clip(n, frames[0], frames[-1])
    R = Slerp(frames, Rot.from_matrix(fix[:, :3, :3]))(s)
    # Interpolate how the camera centre itself moves, not the raw translation (which depends on the origin).
    move = np.stack([np.interp(s, frames, (new[:, k, 3] - old[:, k, 3])) for k in range(3)], 1)
    out = c2w.copy(); out[:, :3, :3] = R.as_matrix() @ c2w[:, :3, :3]; out[:, :3, 3] = c2w[:, :3, 3] + move
    return out
