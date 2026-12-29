"""Real-time camera tracking candidates that never touch the Gaussian map.

Both estimate each frame against a keyframe with measured depth: 3D points come from the
keyframe, 2D points from the current image, the pose from PnP with RANSAC.
"""
import cv2
import numpy as np


class _Tracker:
    def __init__(self, K, min_inliers=20, z_max=5.0):
        self.K, self.min_inliers, self.z_max = np.asarray(K, float), min_inliers, z_max
        self.w2c, self.keyframes, self.inliers = np.eye(4), 0, 0

    def lift(self, uv, depth):
        """World points of pixels with a usable depth, and which pixels those are."""
        i = np.clip(np.round(uv).astype(int), 0, [depth.shape[1] - 1, depth.shape[0] - 1])
        z = depth[i[:, 1], i[:, 0]]; ok = (z > .1) & (z < self.z_max)
        cam = np.c_[(uv - self.K[:2, 2]) / self.K[[0, 1], [0, 1]], np.ones(len(uv))] * z[:, None]
        return (cam - self.w2c[:3, 3]) @ self.w2c[:3, :3], ok

    def solve(self, P, q):
        """Pose from 3D-2D matches; returns the inlier indices or None."""
        self.inliers = 0
        if len(P) < self.min_inliers:
            return None
        P, q = P.astype(np.float64), q.astype(np.float64)
        ok, rv, tv, inl = cv2.solvePnPRansac(P, q, self.K, None, iterationsCount=200, reprojectionError=2.0,
                                             confidence=.999, flags=cv2.SOLVEPNP_EPNP)
        if not ok or inl is None or len(inl) < self.min_inliers:
            return None
        inl = inl[:, 0]; rv, tv = cv2.solvePnPRefineLM(P[inl], q[inl], self.K, None, rv, tv)
        self.w2c = np.eye(4); self.w2c[:3, :3], self.w2c[:3, 3] = cv2.Rodrigues(rv)[0], tv[:, 0]
        self.inliers = len(inl)
        return inl


def turn_between(a, b, K, tol=.004, tries=150, seed=0):
    """Rotation taking viewing rays of pixels a to those of pixels b, and the inliers; needs no depth."""
    ray = lambda p: (lambda r: r / np.linalg.norm(r, axis=1, keepdims=True))(np.c_[(p - K[:2, 2]) / K[[0, 1], [0, 1]], np.ones(len(p))])

    def fit(x, y):                                  # best rotation for one or many sets of ray pairs
        U, _, Vt = np.linalg.svd(np.swapaxes(y, -1, -2) @ x); s = np.ones(U.shape[:-1]); s[..., 2] = np.linalg.det(U @ Vt)
        return (U * s[..., None, :]) @ Vt
    if len(a) < 2:
        return np.eye(3), np.zeros(len(a), bool)
    A, B = ray(a), ray(b); pick = np.random.default_rng(seed).integers(0, len(a), (tries, 3))
    R = fit(A[pick], B[pick]); good = np.linalg.norm(np.einsum("kij,nj->kni", R, A) - B, axis=2) < tol; ok = good[good.sum(1).argmax()]
    for _ in range(2):
        if ok.sum() < 3: break
        Q = fit(A[ok], B[ok]); ok = np.linalg.norm(A @ Q.T - B, axis=1) < tol
    return (Q, ok) if ok.sum() >= 3 else (np.eye(3), ok)


class KLT(_Tracker):
    """Follow corners from frame to frame with optical flow; refill them at keyframes.

    on_depth: look for corners only where depth was measured. far: also follow corners without
    depth; when too few points have depth, those still tell how the camera turned.
    quick_back: the check back to the old image starts at the old place instead of searching for it.
    step() returns "pose", "turn" (camera centre kept) or "" when neither could be found.
    """

    def __init__(self, K, corners=600, refill_below=.6, on_depth=False, far=False, quick_back=False, **kw):
        super().__init__(K, **kw)
        self.quick_back = quick_back
        self.corners, self.refill_below, self.prev = corners, refill_below, None
        self.P, self.uv, self.start = np.zeros((0, 3)), np.zeros((0, 2), np.float32), 0
        self.on_depth, self.follow_far, self.far = on_depth, far, np.zeros((0, 2), np.float32)
        self.ids, self.next_id, self.frame, self.history = np.zeros(0, int), 0, -1, {}   # where each point was lately

    def step(self, gray, depth, use):
        """use: usable pixels, or a function that gives them; it is asked only once the points have been followed."""
        found = "pose"; self.frame += 1
        if self.prev is not None:
            n = len(self.uv); a = np.r_[self.uv, self.far].astype(np.float32).reshape(-1, 1, 2); lk = dict(winSize=(21, 21), maxLevel=3)
            if len(a):
                b, s, _ = cv2.calcOpticalFlowPyrLK(self.prev, gray, a, None, **lk)
                if callable(use): use = use()
                if self.quick_back: c, t, _ = cv2.calcOpticalFlowPyrLK(gray, self.prev, b, a.copy(), winSize=(21, 21), maxLevel=1, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
                else: c, t, _ = cv2.calcOpticalFlowPyrLK(gray, self.prev, b, None, **lk)
                good = (s[:, 0] > 0) & (t[:, 0] > 0) & (np.abs(a - c).max((1, 2)) < 1)
                uv = b[:, 0]; i = np.round(uv).astype(int)
                inside = ((i >= 0) & (i < [gray.shape[1], gray.shape[0]])).all(1); good &= inside
                good[good] &= use[i[good, 1], i[good, 0]]
                a, b, near = a[good, 0], uv[good], good[:n]; self.uv, self.P, self.ids, self.far = uv[:n][near], self.P[near], self.ids[near], uv[n:][good[n:]]
            inl = self.solve(self.P, self.uv); found = "" if inl is None else "pose"
            if not found and self.follow_far and len(a):
                R, ok = turn_between(a.reshape(-1, 2), b.reshape(-1, 2), self.K)
                if ok.sum() >= 30 and ok.mean() > .4:
                    T = np.eye(4); T[:3, :3] = R; self.w2c = T @ self.w2c; found = "turn"
            if found == "pose":
                self.uv, self.P, self.ids = self.uv[inl], self.P[inl], self.ids[inl]
        if callable(use): use = use()
        if self.prev is None or found != "pose" or len(self.uv) < self.refill_below * self.start:
            self.refill(gray, depth, use)
        self.prev = gray; self.history[self.frame] = self.ids, self.uv; self.history.pop(self.frame - 15, None)
        return found

    def forget(self, frame, mask):
        """A person mask for an earlier frame has arrived: drop the points that were on it."""
        if frame in self.history:
            ids, uv = self.history[frame]; i = np.clip(np.round(uv).astype(int), 0, [mask.shape[1] - 1, mask.shape[0] - 1])
            keep = ~np.isin(self.ids, ids[mask[i[:, 1], i[:, 0]]]); self.uv, self.P, self.ids = self.uv[keep], self.P[keep], self.ids[keep]

    def refill(self, gray, depth, use):
        has = (depth > .1) & (depth < self.z_max); m = (use & has if self.on_depth else use).astype(np.uint8) * 255
        if self.on_depth: m = cv2.erode(m, np.ones((5, 5), np.uint8))      # not right at the edge of a hole
        for p in self.uv:
            cv2.circle(m, (int(p[0]), int(p[1])), 8, 0, -1)
        n = self.corners - len(self.uv)
        c = cv2.goodFeaturesToTrack(gray, n, .005, 8, mask=m) if n > 0 else None
        if c is not None:
            P, ok = self.lift(c[:, 0], depth)
            self.uv, self.P = np.r_[self.uv, c[ok, 0]], np.r_[self.P, P[ok]]
            self.ids = np.r_[self.ids, np.arange(ok.sum()) + self.next_id]; self.next_id += ok.sum()
        self.start = len(self.uv); self.keyframes += 1
        if self.follow_far:
            c = cv2.goodFeaturesToTrack(gray, 200, .005, 12, mask=(use & ~has).astype(np.uint8) * 255); self.far = np.zeros((0, 2), np.float32) if c is None else c[:, 0]


class ORB(_Tracker):
    """Match binary features against the last keyframe."""

    def __init__(self, K, features=1500, new_below=120, **kw):
        super().__init__(K, **kw)
        self.orb = cv2.ORB_create(features, fastThreshold=8); self.bf = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.new_below, self.ref = new_below, None

    def step(self, gray, depth, use):
        kp, des = self.orb.detectAndCompute(gray, use.astype(np.uint8) * 255)
        uv = np.array([k.pt for k in kp]).reshape(-1, 2); found = True
        if des is None:
            return False
        if self.ref is not None:
            good = [m for m, n in (p for p in self.bf.knnMatch(self.ref[1], des, k=2) if len(p) == 2) if m.distance < .8 * n.distance]
            found = self.solve(self.ref[0][[m.queryIdx for m in good]], uv[[m.trainIdx for m in good]]) is not None
        if self.ref is None or self.inliers < self.new_below:
            P, ok = self.lift(uv, depth)
            self.ref = P[ok], des[ok]; self.keyframes += 1
        return found


def carry_mask(mask, depth, K, move, step=4, grow=5):
    """Shift an old person mask into the current view. move: 4x4, old camera -> current camera."""
    m, z = mask[step // 2::step, step // 2::step], depth[step // 2::step, step // 2::step]
    v, u = np.nonzero(m)
    if len(v) == 0:
        return np.zeros_like(mask)
    d = z[v, u]; seen = d > 0; d = np.where(seen, d, np.median(d[seen]) if seen.any() else 2.)
    x = np.stack([(u * step + step // 2 - K[0, 2]) / K[0, 0] * d, (v * step + step // 2 - K[1, 2]) / K[1, 1] * d, d])
    x = move[:3, :3] @ x + move[:3, 3:]; ok = x[2] > .1; x = x[:, ok]
    a, b = np.round((K[0, 0] * x[0] / x[2] + K[0, 2]) / step - .5).astype(int), np.round((K[1, 1] * x[1] / x[2] + K[1, 2]) / step - .5).astype(int)
    ok = (a >= 0) & (b >= 0) & (a < m.shape[1]) & (b < m.shape[0]); out = np.zeros(m.shape, np.uint8); out[b[ok], a[ok]] = 1
    out = cv2.dilate(out, np.ones((grow, grow), np.uint8))
    return cv2.resize(out, mask.shape[::-1], interpolation=cv2.INTER_NEAREST) > 0
