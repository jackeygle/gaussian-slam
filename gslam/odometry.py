"""Feature-based pose estimate (SIFT + PnP RANSAC) used to initialise tracking."""
import cv2
import numpy as np


class FeatureOdometry:
    """Pose of each frame relative to a recent reference frame with known depth."""

    def __init__(self, K, features=1500, min_inliers=30, new_ref_below=150):
        self.K = np.asarray(K, float)
        self.sift = cv2.SIFT_create(features, contrastThreshold=0.02)
        self.matcher = cv2.BFMatcher(cv2.NORM_L2)
        self.min_inliers, self.new_ref_below = min_inliers, new_ref_below
        self.ref = None       # (3D points in the reference camera, descriptors, reference w2c)
        self.last = None      # features of the frame passed to estimate()
        self.inliers = 0
        self.refs = []        # every reference so far, for relocalisation

    def _features(self, rgb, depth, use):
        gray = cv2.cvtColor((rgb * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
        kp, des = self.sift.detectAndCompute(gray, use.astype(np.uint8) * 255)
        if des is None:
            return np.zeros((0, 2)), np.zeros((0, 128), np.float32), np.zeros(0)
        uv = np.array([k.pt for k in kp])
        i = np.clip(np.round(uv).astype(int), 0, [depth.shape[1] - 1, depth.shape[0] - 1])
        return uv, des, depth[i[:, 1], i[:, 0]]

    def estimate(self, rgb, depth, use):
        """World-to-camera estimate, or None when there are too few reliable matches."""
        self.last = self._features(rgb, depth, use)
        self.inliers = 0
        if self.ref is None:
            return None
        w2c, self.inliers = self._match(self.ref)
        return w2c

    def relocalise(self, min_inliers=50):
        """Match the last frame against every stored reference; best pose or None."""
        w2c, n = max((self._match(r) for r in self.refs), key=lambda x: x[1], default=(None, 0))
        return w2c if n >= min_inliers else None

    def _match(self, ref):
        """(world-to-camera, inlier count) of the last frame relative to `ref`."""
        uv, des, _ = self.last
        pts, rdes, rw2c = ref
        if len(des) < 2 or len(rdes) < 2:
            return None, 0
        good = [m for m, n in (p for p in self.matcher.knnMatch(rdes, des, k=2) if len(p) == 2)
                if m.distance < 0.75 * n.distance]
        if len(good) < self.min_inliers:
            return None, 0
        P = pts[[m.queryIdx for m in good]]; q = uv[[m.trainIdx for m in good]]
        ok, rv, tv, inl = cv2.solvePnPRansac(P, q, self.K, None, iterationsCount=300, reprojectionError=2.0,
                                             confidence=0.999, flags=cv2.SOLVEPNP_EPNP)
        if not ok or inl is None or len(inl) < self.min_inliers:
            return None, 0
        rv, tv = cv2.solvePnPRefineLM(P[inl[:, 0]], q[inl[:, 0]], self.K, None, rv, tv)
        T = np.eye(4); T[:3, :3], T[:3, 3] = cv2.Rodrigues(rv)[0], tv[:, 0]
        return T @ rw2c, len(inl)

    def commit(self, w2c):
        """Tell the odometry the final pose of the last frame; may become the new reference."""
        if self.ref is None or self.inliers < self.new_ref_below:
            uv, des, z = self.last
            k = (z > 0.1) & (z < 5.0)     # depth noise grows quickly with range
            if k.sum() < self.min_inliers:
                return
            pts = np.c_[(uv[k] - self.K[:2, 2]) / self.K[[0, 1], [0, 1]], np.ones(k.sum())] * z[k, None]
            self.ref = (pts, des[k], np.asarray(w2c, float))
            self.refs.append(self.ref)
