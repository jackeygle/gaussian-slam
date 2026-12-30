"""TUM RGB-D loading: time association, undistortion, ground-truth poses."""
from pathlib import Path
import cv2
import numpy as np
from scipy.spatial.transform import Rotation

# fx, fy, cx, cy, distortion (k1, k2, p1, p2, k3) published with the TUM benchmark.
CALIB = {
    "fr1": (517.3, 516.5, 318.6, 255.3, (0.2624, -0.9531, -0.0054, 0.0026, 1.1633)),
    "fr2": (520.9, 521.0, 325.1, 249.7, (0.2312, -0.7849, -0.0033, -0.0001, 0.9172)),
    "fr3": (535.4, 539.2, 320.1, 247.6, None),
}


def read_list(path):
    rows = [l.split() for l in open(path) if l.strip() and not l.startswith("#")]
    return np.array([float(r[0]) for r in rows]), [r[1:] for r in rows]


def nearest(query, ref):
    """Index of the closest value in sorted `ref` for each query, and its distance."""
    i = np.clip(np.searchsorted(ref, query), 1, len(ref) - 1)
    i -= (query - ref[i - 1]) < (ref[i] - query)
    return i, np.abs(ref[i] - query)


class TUM:
    def __init__(self, root, max_dt=0.02, keep_all=None):
        """keep_all: also keep images without a measured pose; their gt is NaN.
        Default: only for the fr2 hall, where the robot leaves the tracked area, and the BundleFusion apartments; elsewhere a few images at the ends are dropped."""
        self.root = Path(root); keep_all = self.root.name.startswith(("fr2", "apt")) if keep_all is None else keep_all
        own = self.root / "calib.txt"                      # fx fy cx cy, depth units per metre
        *k, self.per_metre = map(float, own.read_text().split()) if own.exists() else (*CALIB[self.root.name[:3]][:4], 5000.)
        (fx, fy, cx, cy), dist = k, None if own.exists() else CALIB[self.root.name[:3]][4]
        self.K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], np.float32)
        self.dist = None if dist is None else np.array(dist, np.float32)
        # Pixels that still see the scene after undistortion (the rest is black border).
        self.valid = np.ones((480, 640), bool)
        if self.dist is not None:
            m1, m2 = cv2.initUndistortRectifyMap(self.K, self.dist, None, self.K, (640, 480), cv2.CV_32FC1)
            self.undistort = m1, m2
            self.valid = (m1 >= 0) & (m1 <= 639) & (m2 >= 0) & (m2 <= 479)
        t_rgb, rgb = read_list(self.root / "rgb.txt")
        t_d, depth = read_list(self.root / "depth.txt")
        t_gt, gt = read_list(self.root / "groundtruth.txt")
        i_rgb, e_rgb = nearest(t_d, t_rgb)
        i_gt, e_gt = nearest(t_rgb[i_rgb], t_gt)
        self.frames, seen = [], set()
        for k in range(len(t_d)):
            if e_rgb[k] > max_dt or i_rgb[k] in seen or (e_gt[k] > max_dt and not keep_all):
                continue
            seen.add(i_rgb[k])
            v = np.array(gt[i_gt[k]], float)
            c2w = np.eye(4)
            c2w[:3, :3], c2w[:3, 3] = Rotation.from_quat(v[3:]).as_matrix(), v[:3]
            if e_gt[k] > max_dt: c2w[:] = np.nan
            self.frames.append((t_rgb[i_rgb[k]], rgb[i_rgb[k]][0], depth[k][0], c2w))
        self.gt = np.stack([f[3] for f in self.frames])
        self.times = np.array([f[0] for f in self.frames])

    def people(self, i):
        """Precomputed person mask (scripts/segment_people.py), or None."""
        f = self.root / "people" / Path(self.frames[i][1]).name
        return cv2.imread(str(f), cv2.IMREAD_GRAYSCALE) > 0 if f.exists() else None

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, i):
        """RGB float [0,1] HxWx3 and depth in metres HxW (0 = invalid)."""
        rgb, d = self.compact(i)
        return rgb.astype(np.float32) / 255.0, d.astype(np.float32) / 5000.0

    def compact(self, i):
        """The same as 8-bit colour and 16-bit depth (5000 per metre), for keeping long recordings in memory."""
        _, rgb, depth, _ = self.frames[i]
        im = cv2.cvtColor(cv2.imread(str(self.root / rgb)), cv2.COLOR_BGR2RGB)
        d = cv2.imread(str(self.root / depth), cv2.IMREAD_UNCHANGED)
        if self.per_metre != 5000: d = np.where(d < 13 * self.per_metre, d * (5000 / self.per_metre), 0).astype(np.uint16)
        if self.dist is not None:
            m1, m2 = self.undistort
            im = cv2.remap(im, m1, m2, cv2.INTER_LINEAR)
            d = cv2.remap(d, m1, m2, cv2.INTER_NEAREST)
        d[~self.valid] = 0
        return im, d
