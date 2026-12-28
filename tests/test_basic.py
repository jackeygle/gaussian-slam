from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from gslam.data import TUM, nearest
from gslam.metrics import ate_rmse

ROOT = Path(__file__).resolve().parents[1]


def test_nearest():
    i, e = nearest(np.array([0., .9, 2.6, 9.]), np.array([0., 1., 2., 3.]))
    assert i.tolist() == [0, 1, 3, 3] and np.allclose(e, [0, .1, .4, 6])


def test_ate_ignores_rigid_motion_only():
    rng = np.random.default_rng(0)
    gt = np.tile(np.eye(4), (50, 1, 1)); gt[:, :3, 3] = rng.normal(size=(50, 3))
    T = np.eye(4); T[:3, :3] = Rotation.random(random_state=0).as_matrix(); T[:3, 3] = [1, 2, 3]
    assert ate_rmse(T @ gt, gt)[0] < 1e-9
    scaled = gt.copy(); scaled[:, :3, 3] *= 1.1
    assert ate_rmse(scaled, gt)[0] > .05


def test_ground_truth_reprojects_depth():
    """Warping depth between frames with GT poses must agree: checks K, pose convention, timing."""
    d = TUM(ROOT / "data/tum/fr1_desk")
    _, a = d[0]; _, b = d[8]
    v, u = np.nonzero(a); z = a[v, u]
    cam = (np.linalg.inv(d.K) @ np.stack([u, v, np.ones_like(u)])) * z
    w2c = np.linalg.inv(d.gt[8]) @ d.gt[0]
    q = w2c[:3, :3] @ cam + w2c[:3, 3:]; uv = (d.K @ q); uv = np.round(uv[:2] / uv[2]).astype(int)
    ok = (uv[0] >= 0) & (uv[0] < 640) & (uv[1] >= 0) & (uv[1] < 480); ok[ok] &= b[uv[1, ok], uv[0, ok]] > 0
    err = np.median(np.abs(q[2, ok] - b[uv[1, ok], uv[0, ok]]))
    static = np.median(np.abs(a - b)[(a > 0) & (b > 0)])
    print("warped", err, "unwarped", static)
    assert ok.mean() > .4 and err < .03 and err < static


def test_relocalisation_recovers_known_pose():
    from gslam.odometry import FeatureOdometry
    d = TUM(ROOT / "data/tum/fr1_desk")
    o, G = FeatureOdometry(d.K), np.linalg.inv(d.gt) @ d.gt[0]
    for i in (0, 60, 120):
        o.estimate(*d[i], d.valid); o.inliers = 0; o.commit(G[i])
    o.estimate(*d[8], d.valid)                      # latest reference is frame 120, the right one is frame 0
    w = o.relocalise()
    assert np.linalg.norm(np.linalg.inv(w)[:3, 3] - np.linalg.inv(G[8])[:3, 3]) < .04


def test_pose_graph_recovers_drift_despite_a_wrong_edge():
    import numpy as np
    from scipy.spatial.transform import Rotation as Rot
    from gslam.posegraph import optimise
    rng = np.random.default_rng(0); n = 40; a = np.linspace(0, 2 * np.pi, n)
    gt = np.tile(np.eye(4), (n, 1, 1)); gt[:, :3, 3] = np.c_[np.cos(a), np.sin(a), 0 * a]
    gt[:, :3, :3] = Rot.from_euler("z", a[:, None]).as_matrix()
    drift = gt.copy(); drift[:, 0, 3] += np.linspace(0, .3, n)
    rel = lambda P, i, j: np.linalg.inv(P[j]) @ P[i]
    E = [(i, j, rel(gt, i, j), .01) for i in range(n) for j in range(i + 1, n) if j - i <= 2 or j - i > n - 4]
    bad = rel(gt, 5, 25); bad[0, 3] += 1.0; E.append((5, 25, bad, .01))
    X, ok = optimise(drift, E)
    assert np.abs(X[:, :3, 3] - gt[:, :3, 3]).max() < 1e-3
    assert not ok[-1] and ok[:-1].all()
