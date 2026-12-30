from pathlib import Path
import time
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


def test_alignment_recovers_a_known_motion():
    """A textured, curved surface seen from two poses; half a corner is hidden by a near object."""
    import torch
    from gslam.align import Model, align, se3_exp
    K = torch.tensor([[525., 0, 320], [0, 525, 240], [0, 0, 1]])
    v, u = torch.meshgrid(torch.arange(480.), torch.arange(640.), indexing="ij")
    ray = torch.stack([(u - 320) / 525, (v - 240) / 525, torch.ones_like(u)], -1)
    surface = lambda x, y: 2 + .3 * torch.sin(2 * x) + .2 * torch.cos(3 * y)
    color = lambda x, y: (.5 + .2 * torch.sin(9 * x) + .2 * torch.cos(11 * y))[..., None].expand(-1, -1, 3)

    def view(T):                                    # T: camera -> world
        d, t = ray @ T[:3, :3].T, T[:3, 3]; z = torch.full(u.shape, 2.)
        for _ in range(60):
            p = t + z[..., None] * d; z = z + .7 * (surface(p[..., 0], p[..., 1]) - p[..., 2])
        p = t + z[..., None] * d; return color(p[..., 0], p[..., 1]), z
    T = se3_exp(torch.tensor([.03, -.02, .025, .01, -.02, .015]))
    rgb0, z0 = view(torch.eye(4)); rgb1, z1 = view(T)
    z1[:240, :200] = .8; rgb1 = rgb1.clone(); rgb1[:240, :200] = .1
    got, share = align(Model(rgb0, z0, torch.ones_like(z0), K), rgb1, z1, torch.ones_like(z1, dtype=torch.bool))
    got = torch.tensor(got, dtype=torch.float32)
    assert (got[:3, 3] - T[:3, 3]).norm() < .002 and (got[:3, :3] - T[:3, :3]).abs().max() < .002 and share < .95
    lent = z1.clone(); lent[:, 200:] = -z0[:, 200:]                 # sensor blind on two thirds: the map lends its depth, colour does the work
    got, _ = align(Model(rgb0, z0, torch.ones_like(z0), K), rgb1, lent, torch.ones_like(z1, dtype=torch.bool))
    assert np.linalg.norm(got[:3, 3] - T[:3, 3].numpy()) < .01 and np.abs(got[:3, :3] - T[:3, :3].numpy()).max() < .005


def test_old_mask_follows_the_camera():
    from gslam.fast_track import carry_mask
    K = np.array([[500., 0, 320], [0, 500, 240], [0, 0, 1]]); m = np.zeros((480, 640), bool); m[200:280, 300:340] = True
    move = np.eye(4); move[0, 3] = .4                        # at 2 m this shifts the picture by 100 pixels
    out = carry_mask(m, np.full((480, 640), 2., np.float32), K, move); v, u = np.nonzero(out)
    assert abs(u.mean() - 419.5) < 3 and abs(v.mean() - 239.5) < 3 and m.sum() <= out.sum() < 2 * m.sum()


def test_points_found_on_a_person_later_are_dropped():
    from gslam.fast_track import KLT
    im = (np.random.default_rng(0).random((60, 80)) * 255).astype(np.uint8); im = np.kron(im, np.ones((8, 8), np.uint8))
    t = KLT(np.array([[500., 0, 320], [0, 500, 240], [0, 0, 1]])); z, use = np.full(im.shape, 2., np.float32), np.ones(im.shape, bool)
    for _ in range(4): t.step(im, z, use)
    left = np.zeros(im.shape, bool); left[:, :320] = True; n = len(t.uv); t.forget(1, left)
    assert 0 < len(t.uv) < n and (t.uv[:, 0] >= 319).all() and len(t.uv) == len(t.P) == len(t.ids)


def test_turn_is_found_without_depth():
    from gslam.fast_track import turn_between
    rng = np.random.default_rng(0); K = np.array([[500., 0, 320], [0, 500, 240], [0, 0, 1]]); a = rng.uniform([0, 0], [640, 480], (200, 2))
    R = Rotation.from_rotvec([.03, -.05, .02]).as_matrix(); x = np.c_[(a - K[:2, 2]) / 500, np.ones(200)] @ R.T; b = x[:, :2] / x[:, 2:] * 500 + K[:2, 2]
    b += rng.normal(0, .3, b.shape); b[:70] += rng.uniform(-60, 60, (70, 2))          # a third moves on its own
    got, ok = turn_between(a, b, K)
    assert np.degrees(np.linalg.norm(Rotation.from_matrix(got @ R.T).as_rotvec())) < .05 and ok[70:].mean() > .95 and ok[:70].mean() < .1


def _live(d, frames, **kw):
    from gslam.live import LiveSLAM
    s = LiveSLAM(d.K, d.valid, None, **kw); s.start(*d[frames[0]]); return s


def test_camera_is_found_again_after_it_was_covered():
    d = TUM(ROOT / "data/tum/fr1_desk"); s = _live(d, [0]); out = []
    for i in range(1, 90):
        x = d[i]; r = s.track(*(tuple(np.zeros_like(y) for y in x) if 50 <= i < 65 else x)); out.append(r); time.sleep(.02)
    s.close(); G = np.linalg.inv(d.gt[0]) @ d.gt
    assert all(r.lost for r in out[49:64]) and not any(r.lost for r in out[:49]) and not out[-1].lost
    assert np.linalg.norm(out[-1].pose[:3, 3] - G[89][:3, 3]) < .05


def test_saved_map_is_continued(tmp_path):
    from gslam.live import LiveSLAM
    from gslam.store import load, save
    d = TUM(ROOT / "data/tum/fr1_desk"); s = _live(d, [0])
    for i in range(1, 60): s.track(*d[i])
    s.close(); save(tmp_path / "m.npz", s); b = LiveSLAM(d.K, d.valid); load(tmp_path / "m.npz", b)
    assert all((b.snapshot[k] == v).all() for k, v in s.snapshot.items() if k != "born") and len(b.places.points) == len(s.places.points)
    b.start(*d[45]); time.sleep(1); r = [b.track(*d[i]) for i in (45, 45)][-1]; b.close(); G = np.linalg.inv(d.gt[0]) @ d.gt
    assert not r.lost and np.linalg.norm(r.pose[:3, 3] - G[45][:3, 3]) < .05


def test_joined_section_lands_on_the_main_map():
    """The same view mapped twice with different origins and brightness must coincide after joining."""
    import torch
    from gslam.live import LiveSLAM
    from gslam.align import small_motion
    d = TUM(ROOT / "data/tum/fr1_desk"); s = LiveSLAM(d.K, d.valid); rgb, z = d[0]; s.start(rgb, z)
    X = small_motion(np.array([1., -2., .5, .3, -.4, .2])); other = s.make(); s._extend(other, 0, rgb * .8, z, None, np.linalg.inv(X)); other.snapshot = other.back.s.map; s.sections[1] = other
    a = s.back.s.map["xyz"].clone(); s._join(1, 0, X, 1.25); m = s.snapshot; s.close(); n = len(a); near = torch.cdist(m["xyz"][n::500], a).min(1).values
    assert len(m["xyz"]) > 1.5 * n and near.median() < .005 and abs(m["rgb"][n:].mean() / m["rgb"][:n].mean() - 1) < .05
    assert (torch.linalg.inv(s.back.s.keyframes[-1][2]) - torch.eye(4, device="cuda")).abs().max() < 1e-4


def test_closed_loop_corrects_path_and_map():
    """Keyframes placed with growing drift; the last one sees what the first one saw. Everything must move together."""
    import threading
    import torch
    from gslam.live import LiveSLAM
    from gslam.align import small_motion
    d = TUM(ROOT / "data/tum/fr1_desk"); G = np.linalg.inv(d.gt[0]) @ d.gt; F = list(range(0, 100, 10)) + [1]            # the last image is taken next to the first
    drift = [small_motion(np.array([.01, 0, 0, 0, .002, 0]) * k) for k in range(len(F))]; P = [X @ G[f] for X, f in zip(drift, F)]; when = [10 * k for k in range(len(F))]
    s = LiveSLAM(d.K, d.valid, close_loops=True); sec = s.here
    for k, f in enumerate(F): s._extend(sec, when[k], *d[f], None, P[k])
    sec.snapshot = sec.back.s.map; s.poses = [P[min(i // 10, len(P) - 1)] for i in range(when[-1] + 1)]; s.sec_of = [0] * len(s.poses)
    sec.loops.chain = [(i, j, T, .012, True) for i, j, T, *_ in sec.loops.chain]            # this path is far worse than tracking normally is
    found = [sec.loops.link(sec.places, w) for w in when]; frames, new = sec.loops.solve(sec.places); err = lambda X: np.linalg.norm(np.array(X)[:, :3, 3] - G[F][:, :3, 3], axis=1)
    assert sum(found) and err(new)[-1] < .05 < .08 < err(P)[-1]
    x0, born = sec.snapshot["xyz"].clone(), sec.snapshot["born"]; t = threading.Thread(target=s._bend, args=(torch.cuda.current_stream(), 0, frames, np.stack(P), new, (np.stack(P), 1, 0.)), daemon=True); t.start()
    while s.swap is None and t.is_alive(): time.sleep(.01)
    s._follow_bend(); t.join(5); assert not t.is_alive() and np.allclose(s.poses[-1], new[-1]) and np.allclose(sec.places.poses[-1], new[-1])
    m = born == when[-1]; X = torch.tensor(new[-1] @ np.linalg.inv(P[-1]), dtype=torch.float32, device="cuda"); assert m.any() and torch.allclose(s.snapshot["xyz"][m], x0[m] @ X[:3, :3].T + X[:3, 3], atol=1e-4)
    assert np.allclose(np.linalg.inv(sec.back.s.keyframes[-1][2].cpu().numpy()), new[-1], atol=1e-4)


def test_far_sightings_must_agree():
    from scipy.spatial.transform import Rotation as Rot
    from gslam.loops import agreeing
    rng = np.random.default_rng(0); I = np.linalg.inv
    def pose(x, turn): T = np.eye(4); T[:3, :3] = Rot.from_rotvec([0, turn, 0]).as_matrix(); T[:3, 3] = x; return T
    drift = pose([2., .1, -1.], .1); seen = []
    for k in range(4):                                     # the camera is back at old places, but believes to be 2 m away
        old, now = pose(rng.normal(size=3), .2 * k), pose(rng.normal(size=3), .2 * k); seen.append((100 + k, k, I(old) @ now, drift @ now, old))
    assert agreeing(seen) == [0, 1, 2, 3] and agreeing(seen[:2]) == []
    wrong = (104, 9, pose([3., 0, 0], 1.), np.eye(4), np.eye(4))
    assert agreeing(seen + [wrong]) == [] and agreeing([wrong] + seen) == [1, 2, 3, 4]


def test_shapes_expose_a_wrong_place():
    import torch
    from gslam.loops import shapes_agree
    K = np.array([[500., 0, 320], [0, 500, 240], [0, 0, 1]]); v, u = np.mgrid[0:480, 0:640]
    def view(x):                                           # a camera at x looks at a wall 3 m away with a box in front of it
        z = np.full((480, 640), 3., np.float32); X = (u - 320) / 500 * 2 + x; z[(abs(X) < .4) & (abs((v - 240) / 500 * 2) < .4)] = 2; return torch.tensor(z)
    T = np.eye(4); T[0, 3] = -.3; W = T.copy(); W[2, 3] = 1.
    assert shapes_agree(view(0.), view(0.), np.eye(4), K) > .95 and shapes_agree(view(0.), view(.3), T, K) > .8 and shapes_agree(view(0.), view(.3), W, K) < .2
