"""Where the seconds of one SLAM frame go (final configuration)."""
import sys, time
from collections import defaultdict
import numpy as np, torch
from gslam.data import TUM
from gslam.slam import GaussianSLAM

seq, n = sys.argv[1], int(sys.argv[2]); d = TUM(seq); people = "walking" in seq
s = GaussianSLAM(d.K, d.valid, feature_init=True, weight_depth="track", exposure=True, reject_outliers=True, recover=True)
T = defaultdict(float)


def timed(obj, name, label):
    f = getattr(obj, name)
    def g(*a, **k):
        torch.cuda.synchronize(); t = time.perf_counter(); r = f(*a, **k); torch.cuda.synchronize(); T[label] += time.perf_counter() - t; return r
    setattr(obj, name, g)


timed(s.odometry, "estimate", "features (SIFT + PnP)"); timed(s, "refine", "pose optimisation, 200 steps")
timed(s, "densify", "adding Gaussians"); timed(s, "select_keyframes", "choosing keyframes"); timed(s, "optimise_map", "map optimisation, 30 steps")
t0 = time.perf_counter()
for i in range(n):
    s.step(*d[i], d.people(i) if people else None)
    if i == 19: T.clear(); t0 = time.perf_counter()                 # skip warm-up
torch.cuda.synchronize(); m = n - 20; total = 1000 * (time.perf_counter() - t0) / m
print(f"RESULT {d.root.name} frames 20-{n}, {len(s.map['xyz'])} Gaussians, {torch.cuda.get_device_name()}: {total:.0f} ms per frame")
for k, v in sorted(T.items(), key=lambda x: -x[1]): print(f"RESULT   {k:32s}{1000 * v / m:7.0f} ms {100000 * v / m / total:5.1f}%")
print(f"RESULT   {'other (loading images, copies)':32s}{total - 1000 * sum(T.values()) / m:7.0f} ms")
if people:                                                           # the person detector is also part of a live system
    from torchvision.models.detection import maskrcnn_resnet50_fpn_v2, MaskRCNN_ResNet50_FPN_V2_Weights as W
    net = maskrcnn_resnet50_fpn_v2(weights=W.COCO_V1).cuda().eval(); t = []
    for i in range(30):
        x = torch.as_tensor(d[i][0]).permute(2, 0, 1).cuda(); torch.cuda.synchronize(); a = time.perf_counter()
        with torch.no_grad(): net([x])[0]["masks"].cpu()
        t.append(time.perf_counter() - a)
    print(f"RESULT   finding people (Mask R-CNN), not included above: {1000 * np.median(t[5:]):.0f} ms")
