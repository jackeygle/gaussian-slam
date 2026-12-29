"""Save the map of a LiveSLAM session to one file and continue from it later."""
import cv2
import numpy as np
import torch

VERSION = 1
png = lambda x: cv2.imencode(".png", x)[1]
unpng = lambda x: cv2.imdecode(x, cv2.IMREAD_UNCHANGED)


def save(path, slam):
    """May be called while slam runs. Saves the main section. Holds the Gaussians, the keyframe images they were fitted to, and the features for recognition."""
    p, gaussians, frames, n = slam.places, slam.snapshot, list(slam.back.s.keyframes), slam.places.known[1]; out = dict(version=VERSION, K=slam.K, valid=np.packbits(slam.valid), size=slam.valid.shape, keyframes=len(frames), places=n)
    out |= {f"map_{k}": v.cpu().numpy() for k, v in gaussians.items()}
    for i, (rgb, depth, w2c, use, gain) in enumerate(frames):
        out |= {f"rgb_{i}": png((rgb * 255).round().byte().cpu().numpy()), f"depth_{i}": png(np.where(depth.cpu().numpy() < 13, depth.cpu().numpy() * 5000, 0).round().astype(np.uint16)),
                f"use_{i}": np.packbits(use.cpu().numpy()), f"pose_{i}": w2c.cpu().numpy(), f"gain_{i}": gain.cpu().numpy()}
    for i in range(n): out |= {f"points_{i}": p.points[i].astype(np.float32), f"bits_{i}": p.bits[i]}
    np.savez(path, **out)


def load(path, slam):
    """Call before slam.start(); the first image is then looked up in this map."""
    f = np.load(path); gpu = lambda x: torch.tensor(x, device="cuda"); shape = tuple(f["size"])
    if int(f["version"]) != VERSION: raise ValueError(f"map file version {f['version']}, expected {VERSION}")
    if shape != slam.valid.shape: raise ValueError(f"the map was made with {shape} images, this camera gives {slam.valid.shape}")
    s = slam.back.s; s.H, s.W = shape; s.map = {k[4:]: gpu(f[k]) for k in f.files if k.startswith("map_")}; s.map["born"] = torch.full((len(s.map["xyz"]),), -1, device="cuda"); bits = lambda x: np.unpackbits(x, count=shape[0] * shape[1]).reshape(shape).astype(bool)
    s.keyframes = [(gpu(unpng(f[f"rgb_{i}"]).astype(np.float32) / 255), gpu(unpng(f[f"depth_{i}"]).astype(np.float32) / 5000), gpu(f[f"pose_{i}"]), gpu(bits(f[f"use_{i}"])), gpu(f[f"gain_{i}"])) for i in range(int(f["keyframes"]))]; slam.here.frames = [-1] * len(s.keyframes)
    for i in range(int(f["places"])): slam.places.put(f[f"points_{i}"].astype(np.float64), f[f"bits_{i}"])
    slam.snapshot, slam.version, slam.lost = s.map, 1, True
