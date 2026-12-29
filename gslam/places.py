"""Recognise a place seen before: ORB features of the map's keyframes with their 3D points in the map."""
import threading

import cv2
import numpy as np
import torch

from .fast_track import _Tracker


def signs(des):
    """Binary descriptors as +-1, so that a matrix product counts equal bits."""
    return torch.from_numpy(np.unpackbits(des, axis=1).astype(np.float32) * 2 - 1)


class Places:
    def __init__(self, K, per=1500, z_max=5.0, fast=4):
        self.K, self.per, self.z_max = np.asarray(K, float), per, z_max
        self.adder, self.finder = (cv2.ORB_create(per, fastThreshold=fast) for _ in range(2))     # used by different threads
        self.known = torch.zeros(64, per, 256, dtype=torch.float16, device="cuda"), 0           # descriptors, number of places
        self.points, self.bits, self.when, self.poses, self.lock = [], [], [], [], threading.Lock()          # poses: camera-to-world of each view; lock: one writer at a time

    def add(self, gray, depth, use, pose, when=0):
        """Remember a view. pose: camera-to-world; when: frame number. Returns the number of the place."""
        with self.lock: return self._add(gray, depth, use, pose, when)

    def _add(self, gray, depth, use, pose, when):
        kp, des = self.adder.detectAndCompute(gray, (use & (depth > .1) & (depth < self.z_max)).astype(np.uint8) * 255)
        t = _Tracker(self.K, z_max=self.z_max); t.w2c = np.linalg.inv(pose)
        P, ok = t.lift(np.array([k.pt for k in kp]).reshape(-1, 2), depth) if kp else (np.zeros((0, 3)), np.zeros(0, bool))
        self.put(P[ok][:self.per], des[ok][:self.per] if kp else np.zeros((0, 32), np.uint8), when, pose); return len(self.points) - 1

    def put(self, P, des, when=-10**9, pose=np.eye(4)):
        D, n = self.known
        if n == len(D): D = torch.cat([D, torch.zeros_like(D)])
        row = torch.zeros(self.per, 256); row[:len(des)] = signs(des); D[n] = row.to(D)
        torch.cuda.current_stream().synchronize()                       # finished before another thread may read it
        self.points.append(P); self.bits.append(des); self.when.append(when); self.poses.append(np.array(pose, float)); self.known = D, n + 1

    @torch.no_grad()
    def find(self, gray, use, tries=4, min_inliers=20, before=None):
        """(camera-to-world, matches that agree) or (None, 0). before: only places remembered before this frame."""
        D, n = self.known
        if before is not None: n = sum(w < before for w in self.when[:n])       # frame numbers only grow
        if n == 0: return None, 0
        kp, des = self.finder.detectAndCompute(gray, use.astype(np.uint8) * 255)
        if len(kp) < min_inliers: return None, 0
        q = signs(des).to(D); uv = np.array([k.pt for k in kp]); near, second, which = [], [], []
        for part in D[:n].split(40):
            v, i = torch.einsum("qb,npb->nqp", q, part).topk(2, dim=2); near.append(v[..., 0]); second.append(v[..., 1]); which.append(i[..., 0])
        near, second, which = ((256 - torch.cat(near).float()) / 2), ((256 - torch.cat(second).float()) / 2), torch.cat(which)
        good = (near < 64) & (near < .8 * second); top = good.sum(1).topk(min(tries, n)).indices.tolist(); best = None, 0
        good, which = good[top].cpu().numpy(), which[top].cpu().numpy()
        for k, g, w in zip(top, good, which):
            t = _Tracker(self.K, min_inliers=min_inliers); inl = t.solve(self.points[k][w[g]], uv[g])
            if inl is not None and len(inl) > best[1]: best = np.linalg.inv(t.w2c), len(inl)
        return best
