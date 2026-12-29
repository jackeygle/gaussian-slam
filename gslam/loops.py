"""Loop closure while running: which keyframes of a map see the same place, and what that says about all their poses.

Neighbouring keyframes are tied by tracking, distant ones by matching their features directly.
Relative poses never change, so both kinds stay valid when the map is corrected or joined to another.
"""
import os
import pickle
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from .posegraph import between, optimise

TRACK, SLIP, LOOP, APART = .002, .05, .02, 1.     # trust in metres; SLIP: an image in between had no optical flow or was rejected by the map; APART: the camera was lost in between


class Solver:
    """posegraph.optimise and posegraph.between in a process of their own."""
    def __init__(self):
        path = os.pathsep.join([str(Path(__file__).resolve().parents[1]), os.environ.get("PYTHONPATH", "")]); one = {k: "1" for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}
        self.p = subprocess.Popen([sys.executable, "-m", "gslam.loops_worker"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=os.environ | one | {"PYTHONPATH": path, "CUDA_VISIBLE_DEVICES": ""})

    def _ask(self, *x):
        pickle.dump(x, self.p.stdin); self.p.stdin.flush(); return pickle.load(self.p.stdout)

    def optimise(self, *x): return self._ask("optimise", *x)
    def between(self, *x): return self._ask("between", *x)

    def close(self):
        self.p.stdin.close(); self.p.wait(10); self.p.stdout.close()


class Here:
    """The same without another process."""
    optimise, between = staticmethod(optimise), staticmethod(between)


class Loops:
    def __init__(self, K, reach=1.5, angle=60., min_inliers=40, tries=3, look=8):
        self.K, self.reach, self.cos, self.min_inliers, self.tries = np.asarray(K, float), reach, np.cos(np.radians(angle)), min_inliers, tries
        self.look, self.ms = look, {"match": [], "pose": [], "solve": []}
        self.nodes, self.chain, self.links, self.done = {}, [], [], set()          # nodes: frame number -> place; edges: (from, to, 4x4, metres)

    def add(self, places, when, place, trust=TRACK):
        """A new keyframe, already remembered in places."""
        if self.nodes:
            last = max(self.nodes); self.chain.append((last, when, np.linalg.inv(places.poses[place]) @ places.poses[self.nodes[last]], trust))
        self.nodes[when] = place

    def absorb(self, other, shift):
        """Take over the keyframes of another map whose places were appended to ours, starting at number shift."""
        self.nodes |= {w: n + shift for w, n in other.nodes.items()}; self.chain += other.chain; self.links += other.links; self.done |= other.done

    @torch.no_grad()
    def link(self, places, when, solver=Here):
        """Match one keyframe with others that should see the same place; returns how many agreed."""
        order = sorted(self.nodes); rank = {w: r for r, w in enumerate(order)}; A = places.poses[self.nodes[when]]; found = 0
        near = [w for w in order if abs(rank[w] - rank[when]) > 3 and (min(w, when), max(w, when)) not in self.done]
        near = [w for w in near for B in [places.poses[self.nodes[w]]] if np.linalg.norm(A[:3, 3] - B[:3, 3]) < self.reach and A[:3, 2] @ B[:3, 2] > self.cos]
        if not near: return 0
        if len(near) > self.look: near = [near[k] for k in np.unique(np.linspace(0, len(near) - 1, self.look).round().astype(int))]      # spread over time: a little is enough
        self.done |= {(min(w, when), max(w, when)) for w in near}
        D, a = places.known[0], self.nodes[when]; which = torch.tensor([self.nodes[w] for w in near], device="cuda"); n = len(places.points[a])
        if n < self.min_inliers: return 0
        t = time.perf_counter(); pairs = []
        for k, b in enumerate(which):                      # one at a time, so that the tracker gets the GPU in between
            same = (256 - D[a, :n] @ D[b].T).float() / 2; out = []
            for v, i in (same.topk(2, dim=1, largest=False), same.T.topk(2, dim=1, largest=False)):          # best partner from here, and from there
                out += [(v[:, 0] < 64) & (v[:, 0] < .8 * v[:, 1]), i[:, 0]]
            pairs.append([x.cpu().numpy() for x in out])
        t1 = time.perf_counter()
        for k in sorted(range(len(near)), key=lambda k: -pairs[k][0].sum())[:self.tries]:
            g, there, h, back = pairs[k]; T = solver.between(self.K, *self._seen(places, a), *self._seen(places, self.nodes[near[k]]), np.nonzero(g)[0], there[g], back[h], np.nonzero(h)[0], self.min_inliers)
            if T is not None: self.links.append((when, near[k], T, LOOP)); found += 1
        self.ms["match"].append(1000 * (t1 - t)); self.ms["pose"].append(1000 * (time.perf_counter() - t1)); return found

    def _seen(self, places, k):
        """Points of a place in its own camera, and their pixels."""
        x = (places.points[k] - places.poses[k][:3, 3]) @ places.poses[k][:3, :3]; return x, (x[:, :2] / x[:, 2:]) * self.K[[0, 1], [0, 1]] + self.K[:2, 2]

    def solve(self, places, solver=Here):
        """Frame numbers and corrected poses of all keyframes; the oldest one stays where it is."""
        order = sorted(self.nodes); rank = {w: r for r, w in enumerate(order)}; X = np.stack([places.poses[self.nodes[w]] for w in order])
        E = [(rank[a], rank[b], T, s) for a, b, T, s in self.chain + self.links]; tied = {(a, b) for a, b, *_ in E}
        E += [(k, k + 1, np.linalg.inv(X[k + 1]) @ X[k], APART) for k in range(len(X) - 1) if (k, k + 1) not in tied]
        t = time.perf_counter(); X = solver.optimise(X, E, 15)[0]; self.ms["solve"].append(1000 * (time.perf_counter() - t)); return np.array(order), X
