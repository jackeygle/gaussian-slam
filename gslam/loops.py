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

from .posegraph import between, between_far, optimise

TRACK, SLIP, LOOP, FAR, LOST, APART = .004, .05, .02, .1, .3, 1.     # trust in metres; FAR: recognised from far away or from another side; SLIP: an image in between had no optical flow or was rejected by the map; LOST: found again after a moment; APART: anything can have happened


def agreeing(seen, metres=.5, degrees=10, need=3):
    """Which sightings (image, place, 4x4 from camera to camera, pose of the image, pose of the place) agree with the newest one. Empty if too few."""
    if not seen: return []
    where = [Q @ T for _, _, T, _, Q in seen]; P = seen[-1][3]; fix = [W @ np.linalg.inv(p) for W, (_, _, _, p, _) in zip(where, seen)]       # the correction each one asks for
    gaps = [np.linalg.inv(fix[-1] @ P) @ (f @ P) for f in fix]; same = [k for k, g in enumerate(gaps) if np.linalg.norm(g[:3, 3]) < metres and np.trace(g[:3, :3]) > 1 + 2 * np.cos(np.radians(degrees))]
    return same if len(same) >= need and len({seen[k][0] for k in same}) > 1 else []


@torch.no_grad()
def shapes_agree(da, db, T, K, step=6, reach=7.):
    """Share of the points of depth image a that, moved to camera b by T, lie where b measured something too; the lower one of both directions.

    Places that merely look alike pass every test on image points, but their shapes do not fit."""
    out = []; K = torch.as_tensor(K, dtype=torch.float32, device=da.device); T = torch.as_tensor(T, dtype=torch.float32, device=da.device)
    for a, b, M in ((da, db, T), (db, da, torch.linalg.inv(T))):
        v, u = torch.meshgrid(torch.arange(0, a.shape[0], step, device=a.device), torch.arange(0, a.shape[1], step, device=a.device), indexing="ij"); z = a[::step, ::step]; ok = (z > .1) & (z < reach); z = z[ok]
        p = torch.stack([(u[ok] - K[0, 2]) / K[0, 0] * z, (v[ok] - K[1, 2]) / K[1, 1] * z, z], 1) @ M[:3, :3].T + M[:3, 3]; p = p[p[:, 2] > .2]
        x, y = (p[:, 0] / p[:, 2] * K[0, 0] + K[0, 2]).round().long(), (p[:, 1] / p[:, 2] * K[1, 1] + K[1, 2]).round().long(); k = (x >= 0) & (y >= 0) & (x < b.shape[1]) & (y < b.shape[0]); d = b[y[k], x[k]]; m = (d > .1) & (d < reach)
        out.append(float(((p[k, 2] - d)[m].abs() < .10 + .03 * d[m]).float().mean()) if m.sum() >= 50 else 0.)
    return min(out)


class Solver:
    """posegraph.optimise and posegraph.between in a process of their own."""
    def __init__(self):
        path = os.pathsep.join([str(Path(__file__).resolve().parents[1]), os.environ.get("PYTHONPATH", "")]); one = {k: "1" for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}
        self.p = subprocess.Popen([sys.executable, "-m", "gslam.loops_worker"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=os.environ | one | {"PYTHONPATH": path, "CUDA_VISIBLE_DEVICES": ""})

    def _ask(self, *x):
        pickle.dump(x, self.p.stdin); self.p.stdin.flush(); return pickle.load(self.p.stdout)

    def optimise(self, *x): return self._ask("optimise", *x)
    def between(self, *x): return self._ask("between", *x)
    def between_far(self, *x): return self._ask("between_far", *x)

    def close(self):
        self.p.stdin.close(); self.p.wait(10); self.p.stdout.close()


class Here:
    """The same without another process."""
    optimise, between, between_far = staticmethod(optimise), staticmethod(between), staticmethod(between_far)


class Loops:
    def __init__(self, K, reach=1.5, angle=60., min_inliers=40, tries=3, look=8):
        self.K, self.reach, self.cos, self.min_inliers, self.tries = np.asarray(K, float), reach, np.cos(np.radians(angle)), min_inliers, tries
        self.seen = []                                                       # (from, to, 4x4, metres of doubt) recognised by looks alone, not trusted yet
        self.joins, self.depth, self.fresh = 0, 1.5, 0                    # median distance of what the newest keyframe sees; links not used yet
        self.look, self.ms = look, {"match": [], "pose": [], "solve": []}
        self.nodes, self.chain, self.links, self.done = {}, [], [], set()          # nodes: frame number -> place; edges: (from, to, 4x4, metres)

    def add(self, places, when, place, trust=TRACK, hop=None):
        """A new keyframe, already remembered in places. hop: 4x4, how the camera jumped on the map when it was found again;
        that was no motion but the error collected before."""
        if self.nodes:
            last = max(self.nodes); P = places.poses[self.nodes[last]]; self.chain.append((last, when, np.linalg.inv(places.poses[place]) @ (P if hop is None else hop @ P), trust, trust in (SLIP, APART) and hop is None))
        self.nodes[when] = place

    def absorb(self, other, shift):
        """Take over the keyframes of another map whose places were appended to ours, starting at number shift."""
        self.joins += 1; self.nodes |= {w: n + shift for w, n in other.nodes.items()}; self.chain += other.chain; self.links += other.links; self.done |= other.done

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
            if T is not None: self.links.append((when, near[k], T, LOOP * max(1., self.depth / 1.5), True)); found += 1
        self.ms["match"].append(1000 * (t1 - t)); self.ms["pose"].append(1000 * (time.perf_counter() - t1)); return found

    @torch.no_grad()
    def far(self, places, when, solver=Here, other=None, there=None, tries=4, chunk=20):
        """Look for a keyframe among all others, however far away it is believed to be: [(frame there, 4x4 from this camera to that one, metres of doubt)].

        other, there: loops and places of another map to search instead of this one."""
        own = other is None; other, there = (self, places) if own else (other, there); a = self.nodes[when]; n = len(places.points[a]); A = places.poses[a]
        order = sorted(other.nodes)
        if own: k = order.index(when); order = [w for j, w in enumerate(order) if abs(j - k) > 5 and (min(w, when), max(w, when)) not in self.done and np.linalg.norm(A[:3, 3] - places.poses[self.nodes[w]][:3, 3]) >= self.reach]
        if n < self.min_inliers or not order: return []
        t = time.perf_counter(); q = places.known[0][a, :n]; D = there.known[0]; score = []
        for k in range(0, len(order), chunk):              # in small parts, so that the tracker gets the GPU in between
            v = torch.einsum("qb,npb->nqp", q, D[torch.tensor([other.nodes[w] for w in order[k:k + chunk]], device="cuda")]).float().topk(2, dim=2)[0]; v = (256 - v) / 2
            score += ((v[..., 0] < 64) & (v[..., 0] < .8 * v[..., 1])).sum(1).tolist()
        out, best = [], []
        for k in np.argsort(score)[::-1]:                  # the best ones, but not all from the same place
            if score[k] < 30 or len(best) == tries: break
            if sum(abs(k - j) < 15 for j in best) < 2: best.append(k)
        for k in best:
            b = other.nodes[order[k]]; same = (256 - q @ D[b].T).float() / 2; (g, i), (h, j) = [[x.cpu().numpy() for x in ((v[:, 0] < 64) & (v[:, 0] < .8 * v[:, 1]), i[:, 0])] for v, i in (same.topk(2, dim=1, largest=False), same.T.topk(2, dim=1, largest=False))]
            x = solver.between_far(self.K, *self._seen(places, a), *self._seen(there, b), np.nonzero(g)[0], i[g], j[h], np.nonzero(h)[0], 25, max(1., self.depth / 1.5))
            if x is not None: out.append((order[k], x[0], max(FAR, x[1] / 2)))
        self.ms.setdefault("far", []).append(1000 * (time.perf_counter() - t)); return out

    def trust_far(self, places, when, found):
        """Far places count once three sightings, from at least two images, ask for the same correction."""
        self.seen += [(when, *x) for x in found]
        same = agreeing([(a, b, T, places.poses[self.nodes[a]], places.poses[self.nodes[b]]) for a, b, T, _ in self.seen])
        if not same: return 0
        self.links += [(*self.seen[k], False) for k in same]; self.done |= {(min(a, b), max(a, b)) for a, b, *_ in (self.seen[k] for k in same)}
        self.seen = [x for k, x in enumerate(self.seen) if k not in same]; return len(same)

    def _seen(self, places, k):
        """Points of a place in its own camera, and their pixels."""
        x = (places.points[k] - places.poses[k][:3, 3]) @ places.poses[k][:3, :3]; return x, (x[:, :2] / x[:, 2:]) * self.K[[0, 1], [0, 1]] + self.K[:2, 2]

    def solve(self, places, solver=Here):
        """Frame numbers and corrected poses of all keyframes; the oldest one stays where it is."""
        links, chain = list(self.links), list(self.chain); order = sorted(self.nodes); rank = {w: r for r, w in enumerate(order)}; X = np.stack([places.poses[self.nodes[w]] for w in order])
        E = [(rank[a], rank[b], *x) for a, b, *x in links if a in rank and b in rank]; n = len(E)
        for a, b, T, s, robust in chain:
            if a not in rank or b not in rank: continue       # the map thread is just adding it
            if not robust and s >= LOST and sum(min(i, j) <= a and max(i, j) >= b for i, j, *_ in links) < 3: s, robust = APART, True      # too little evidence to bend the path for
            E.append((rank[a], rank[b], T, s, robust))
        tied = {(a, b) for a, b, *_ in E}
        E += [(k, k + 1, np.linalg.inv(X[k + 1]) @ X[k], APART, True) for k in range(len(X) - 1) if (k, k + 1) not in tied]
        t = time.perf_counter(); far = [k for k, e in enumerate(E[:n]) if not e[4]]
        if any(np.linalg.norm((np.linalg.inv(E[k][2]) @ np.linalg.inv(X[E[k][1]]) @ X[E[k][0]])[:3, 3]) > .5 for k in far): X = solver.optimise(X, E, 100)[0]      # a robust loss would ignore a loop that is metres open: close it first
        for k in far: E[k] = (*E[k][:4], True)             # then let the exact links nearby have their say
        X = solver.optimise(X, E, 100)[0]; self.ms["solve"].append(1000 * (time.perf_counter() - t)); return np.array(order), X
