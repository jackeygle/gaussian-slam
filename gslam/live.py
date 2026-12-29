"""Real-time SLAM: tracking, finding people and mapping run side by side. Knows nothing about ROS.

  track()          called for every image; returns a pose, never waits for the other two
  places thread    recognises places: every image while lost, otherwise now and then to notice drift
  people thread    masks for the newest image; an image chosen for the map goes first
  map thread       extends and optimises the map with that image, then hands out a new snapshot

When neither the flow nor the map explains an image, the camera is lost: the map is left alone and
every image is looked up among the keyframes until one is recognised and the map confirms it,
or until the map explains several images in a row from where the camera was thought to be.
If it can see but recognises nothing for a second, it starts a new section: a separate map with its own
origin. Once a place of another section is recognised twice with the same answer, the two are joined.
Section 0 is the main map; poses in other sections have no known relation to it yet.

The tracker only ever reads finished snapshots of the map, so no lock is held during GPU work.
"""
import sys
import threading
import time
from collections import namedtuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .align import Model, align
from .fast_track import KLT, carry_mask
from .places import Places
from .realtime import MapSide

Tracked = namedtuple("Tracked", "pose flow share aligned lost section")     # camera-to-world; how well it went
PRIOR = {"pose": (.005, .003), "turn": (.015, .004), "": (.03, .03)}  # metres, radians: trust in the flow pose


def possible(step, metres=.10, degrees=10):
    """Could a hand-held camera or a robot move like this from one image to the next?"""
    return np.linalg.norm(step[:3, 3]) < metres and np.trace(step[:3, :3]) > 1 + 2 * np.cos(np.radians(degrees))


def in_front(z, alpha, depth):
    """Where the camera sees something clearly nearer than the map; lone pixels removed, the rest grown."""
    z, alpha, depth = (x[2::4, 2::4] for x in (z, alpha, depth))
    m = ((alpha > .95) & (depth > 0) & (z / alpha.clamp(min=1e-6) - depth > .1 * depth.clamp(min=1) ** 2)).float()[None, None]
    m = -F.max_pool2d(-m, 3, 1, 1); m = F.max_pool2d(m, 9, 1, 4)
    return F.interpolate(m, scale_factor=4)[0, 0].cpu().numpy() > 0


class Section:
    """A map with its own origin. joined: (number of the section it went into, 4x4 from here to there)."""
    def __init__(self, back, places):
        self.back, self.places, self.snapshot, self.version, self.joined = back, places, None, 0, None


class LiveSLAM:
    snapshot = property(lambda s: s.sections[0].snapshot, lambda s, x: setattr(s.sections[0], "snapshot", x))
    version = property(lambda s: s.sections[0].version, lambda s, x: setattr(s.sections[0], "version", x))
    places, back = property(lambda s: s.sections[0].places), property(lambda s: s.sections[0].back)
    here = property(lambda s: s.sections[s.sec])

    def __init__(self, K, valid, find_people=None, every=10, map_iters=15, n_eff=1000, seed=0, relocalise=True, recheck=False, new_after=30):
        """find_people: function image -> boolean mask, or None for scenes without people.
        new_after: images seen without recognising anything before a new section is started; 0: never."""
        torch.manual_seed(seed); cv2.setRNGSeed(seed)
        self.K, self.valid, self.find_people, self.every, self.n_eff = np.asarray(K, float), valid, find_people, every, n_eff
        self.K_gpu = torch.tensor(np.asarray(K, np.float32), device="cuda")
        self.front = KLT(K, on_depth=True, quick_back=True); self.make = lambda: Section(MapSide(K, valid, 0, map_iters, seed), Places(K))
        self.sections, self.sec, self.sec_of, self.blind, self.wanted, self.new_after = {0: self.make()}, 0, [], 0, None, new_after     # sec_of: section of every pose
        self.offer_join, self.join, self.joins, self.sightings = None, None, [], []               # joins: (frame, from, into); sightings: (frame, from, seen, share, cm)
        self.recheck, self.query, self.seen, self.fixed, self.look_ms = recheck and relocalise, None, None, [], []     # fixed: (frame, metres) drift corrections
        self.relocalise, self.lost, self.lost_frames, self.since, self.last, self.time, self.steady, self.found = relocalise, False, 0, 0, None, None, 0, []   # found: (frame, matches; 0 = by the map alone)
        self.poses, self.recent, self.moving, self.last_flow = [], {}, None, np.eye(4)
        self.mask, self.mask_frame, self.forgotten = None, -1, -1
        self.last_key, self.busy, self.error = 0, False, None
        self.map_ms, self.people_ms, self.mask_lag, self.parts = [], [], [], []   # parts: ms per tracking step
        self.wake, self.stop = threading.Condition(), False
        self.newest, self.key, self.job, self.todo = None, None, None, None  # todo: sections to join; images waiting for: people, people first, map
        self.streams = {k: torch.cuda.Stream(priority=p) for k, p in (("track", -1), ("people", 0), ("map", 0), ("places", 0))}
        sys.setswitchinterval(5e-4)                        # let the tracker take the interpreter back quickly
        self.threads = [threading.Thread(target=self._guard, args=(f,), daemon=True) for f in [self._map_loop] + [self._people_loop] * (find_people is not None) + [self._places_loop] * relocalise]

    # -- tracking ------------------------------------------------------------------------------
    def start(self, rgb, depth, time_s=None):
        """First image: builds the first map, waits for it, then starts the background threads."""
        if self.snapshot is not None:                      # a loaded map: find out where we are in it
            self.poses.append(np.eye(4)); self.sec_of.append(0); self.recent[0] = depth
            for t in self.threads: t.start()
            return self.track(rgb, depth, time_s)
        self.time = time_s
        mask = self.find_people(rgb) if self.find_people else None
        self.back.process(rgb, depth, mask, np.eye(4)); torch.cuda.synchronize(); self.snapshot = self.back.s.map; self.version = 1
        use = self.valid if mask is None else self.valid & ~mask
        self.places.add(self._gray(rgb), depth, use, np.eye(4)); self.front.step(self._gray(rgb), depth, use); self.last_flow = np.linalg.inv(self.front.w2c)
        self.poses.append(np.eye(4)); self.sec_of.append(0); self.recent[0] = depth
        if mask is not None: self.mask, self.mask_frame, self.forgotten = mask, 0, 0
        for t in self.threads: t.start()
        return Tracked(np.eye(4), "pose", 1., True, False, 0)

    @staticmethod
    def _gray(rgb):
        return cv2.cvtColor((rgb * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)

    def _usable(self, i, depth):
        """Pixels that should belong to the still scene, from the newest mask and the last look at the map."""
        use = self.valid
        with self.wake: mask, k = self.mask, self.mask_frame
        if self.lost or k < self.since: return use         # masks from an unknown place cannot be moved here
        if mask is not None and k >= self.since:
            self.mask_lag.append(i - k)
            if k != self.forgotten: self.front.forget(k, mask); self.forgotten = k
            if k in self.recent:
                now = self.poses[-1] @ (np.linalg.inv(self.poses[-2]) @ self.poses[-1]) if i > 1 else self.poses[-1]
                mask = carry_mask(mask, self.recent[k], self.K, np.linalg.inv(now) @ self.poses[k])
            use = use & ~mask
            if self.moving is not None: use = use & ~self.moving
        return use

    @torch.no_grad()
    def track(self, rgb, depth, time_s=None):
        """rgb: HxWx3 float32 in [0, 1]; depth: metres, 0 where unknown; time_s: when the image was taken, if known."""
        if self.error: raise RuntimeError("a background thread stopped") from self.error
        clock = [time.perf_counter()]; lap = lambda: clock.append(time.perf_counter())
        i = len(self.poses); self._follow_joins(); use = self._usable(i, depth); lap(); gray = self._gray(rgb); flow = self.front.step(gray, depth, use); lap()
        O = np.linalg.inv(self.front.w2c); step = np.linalg.inv(self.last_flow) @ O; self.last_flow = O
        gap = 1. if None in (time_s, self.time) else min(max(30 * (time_s - self.time), 1.), 4.); self.time = time_s   # images lost on the way allow more motion
        if not possible(step, .10 * gap, 10 * gap): step, flow = np.eye(4), ""      # a handful of bad points can give any motion
        guess = self.poses[-1] @ step
        with torch.cuda.stream(self.streams["track"]):
            c, d, u = (torch.as_tensor(x, device="cuda") for x in (rgb, depth, use))
            pose, share, fine, view = self._refine(guess, c, d, u, PRIOR[flow], lap)
            if self.lost and self.wanted is not None: pose, fine = guess, False      # a new section is being made: only the flow links us to it
            if not self.lost and self.relocalise and not fine and not flow:
                self.lost = True
                if self.last: self.here.places.add(*self.last[:3], self.poses[self.last[3]], i)      # the last good view is the likeliest to be seen again
            hint, self.seen = self.seen, None
            if hint and hint[0] >= self.since:                 # a place was recognised a few images ago: carry it on to now
                k, there, matches, sec = hint; there = there @ np.linalg.inv(self.poses[k]) @ (pose if fine else guess); off = np.linalg.norm(there[:3, 3] - pose[:3, 3])
                there, sec = self._resolve(there, sec); turn = (np.trace(there[:3, :3].T @ pose[:3, :3]) - 1) / 2
                if self.lost or sec != self.sec or off > .05 or turn < np.cos(np.radians(3)):
                    new = self._refine(there, c, d, u, PRIOR[""], lambda: None, sec)
                    if sec != self.sec and not (new[2] and new[1] > .5): self.sightings.append((i, self.sec, sec, round(new[1], 2), "map disagrees"))
                    if new[2] and new[1] > (.5 if self.lost or sec != self.sec else max(.5, share - .1)):
                        if sec != self.sec and not self.lost: self._propose(i, sec, new, pose, view, c, d)
                        else:
                            if self.lost: self._back(i, matches); self.sec = sec
                            else: self.fixed.append((i, float(np.linalg.norm(new[0][:3, 3] - pose[:3, 3])))); self.since = i
                            pose, share, fine, view = new
            if self.lost:                                      # the other way back: the map keeps explaining what we see
                self.steady = self.steady + 1 if fine and flow and share > .6 else 0
                if self.steady >= 3 and self.wanted is None: self._back(i, 0)
            self.blind = self.blind + 1 if self.lost and flow else 0 if not self.lost else self.blind
            if self.lost and self.wanted in self.sections:     # the new section is ready
                k = self.wanted_at; new = self._refine(pose, c, d, u, PRIOR[""], lambda: None, self.wanted)
                if new[2] and new[1] > .5: self.sec = self.wanted; self._back(i, 0); self.since = k; self.sec_of[k:] = [self.sec] * (i - k); pose, share, fine, view = new
                else: del self.sections[self.wanted]
                self.wanted, self.blind = None, 0
            elif not self.lost and self.wanted in self.sections: del self.sections[self.wanted]; self.wanted = None
            others = [k for k, x in list(self.sections.items()) if k != self.sec and x.joined is None and k != self.wanted]
            if self.lost or (others and i % 10 == 5 and self.join is None) or (self.recheck and i % 10 == 5):
                where = [self.sec] + others if self.lost else others or [self.sec]
                with self.wake: self.query = i, gray, use, None if self.lost or others else i - 100, where; self.wake.notify_all()
            self.moving = in_front(*view[1:], d) if self.find_people and view and not self.lost else None
        lap()
        if len(clock) == 7: self.parts.append(1000 * np.diff(clock))
        self.lost_frames += self.lost
        if not self.lost: self.last = gray, depth, use, i
        self.poses.append(pose); self.sec_of.append(self.sec); self.recent[i] = depth; self.recent.pop(i - 40, None)
        if not self.lost: self._offer(i, rgb, depth, pose, self.sec)
        elif self.new_after and self.blind >= self.new_after and self.wanted is None and (depth > 0).mean() > .3:
            k = max(self.sections) + 1
            if self._offer(i, rgb, depth, pose, k): self.wanted, self.wanted_at = k, i
        return Tracked(pose, flow, share, bool(fine), self.lost, self.sec)

    def _resolve(self, pose, sec):
        """The same pose in the section that this one was joined to."""
        while self.sections[sec].joined: into, X = self.sections[sec].joined; pose, sec = X @ pose, into
        return pose, sec

    def _follow_joins(self):
        """Move the path of a section that has just been joined, and go on in the section it went into."""
        for k, x in list(self.sections.items()):
            if x.joined and k in self.sec_of:
                for j, n in enumerate(self.sec_of):
                    if n == k: self.poses[j], self.sec_of[j] = self._resolve(self.poses[j], k)
        if self.join and self.sections[self.join[0]].joined: self.joins.append((len(self.poses), *self.join[:2])); self.join = None
        _, self.sec = self._resolve(np.eye(4), self.sec)

    def _propose(self, i, sec, new, pose, view, rgb, depth):
        """Another section was recognised from here. Two sightings must agree before the maps are joined."""
        X = new[0] @ np.linalg.inv(pose); gain = lambda v: self.back.s.exposure(v[0], rgb, (v[2] > .99) & (depth > 0))
        old, self.offer_join = self.offer_join, (self.sec, sec, X)
        gap = np.linalg.inv(new[0]) @ old[2] @ pose if old and old[:2] == (self.sec, sec) else None
        self.sightings.append((i, self.sec, sec, round(new[1], 2), None if gap is None else round(100 * float(np.linalg.norm(gap[:3, 3])), 1)))
        if self.join is None and gap is not None and possible(gap, .20, 8):        # both sections drift, so not too strict
            a, b, colour = self.sec, sec, gain(view) / gain(new[3])               # map colour there = colour * map colour here
            if a < b: a, b, X, colour = b, a, np.linalg.inv(X), 1 / colour        # the younger section goes into the older one
            with self.wake: self.join = self.todo = a, b, X, colour; self.wake.notify_all()

    def _back(self, i, matches):
        self.lost, self.since, self.steady = False, i, 0; self.found.append((i, matches))

    def _refine(self, guess, rgb, depth, use, prior, lap, sec=None):
        """Draw the map from the guess and align the image with it: pose, inlier share, plausible?, (drawn image, depth, alpha)."""
        scene = self.sections[self.sec if sec is None else sec].snapshot                              # held until align() has waited for the GPU, or its memory could be reused too early
        im, z, al = self.back.s.render(torch.tensor(np.linalg.inv(guess), dtype=torch.float32, device="cuda"), scene=scene); lap()
        model = Model(im, z, al, self.K, native=True); lap()
        T, share = align(model, rgb, depth, use, prior=prior, n_eff=self.n_eff, native=True); lap()
        fine = share > .3 and possible(T)
        pose = guess @ T if fine else guess.copy(); U, _, Vt = np.linalg.svd(pose[:3, :3]); pose[:3, :3] = U @ Vt
        return pose, share, fine, (im, z, al)

    def _offer(self, i, rgb, depth, pose, sec):
        """Hand an image to the map thread if it is free (True), otherwise only to the people thread."""
        with self.wake:
            if i - self.last_key >= self.every and not self.busy:
                self.busy, self.last_key = True, i
                if self.find_people: self.key = (i, rgb, depth, pose, sec)
                else: self.job = (i, rgb, depth, None, pose, sec)
                self.wake.notify_all(); return True
            if self.find_people: self.newest = (i, rgb); self.wake.notify_all()
            return False

    # -- background ----------------------------------------------------------------------------
    def _guard(self, loop):
        try: loop()
        except BaseException as e: self.error = e; raise

    def _take(self, *names):
        """Wait for the first of these slots to be filled and empty it."""
        with self.wake:
            while not self.stop:
                for n in names:
                    x = getattr(self, n)
                    if x is not None: setattr(self, n, None); return n, x
                self.wake.wait()
        return None, None

    def _people_loop(self):
        with torch.cuda.stream(self.streams["people"]):
            while True:
                kind, x = self._take("key", "newest")
                if kind is None: return
                t = time.perf_counter(); mask = self.find_people(x[1]); self.people_ms.append(1000 * (time.perf_counter() - t))
                with self.wake:
                    if x[0] > self.mask_frame: self.mask, self.mask_frame = mask, x[0]
                    if kind == "key": self.job = (x[0], x[1], x[2], mask, x[3], x[4])
                    self.wake.notify_all()

    def _places_loop(self):
        with torch.cuda.stream(self.streams["places"]):
            while True:
                kind, x = self._take("query")
                if kind is None: return
                t = time.perf_counter()
                for sec in x[4]:
                    pose, n = self.sections[sec].places.find(*x[1:3], before=x[3])
                    if pose is not None and (n >= (40 if x[3] is not None else 20 if self.lost else 30)): self.seen = x[0], pose, n, sec; break
                self.look_ms.append(1000 * (time.perf_counter() - t))

    def _map_loop(self):
        stream = self.streams["map"]
        with torch.cuda.stream(stream):
            while True:
                kind, x = self._take("todo", "job")
                if kind is None: return
                t = time.perf_counter()
                if kind == "todo": self._join(*x); stream.synchronize(); self.sections[x[1]].version += 1; self.sections[x[0]].joined = x[1], x[2]; continue
                i, rgb, depth, mask, pose, k = x
                if k in self.sections: pose, k = self._resolve(pose, k); sec = self.sections[k]
                else: sec = self.make(); sec.snapshot = {}
                if self._extend(sec, i, rgb, depth, mask, pose):
                    stream.synchronize(); sec.snapshot = sec.back.s.map; sec.version += 1; self.sections[k] = sec; self.map_ms.append(1000 * (time.perf_counter() - t))
                with self.wake: self.busy = False

    def _extend(self, sec, i, rgb, depth, mask, pose):
        if ((depth > 0) if mask is None else (depth > 0) & ~mask).sum() < 2000: return False          # covered or far too close: nothing to learn
        sec.back.process(rgb, depth, mask, pose)
        if self.relocalise: sec.places.add(self._gray(rgb), depth, self.valid if mask is None else self.valid & ~mask, pose, i)
        return True

    @torch.no_grad()
    def _join(self, a, b, X, colour):
        """Put section a into section b. Round Gaussians only need their centres moved."""
        old, new = self.sections[a], self.sections[b]; T = torch.tensor(X, dtype=torch.float32, device="cuda"); g, m = old.back.s.map, new.back.s.map
        g = g | dict(xyz=g["xyz"] @ T[:3, :3].T + T[:3, 3], rgb=g["rgb"] * colour); new.back.s.map = {k: torch.cat([m[k], g[k]]) for k in m}
        new.back.s.keyframes += [(c, d, w @ torch.linalg.inv(T), u, gain / colour) for c, d, w, u, gain in old.back.s.keyframes]
        for P, bits, when in zip(old.places.points, old.places.bits, old.places.when): new.places.put(P @ X[:3, :3].T + X[:3, 3], bits, when)
        new.snapshot = new.back.s.map

    def close(self):
        with self.wake: self.stop = True; self.wake.notify_all()
        for t in self.threads:
            if t.ident: t.join(30)
