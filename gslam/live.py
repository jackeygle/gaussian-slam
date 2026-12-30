"""Real-time SLAM: tracking, finding people and mapping run side by side. Knows nothing about ROS.

  track()          called for every image; returns a pose, never waits for the other two
  places thread    recognises places: every image while lost, otherwise now and then to notice drift
  people thread    masks for the newest image; an image chosen for the map goes first
  loops thread     matches new keyframes with older ones of the same place and corrects the whole map and path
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
from collections import deque, namedtuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial.transform import Rotation

from .align import Model, align
from .fast_track import KLT, carry_mask
from .loops import APART, LOST, SLIP, TRACK, Loops, Solver, agreeing, shapes_agree
from .places import Places
from .posegraph import spread
from .realtime import MapSide

Tracked = namedtuple("Tracked", "pose flow share aligned lost section")     # camera-to-world; how well it went
PRIOR = {"pose": (.005, .003), "turn": (.015, .004), "": (.03, .03)}  # metres, radians: trust in the flow pose


def possible(step, metres=.10, degrees=10):
    """Could a hand-held camera or a robot move like this from one image to the next?"""
    return np.linalg.norm(step[:3, 3]) < metres and np.trace(step[:3, :3]) > 1 + 2 * np.cos(np.radians(degrees))


def part_of(T, w):
    """The motion T, only a share w of it."""
    out = np.eye(4); out[:3, :3] = Rotation.from_rotvec(w * Rotation.from_matrix(T[:3, :3]).as_rotvec()).as_matrix(); out[:3, 3] = w * T[:3, 3]; return out


def in_front(z, alpha, depth):
    """Where the camera sees something clearly nearer than the map; lone pixels removed, the rest grown."""
    z, alpha, depth = (x[2::4, 2::4] for x in (z, alpha, depth))
    m = ((alpha > .95) & (depth > 0) & (z / alpha.clamp(min=1e-6) - depth > .1 * depth.clamp(min=1) ** 2)).float()[None, None]
    m = -F.max_pool2d(-m, 3, 1, 1); m = F.max_pool2d(m, 9, 1, 4)
    return F.interpolate(m, scale_factor=4)[0, 0].cpu().numpy() > 0


class Section:
    """A map with its own origin. joined: (number of the section it went into, 4x4 from here to there)."""
    def __init__(self, back, places, loops):
        self.back, self.places, self.loops, self.snapshot, self.version, self.joined = back, places, loops, None, 0, None
        self.frames = []                                   # frame number of each keyframe of the map; -1: from a loaded map


class LiveSLAM:
    snapshot = property(lambda s: s.sections[0].snapshot, lambda s, x: setattr(s.sections[0], "snapshot", x))
    version = property(lambda s: s.sections[0].version, lambda s, x: setattr(s.sections[0], "version", x))
    places, back = property(lambda s: s.sections[0].places), property(lambda s: s.sections[0].back)
    here = property(lambda s: s.sections[s.sec])

    def __init__(self, K, valid, find_people=None, every=10, map_iters=15, n_eff=1000, seed=0, relocalise=True, recheck=False, new_after=30, close_loops=True, quick_people=None, carry=None, far=9., doubt=(.75, .9), turn=False):
        """find_people: function image -> boolean mask, or None for scenes without people.
        quick_people: a people.QuickPeople that gives a rougher mask for every image in time; find_people then only serves the map.
        close_loops: correct path and map when a place is seen again.
        doubt: follow the map less where it fits the image badly.
        turn: also follow points without depth, which tell how the camera turned when too few have one.
        far: metres; points beyond are not used to follow or recognise anything (depth gets noisier with distance).
        carry: also use the last mask of find_people, moved to the current view; by default only without quick_people, together they are worse.
        new_after: images seen without recognising anything before a new section is started; 0: never."""
        torch.manual_seed(seed); cv2.setRNGSeed(seed)
        self.K, self.valid, self.find_people, self.every, self.n_eff, self.quick, self.carry, self.doubt = np.asarray(K, float), valid, find_people, every, n_eff, quick_people, quick_people is None if carry is None else carry, doubt
        self.K_gpu = torch.tensor(np.asarray(K, np.float32), device="cuda")
        self.front = KLT(K, on_depth=True, far=turn, quick_back=True, z_max=far); self.make = lambda: Section(MapSide(K, valid, 0, map_iters, seed), Places(K, z_max=far), Loops(K))
        self.sections, self.sec, self.sec_of, self.blind, self.wanted, self.new_after = {0: self.make()}, 0, [], 0, None, new_after     # sec_of: section of every pose
        self.hops, self.seen_from, self.join, self.joins, self.sightings, self.trace = [], [], None, [], [], []               # joins: (frame, from, into); sightings: (frame, from, seen, share, cm)
        self.recheck, self.query, self.seen, self.fixed, self.look_ms = recheck and relocalise, None, None, [], []     # fixed: (frame, metres) drift corrections
        self.relocalise, self.lost, self.lost_frames, self.lost_for, self.missed, self.since, self.last, self.time, self.steady, self.found = relocalise, False, 0, 0, 0, 0, None, None, 0, []   # found: (frame, matches; 0 = by the map alone, -1 = carried on with the flow)
        self.poses, self.recent, self.moving, self.last_flow = [], {}, None, np.eye(4)
        self.mask, self.mask_frame, self.forgotten = None, -1, -1
        self.last_key, self.busy, self.error = 0, False, None
        self.map_ms, self.people_ms, self.mask_lag, self.parts = [], [], [], []   # parts: ms per tracking step
        self.wake, self.stop, self.slip, self.jumped = threading.Condition(), False, -1, False              # slip: last image without flow or rejected by the map
        self.close_loops, self.unlinked, self.bend, self.bending, self.swap, self.bends, self.loop_ms, self.across, self.unfit = close_loops and relocalise, deque(), None, False, None, [], [], [], 0   # bends: (frame, links, largest shift in cm)
        self.newest, self.key, self.job, self.todo = None, None, None, None  # todo: sections to join; images waiting for: people, people first, map
        self.streams = {k: torch.cuda.Stream(priority=p) for k, p in (("track", -1), ("people", 0), ("map", 0), ("places", 0), ("loops", 0))}
        sys.setswitchinterval(5e-4)                        # let the tracker take the interpreter back quickly
        self.threads = [threading.Thread(target=self._guard, args=(f,), daemon=True) for f in [self._map_loop] + [self._people_loop] * (find_people is not None) + [self._places_loop] * relocalise + [self._loops_loop] * self.close_loops]

    # -- tracking ------------------------------------------------------------------------------
    def start(self, rgb, depth, time_s=None):
        """First image: builds the first map, waits for it, then starts the background threads."""
        if self.snapshot is not None:                      # a loaded map: find out where we are in it
            self.poses.append(np.eye(4)); self.sec_of.append(0); self.recent[0] = depth
            for t in self.threads: t.start()
            return self.track(rgb, depth, time_s)
        self.time = time_s
        mask = self.find_people(rgb) if self.find_people else None
        self._extend(self.here, 0, rgb, depth, mask, np.eye(4)); torch.cuda.synchronize(); self.snapshot = self.back.s.map; self.version = 1
        use = self.valid if mask is None else self.valid & ~mask
        self.front.step(self._gray(rgb), depth, use); self.last_flow = np.linalg.inv(self.front.w2c)
        self.poses.append(np.eye(4)); self.sec_of.append(0); self.recent[0] = depth
        if mask is not None: self.mask, self.mask_frame, self.forgotten = mask, 0, 0
        for t in self.threads: t.start()
        return Tracked(np.eye(4), "pose", 1., True, False, 0)

    @staticmethod
    def _gray(rgb):
        return cv2.cvtColor((rgb * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)

    def _late_mask(self, i):
        """The newest mask of find_people and its frame; points that were on a person then are dropped."""
        with self.wake: mask, k = self.mask, self.mask_frame
        if mask is None or self.lost or k < self.since: return None, k     # masks from an unknown place cannot be moved here
        self.mask_lag.append(i - k)
        if k != self.forgotten: self.front.forget(k, mask); self.forgotten = k
        return mask, k

    def _usable(self, i, late, now=None):
        """Pixels that should belong to the still scene, from the newest mask and the last look at the map."""
        use = self.valid if now is None else self.valid & ~now.result()
        mask, k = late
        if mask is not None and self.carry:
            if k in self.recent:
                here = self.poses[-1] @ (np.linalg.inv(self.poses[-2]) @ self.poses[-1]) if i > 1 else self.poses[-1]
                mask = carry_mask(mask, self.recent[k], self.K, np.linalg.inv(here) @ self.poses[k])
            use = use & ~mask
            if self.moving is not None: use = use & ~self.moving
        return use

    @torch.no_grad()
    def track(self, rgb, depth, time_s=None):
        """rgb: HxWx3 float32 in [0, 1]; depth: metres, 0 where unknown; time_s: when the image was taken, if known."""
        if self.error: raise RuntimeError("a background thread stopped") from self.error
        clock = [time.perf_counter()]; lap = lambda: clock.append(time.perf_counter())
        i = len(self.poses); self._follow_joins(); self._follow_bend(); now = self.quick.start(rgb) if self.quick else None; gray, got, late = self._gray(rgb), [], self._late_mask(i)
        def use(): got.append(self._usable(i, late, now)); return got[0]
        lap(); flow = self.front.step(gray, depth, use); use = got[0]; lap()
        O = np.linalg.inv(self.front.w2c); step = np.linalg.inv(self.last_flow) @ O; self.last_flow = O
        gap = 1. if None in (time_s, self.time) else min(max(30 * (time_s - self.time), 1.), 4.); away = None not in (time_s, self.time) and time_s - self.time > .25; self.time = time_s   # images lost on the way allow more motion
        if not possible(step, .10 * gap, 10 * gap): step, flow = np.eye(4), ""      # a handful of bad points can give any motion
        guess = self.poses[-1] @ step
        with torch.cuda.stream(self.streams["track"]):
            c, d, u = (torch.as_tensor(x, device="cuda") for x in (rgb, depth, use))
            pose, share, fine, view, _ = self._refine(guess, c, d, u, PRIOR[flow], lap)
            if self.lost and self.wanted is not None: pose, fine = guess, False      # a new section is being made: only the flow links us to it
            blind = away and not flow                      # after a break in the recording the camera can be anywhere, and one floor looks like another
            if blind: self.jumped = True
            if not self.lost and self.relocalise and not flow and (blind or not fine):
                self.lost, fine = True, fine and not blind
                if self.last: self.here.places.add(*self.last[:3], self.poses[self.last[3]], self.last[3])      # the last good view is the likeliest to be seen again
            hint, self.seen = self.seen, None
            if hint and hint[0] >= self.since:                 # a place was recognised a few images ago: carry it on to now
                k, there, matches, sec = hint; there = there @ np.linalg.inv(self.poses[k]) @ (pose if fine else guess); off = np.linalg.norm(there[:3, 3] - pose[:3, 3])
                there, sec = self._resolve(there, sec); turn = (np.trace(there[:3, :3].T @ pose[:3, :3]) - 1) / 2
                if self.lost or sec != self.sec or off > .05 or turn < np.cos(np.radians(3)):
                    new = self._refine(there, c, d, u, PRIOR[""], lambda: None, sec); P = self.sections[sec].places; near = int(np.argmin([np.linalg.norm(X[:3, 3] - there[:3, 3]) + np.linalg.norm(X[:3, :3] - there[:3, :3]) for X in P.poses]))
                    self.trace.append((i, k, self.sec, sec, matches, P.when[near], np.linalg.inv(P.poses[near]) @ there, new[4], new[1], self.lost))
                    sure = new[2] and new[1] > .5
                    if not new[2] and new[1] > .85 and possible(new[4], .30, 8) and (sec != self.sec or self.lost_for > 15):         # far things are recognised less exactly: accept if the map then fits very well
                        T = there @ new[4]; U, _, Vt = np.linalg.svd(T[:3, :3]); T[:3, :3] = U @ Vt; new, sure = (T, new[1], True, *new[3:]), True
                    if self.lost and not sure and matches >= 150 and self.blind >= i - k: new, sure = (there, new[1], True, *new[3:]), True      # hundreds of matches need no confirmation by a map that may be wrong here
                    if sec != self.sec and new[1] <= .85: sure = sure and self.lost       # joining maps needs a very good fit
                    if sec != self.sec and not sure: self.sightings.append((i, self.sec, sec, round(new[1], 2), "map disagrees"))
                    if sure and (self.lost or sec != self.sec or new[1] > share - .1):
                        if sec != self.sec and not self.lost: self._propose(i, sec, new, pose, view, c, d)
                        else:
                            if self.lost:
                                if sec == self.sec: self.hops.append((i, new[0] @ np.linalg.inv(pose), self.missed <= 3 and not self.jumped))      # found where the map says, not where we thought
                                self._back(i, matches); self.sec = sec
                            else: self.fixed.append((i, float(np.linalg.norm(new[0][:3, 3] - pose[:3, 3])))); self.since = i
                            pose, share, fine, view = new[:4]
            if self.lost:                                      # the other way back: the map keeps explaining what we see
                self.steady = self.steady + 1 if fine and flow and share > .6 else 0
                if self.steady >= 3 and self.wanted is None and not self.jumped: self._back(i, 0)
            self.blind = self.blind + 1 if self.lost and flow else 0 if not self.lost else self.blind
            if self.lost and self.wanted in self.sections:     # the new section is ready
                k = self.wanted_at; new = self._refine(pose, c, d, u, PRIOR[""], lambda: None, self.wanted)
                if new[2] and new[1] > .5: self.sec = self.wanted; self._back(i, 0); self.since = k; self.sec_of[k:] = [self.sec] * (i - k); pose, share, fine, view = new[:4]
                else: del self.sections[self.wanted]
                self.wanted, self.blind = None, 0
            elif not self.lost and self.wanted in self.sections: del self.sections[self.wanted]; self.wanted = None
            others = [k for k, x in list(self.sections.items()) if k != self.sec and x.joined is None and k != self.wanted]
            if self.lost or (others and i % 10 == 5 and self.join is None) or (self.recheck and i % 10 == 5):
                where = [self.sec] + others if self.lost else others or [self.sec]
                with self.wake: self.query = i, gray, use, None if self.lost or others else i - 100, where; self.wake.notify_all()
            self.moving = in_front(*view[1:], d) if self.find_people and view and not self.lost else None
            if not (fine and flow): self.slip = i
        lap()
        if len(clock) == 7: self.parts.append(1000 * np.diff(clock))
        self.lost_frames += self.lost; self.lost_for = self.lost_for + 1 if self.lost else 0; self.missed = self.missed + (not flow) if self.lost else 0      # missed: lost images without flow
        if not self.lost: self.last = gray, depth, use, i
        self.poses.append(pose); self.sec_of.append(self.sec); self.recent[i] = depth; self.recent.pop(i - 40, None)
        if not self.lost: self._offer(i, rgb, depth, pose, self.sec)
        elif self.new_after and self.blind >= self.new_after and self.wanted is None and (depth > 0).mean() > .3:
            k = max(self.sections) + 1
            if self.missed <= 15 and not self.jumped: self.hops.append((i + 1, np.eye(4), self.missed <= 3)); self._back(i + 1, -1)      # out of sight for half a second at most: go on in the same map, a loop can correct the rest
            elif self._offer(i, rgb, depth, pose, k): self.wanted, self.wanted_at = k, i
        return Tracked(pose, flow, share, bool(fine), self.lost, self.sec)

    def _resolve(self, pose, sec):
        """The same pose in the section that this one was joined to."""
        while self.sections[sec].joined: into, X = self.sections[sec].joined; pose, sec = X @ pose, into
        return pose, sec

    def _follow_joins(self):
        """Move the path of a section that has just been joined, and go on in the section it went into."""
        with self.wake:
            for k, x in list(self.sections.items()):
                if x.joined and k in self.sec_of:
                    for j, n in enumerate(self.sec_of):
                        if n == k: self.poses[j], self.sec_of[j] = self._resolve(self.poses[j], k)
        if self.join and self.sections[self.join[0]].joined: self.joins.append((len(self.poses), *self.join[:2])); self.join = None
        _, self.sec = self._resolve(np.eye(4), self.sec)

    def _follow_bend(self):
        """A loop was closed: take the corrected map and correct the path with it, both before the next image."""
        if self.swap is None: return
        k, frames, new, snapshot, shift = self.swap; mine = np.array(self.sec_of) == k; P = np.stack(self.poses); P[frames] = shift[0]; P = spread(P, frames, new)
        with self.wake:
            for j in np.nonzero(mine)[0]: self.poses[j] = P[j]
            self.sections[k].snapshot = snapshot; self.sections[k].version += 1; self.bends.append((len(self.poses), *shift[1:]))
            self.seen = self.swap = None; self.seen_from.clear(); self.hops.clear(); self.wake.notify_all()

    def _propose(self, i, sec, new, pose, view, rgb, depth):
        """Another section was recognised from here. Two sightings must agree before the maps are joined."""
        gain = lambda v: self.back.s.exposure(v[0], rgb, (v[2] > .99) & (depth > 0)); colour = gain(view) / gain(new[3])       # map colour there = colour * map colour here
        self.seen_from.append((self.sec, pose, sec, new[0], colour, new[1])); a, b = max(self.sec, sec), min(self.sec, sec); same = []            # the younger section goes into the older one
        for s, P, t, Q, c, share in self.seen_from:        # all sightings of these two, also from before other joins
            (P, s), (Q, t) = self._resolve(P, s), self._resolve(Q, t)
            if {s, t} == {a, b}: same.append((share, Q @ np.linalg.inv(P), c, P) if s == a else (share, P @ np.linalg.inv(Q), 1 / c, Q))
        gaps = [np.linalg.inv(x[1] @ x[3]) @ same[-1][1] @ x[3] for x in same[:-1]]; agree = [x for x, g in zip(same, gaps) if possible(g, .30, 8)] + same[-1:]        # both sections drift, so not too strict
        self.sightings.append((i, self.sec, sec, round(new[1], 2), None if not gaps else round(100 * min(float(np.linalg.norm(g[:3, 3])) for g in gaps), 1)))
        if self.join is None and not self.bending and len(agree) > 1:
            _, X, colour, _ = max(agree, key=lambda x: x[0])
            with self.wake: self.join = self.todo = a, b, X, colour; self.wake.notify_all()

    def _back(self, i, matches):
        self.lost, self.since, self.steady, self.jumped = False, i, 0, False; self.found.append((i, matches))

    def _refine(self, guess, rgb, depth, use, prior, lap, sec=None):
        """Draw the map from the guess and align the image with it: pose, inlier share, plausible?, (drawn image, depth, alpha)."""
        scene = self.sections[self.sec if sec is None else sec].snapshot                              # held until align() has waited for the GPU, or its memory could be reused too early
        im, z, al = self.back.s.render(torch.tensor(np.linalg.inv(guess), dtype=torch.float32, device="cuda"), scene=scene); lap()
        model = Model(im, z, al, self.K, native=True); lap()
        T, share = align(model, rgb, depth, use, prior=prior, n_eff=self.n_eff, native=True); lap()
        fine = share > .3 and possible(T)
        if prior is PRIOR["pose"] and self.doubt: T = part_of(T, np.clip((share - self.doubt[0]) / (self.doubt[1] - self.doubt[0]), 0, 1))      # a map that fits badly must not overrule a good optical flow
        pose = guess @ T if fine else guess.copy(); U, _, Vt = np.linalg.svd(pose[:3, :3]); pose[:3, :3] = U @ Vt
        return pose, share, fine, (im, z, al), T

    def _offer(self, i, rgb, depth, pose, sec):
        """Hand an image to the map thread if it is free (True), otherwise only to the people thread."""
        with self.wake:
            if i - self.last_key >= self.every and not self.busy:
                self.busy, self.last_key = True, i
                if self.find_people: self.key = (i, rgb, depth, pose, sec)
                else: self.job = (i, rgb, depth, None, pose, sec)
                self.wake.notify_all(); return True
            if self.find_people and not self.quick: self.newest = (i, rgb); self.wake.notify_all()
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
                kind, x = self._take("todo", "bend", "job")
                if kind is None: return
                t = time.perf_counter()
                if kind == "todo": self._join(*x); stream.synchronize(); self.sections[x[1]].version += 1; self.sections[x[0]].joined = x[1], x[2]; continue
                if kind == "bend":
                    self._bend(stream, *x)
                    with self.wake: self.busy = self.bending = False; self.wake.notify_all()
                    continue
                i, rgb, depth, mask, pose, k = x
                with self.wake:                            # the pose may have been corrected since
                    if k in self.sections: pose, k = self._resolve(self.poses[i], self.sec_of[i])
                if k in self.sections: sec = self.sections[k]
                else: sec = self.make(); sec.snapshot = {}
                if self._extend(sec, i, rgb, depth, mask, pose):
                    stream.synchronize(); sec.snapshot = sec.back.s.map; sec.version += 1; self.sections[k] = sec; self.map_ms.append(1000 * (time.perf_counter() - t))
                with self.wake: self.busy = False; self.wake.notify_all()

    def _extend(self, sec, i, rgb, depth, mask, pose):
        if ((depth > 0) if mask is None else (depth > 0) & ~mask).sum() < 2000: return False          # covered or far too close: nothing to learn
        sec.back.s.now = i; sec.back.process(rgb, depth, mask, pose); sec.frames.append(i)
        if self.relocalise:
            n = sec.places.add(self._gray(rgb), depth, self.valid if mask is None else self.valid & ~mask, pose, i)
            if self.close_loops:
                last = max(sec.loops.nodes, default=i); hop, trust = None, SLIP if self.slip > last else TRACK * max(1., (sec.loops.depth / 1.5) ** 2); sec.loops.depth = float(np.median(depth[depth > 0]))      # depth noise grows with the square
                if self.since > last:
                    mine = [h for h in list(self.hops) if last < h[0] <= i]; trust = APART
                    if mine and all(h[2] for h in mine): hop, trust = np.eye(4), LOST      # followed all along: the jump was collected error, no motion
                    else: mine = []
                    for h in mine: hop = h[1] @ hop
                sec.loops.add(sec.places, i, n, trust, hop)
                with self.wake: self.unlinked.append((sec, i, True)); self.wake.notify_all()
        return True

    def _loops_loop(self):
        solver = Solver()
        try: self._close_loops(solver)
        finally: solver.close()

    def _close_loops(self, solver):
        with torch.cuda.stream(self.streams["loops"]):
            last = 0.
            while True:
                with self.wake:
                    while not self.stop and not self.unlinked: self.wake.wait()
                    if self.stop: return
                    sec, when, first = self.unlinked.popleft()
                while sec.joined: sec = self.sections[sec.joined[0]]
                k = next((k for k, x in list(self.sections.items()) if x is sec), None)
                if k is None or -1 in sec.frames[:1] or when not in sec.loops.nodes: continue       # loaded maps are left as they are
                t = time.perf_counter(); near = sec.loops.link(sec.places, when, solver); sec.loops.fresh += near
                if first and (not near or when % 20 < 10): sec.loops.fresh += sec.loops.trust_far(sec.places, when, self._fitting(sec, when, sec, sec.loops.far(sec.places, when, solver)))
                if first: self._look_across(k, sec, when, solver)
                if sec.loops.fresh and len(sec.loops.nodes) > 2 and not self.unlinked and time.perf_counter() - last > 1.:
                    last = time.perf_counter()
                    joins = sec.loops.joins; frames, new = sec.loops.solve(sec.places, solver); sec.loops.fresh = 0; old = np.stack([sec.places.poses[sec.loops.nodes[w]] for w in frames]); shift = 100 * float(np.linalg.norm(new[:, :3, 3] - old[:, :3, 3], axis=1).max())
                    self.loop_ms.append(1000 * (time.perf_counter() - t))
                    if shift < 1: continue                 # not worth moving the map for
                    with self.wake:
                        while not self.stop and (self.busy or self.join): self.wake.wait(.05)
                        if self.stop: return
                        if sec.joined or sec.loops.joins != joins: continue       # another map has come in: solve again
                        self.busy = self.bending = True; self.bend = k, frames, old, new, (old, len(sec.loops.links), round(shift, 1)); self.wake.notify_all()
                        while not self.stop and self.bending: self.wake.wait()

    @torch.no_grad()
    def _look_across(self, k, sec, when, solver):
        """Search the other maps for a new keyframe; three sightings that agree join the two maps."""
        for o, x in list(self.sections.items()):
            if x is sec or x.joined or o == self.wanted or not x.loops.nodes or -1 in x.frames[:1]: continue
            found = self._fitting(sec, when, x, sec.loops.far(sec.places, when, solver, x.loops, x.places))
            if not found: continue
            a, b = max(k, o), min(k, o); A, B = self.sections[a], self.sections[b]                         # the younger one goes into the older one
            self.across += [(a, b, when, w, T, s) if a == k else (a, b, w, when, np.linalg.inv(T), s) for w, T, s in found]; mine = [y[2:] for y in self.across if y[:2] == (a, b) and y[2] in A.loops.nodes and y[3] in B.loops.nodes]
            seen = [(i, j, T, A.places.poses[A.loops.nodes[i]], B.places.poses[B.loops.nodes[j]]) for i, j, T, _ in mine]; same = agreeing(seen)
            if not same: continue
            i, j, T, P, Q = min((seen[n] + (mine[n][3],) for n in same), key=lambda x: x[-1])[:-1]; X = Q @ T @ np.linalg.inv(P); colour = self._gain(A, i, P) / self._gain(B, i, X @ P, A)      # map colour there = colour * map colour here
            with self.wake:
                if self.join or self.stop or A.joined or B.joined: return
                A.loops.links += [(*mine[n], False) for n in same]; self.join = self.todo = a, b, X, colour; self.wake.notify_all()
            self.sightings.append((when, k, o, len(same), "joined by looks")); return

    def _fitting(self, sec, when, other, found):
        """Those recognised places whose depth images fit together."""
        depth = lambda s, w: s.back.s.keyframes[s.frames.index(w)][1]; out = [x for x in found if shapes_agree(depth(sec, when), depth(other, x[0]), x[1], self.K) >= .4]
        self.unfit += len(found) - len(out); return out

    def _gain(self, sec, when, pose, of=None):
        """Colour of a keyframe (of another section, if given) relative to what the map of sec shows from there."""
        of = of or sec; c, d, *_ = of.back.s.keyframes[of.frames.index(when)]; im, _, al = sec.back.s.render(torch.tensor(np.linalg.inv(pose), dtype=torch.float32, device="cuda"), scene=sec.snapshot)
        g = sec.back.s.exposure(im, c, (al > .99) & (d > 0)); torch.cuda.current_stream().synchronize(); return g

    @torch.no_grad()
    def _bend(self, stream, k, frames, old, new, shift):
        """Move everything in section k with the keyframe it came from, then let the tracker switch over."""
        sec = self.sections[k]; fix = new @ np.linalg.inv(old); at = lambda w: np.clip(np.searchsorted(frames, w, "right") - 1, 0, None); F_ = torch.tensor(fix, dtype=torch.float32, device="cuda"); g = sec.back.s.map
        j = (torch.searchsorted(torch.tensor(frames, device="cuda"), g["born"], right=True) - 1).clamp(min=0); sec.back.s.map = g | dict(xyz=torch.einsum("nij,nj->ni", F_[j, :3, :3], g["xyz"]) + F_[j, :3, 3])
        sec.back.s.keyframes = [(c, d, w @ torch.linalg.inv(F_[at(n)]), u, gain) for n, (c, d, w, u, gain) in zip(sec.frames, sec.back.s.keyframes)]
        with sec.places.lock:
            for n, w in enumerate(sec.places.when): X = fix[at(w)]; sec.places.points[n] = sec.places.points[n] @ X[:3, :3].T + X[:3, 3]; sec.places.poses[n] = X @ sec.places.poses[n]
        stream.synchronize()
        with self.wake:
            self.swap = k, frames, new, sec.back.s.map, shift
            while self.swap is not None and not self.stop: self.wake.wait()

    @torch.no_grad()
    def _join(self, a, b, X, colour):
        """Put section a into section b. Round Gaussians only need their centres moved."""
        old, new = self.sections[a], self.sections[b]; T = torch.tensor(X, dtype=torch.float32, device="cuda"); g, m = old.back.s.map, new.back.s.map
        g = g | dict(xyz=g["xyz"] @ T[:3, :3].T + T[:3, 3], rgb=g["rgb"] * colour); new.back.s.map = {k: torch.cat([m[k], g[k]]) for k in m}
        new.back.s.keyframes += [(c, d, w @ torch.linalg.inv(T), u, gain / colour) for c, d, w, u, gain in old.back.s.keyframes]; new.frames += old.frames; n = len(new.places.points)
        for P, bits, when, pose in zip(old.places.points, old.places.bits, old.places.when, old.places.poses): new.places.put(P @ X[:3, :3].T + X[:3, 3], bits, when, X @ pose)
        new.loops.absorb(old.loops, n)
        with self.wake: self.unlinked.extend((new, w, False) for w in old.loops.nodes); self.wake.notify_all()
        new.snapshot = new.back.s.map

    def close(self):
        with self.wake: self.stop = True; self.wake.notify_all()
        for t in self.threads:
            if t.ident: t.join(30)
