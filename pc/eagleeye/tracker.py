"""Floor tracks per label: a Kalman filter on (x, z) that weighs each placement by how sure it is along and across the
camera's line of sight, a short hold through missed detections, and what each track has learned about its object."""
import itertools
from collections import deque
from dataclasses import dataclass, field, replace

import numpy as np

ACCEL = {"person": 2.0}  # m/s^2, how hard a label can change speed
DEFAULT_ACCEL = 0.05     # furniture
JOIN_SIGMA = 3.0         # an observation this close, in sigmas, belongs to the track
MISFIT, MISFIT_FRAMES = 3.0, 3
DEFAULT_COV = np.eye(2) * 0.05**2
RESTART_COV = np.eye(2) * 0.1**2
SAMPLES = 30
PATH = 40                # updates a track remembers its place at: 1.5 s with three cameras
BOX_TAU_S = 0.25          # how fast a box follows a changing body
UNKNOWN_SIGMA_M = 5.0     # an observation less sure than this along an axis says nothing about it


@dataclass
class Placement:
    pos: np.ndarray                           # on the floor, house frame
    cov: np.ndarray                           # (2, 2) over (x, z)
    sample: float | np.ndarray | None = None  # what this frame taught us about the person or object
    approx: bool = False                      # the distance is a guess: real size unknown, or two distances fit
    anchor: tuple[float, float] | None = None  # new (contact distance, full width) to compare later frames with
    box: np.ndarray | None = None              # (2, 3) lowest and highest corner from pos; None: the label's usual size


@dataclass
class Obs:
    label: str
    score: float
    pos: np.ndarray
    cov: np.ndarray | None = None  # None: 5 cm in every direction
    sample: float | np.ndarray | None = None
    approx: bool = False
    anchor: tuple[float, float] | None = None
    track: "Track | None" = None   # the track it was placed with; None: the nearest
    box: np.ndarray | None = None
    camera: str = ""


_keys = itertools.count(1)


def first_cov(label, cov) -> np.ndarray:
    """(4, 4) covariance of a new track: standing, as far as anyone knows."""
    P = np.zeros((4, 4))
    P[:2, :2], P[2:, 2:] = cov, np.eye(2) * ACCEL.get(label, DEFAULT_ACCEL) ** 2
    return P


def _median(samples):
    return np.median(np.array(samples), axis=0) if samples else None


@dataclass(eq=False)  # each is someone: never the same as another with equal numbers
class Track:
    label: str
    score: float
    pos: np.ndarray             # house frame, at time t
    vel: np.ndarray             # (x, z) m/s
    P: np.ndarray               # (4, 4) covariance of x, z and their speeds
    t: float                    # last update
    samples: deque = field(default_factory=lambda: deque(maxlen=SAMPLES))
    approx: bool = False
    anchor: tuple[float, float] | None = None
    box: np.ndarray | None = None
    misses: int = 0             # updates in a row that didn't fit, all off to the same side
    off: np.ndarray = field(default_factory=lambda: np.zeros(2))  # how far off the last update was
    handled: float = -np.inf    # when the last picture of it was handled, which for a late camera is long after t
    seen: dict[str, float] = field(default_factory=dict)  # camera -> when its last picture of this was handled
    own: dict[str, deque] = field(default_factory=dict)  # camera -> its own last (t, x, z)
    sure: float = -np.inf       # when the last picture that placed it without a guess was handled
    number: int = 0             # several.People's; 0: not shown yet
    key: int = field(default_factory=lambda: next(_keys))  # never used twice
    path: deque = field(default_factory=lambda: deque(maxlen=PATH))  # (t, x, z) after each update, for late positions

    def learned(self):
        """Median of what the track's frames taught us (a head height, a size correction, a width profile), or None."""
        return _median(self.samples)

    def display_label(self) -> str:
        return f"{self.label} (approx)" if self.approx else self.label

    def predict(self, t) -> np.ndarray:
        """Where it is at time t, or was: a walker may have turned since, so the past is remembered, not worked out."""
        p = self.pos.copy()
        if t < self.t and self.path and t >= self.path[0][0]:
            ts, xs, zs = np.array(self.path).T
            p[0], p[2] = np.interp(t, ts, xs), np.interp(t, ts, zs)
            return p
        p[[0, 2]] += self.vel * (t - self.t)
        return p

    def sure_vel(self) -> np.ndarray:
        """The speed, less the more doubtful it is: noise must not move the box of someone who stands still."""
        return self.vel * max(0.0, 1 - np.trace(self.P[2:, 2:]) / max(self.vel @ self.vel, 1e-9))

    def _predicted_cov(self, t) -> np.ndarray:
        dt = t - self.t
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        G = np.vstack([np.eye(2) * dt * dt / 2, np.eye(2) * dt])
        return F @ self.P @ F.T + G @ G.T * ACCEL.get(self.label, DEFAULT_ACCEL) ** 2

    def sigmas(self, pos, cov, t) -> float:
        """How many standard deviations an observation is from where the track should be."""
        r = np.asarray(pos, float)[[0, 2]] - self.predict(t)[[0, 2]]
        return float(np.sqrt(r @ np.linalg.solve(self._predicted_cov(t)[:2, :2] + cov, r)))

    def update(self, pos, cov, t) -> None:
        """t may be older than the track, from a camera whose video arrives later: the position is moved along with the
        track to its time, and counts for less by what the track may have done since."""
        if t < self.t:
            pos, late = np.array(pos, float), self.t - t
            pos[[0, 2]] += (self.pos - self.predict(t))[[0, 2]]
            cov, t = cov + np.eye(2) * (ACCEL.get(self.label, DEFAULT_ACCEL) / 2 * late**2) ** 2, self.t
        P, pred = self._predicted_cov(t), self.predict(t)
        off, last = np.asarray(pos, float)[[0, 2]] - pred[[0, 2]], self.off
        if self.sigmas(pos, cov, t) <= MISFIT:
            self.misses = 0
        else:  # noise jumps from side to side; a moved object stays off to one side
            self.misses = self.misses + 1 if off @ last > 0 else 1
        self.off = off
        # Along and across the line of sight are filtered independently: with the distance barely known, their
        # correlation would turn every small sideways shift into a large change of distance.
        var, own = np.linalg.eigh(cov)
        axes = np.kron(np.eye(2), own)  # the observation's own axes, for position and speed
        P = axes @ (axes.T @ P @ axes * np.tile(np.eye(2), (2, 2))) @ axes.T
        if self.misses >= MISFIT_FRAMES:  # it really moved: forget how sure we were of the old place
            P[:2, :2] += np.eye(2)
            self.misses = 0
        gain = P[:, :2] @ np.linalg.inv(P[:2, :2] + cov)
        step = gain @ off
        self.pos, self.vel = pred, self.vel + step[2:]
        self.pos[[0, 2]] += step[:2]
        self.pos[1] = pos[1]
        self.P, self.t = (np.eye(4) - gain @ np.eye(2, 4)) @ P, t
        known = own[:, var < UNKNOWN_SIGMA_M**2]
        self.vel = known @ known.T @ self.vel  # an old speed must not carry it along an axis nobody observes
        if self.path and self.path[-1][0] == t:
            self.path.pop()
        self.path.append((t, self.pos[0], self.pos[2]))


    def split(self, camera: str) -> "Track":
        """Takes one camera's positions out of this track and returns them as another: they are someone else."""
        other = replace(self, samples=deque(maxlen=SAMPLES), anchor=None, number=0, key=next(_keys),
                        own={camera: self.own.pop(camera)}, seen={camera: self.seen.pop(camera)})
        other.handled, self.handled = other.seen[camera], max(self.seen.values())
        for tr in (self, other):
            tr._restart()
        return other

    def _restart(self) -> None:
        """Follows its cameras' own positions once more."""
        points = sorted(p for own in self.own.values() for p in own)
        self.path, self.misses, self.off = deque(maxlen=PATH), 0, np.zeros(2)
        t, x, z = points[0]
        self.pos, self.vel, self.P, self.t = np.array([x, self.pos[1], z]), np.zeros(2), first_cov(self.label, RESTART_COV), t
        for t, x, z in points:
            self.update(np.array([x, self.pos[1], z]), RESTART_COV, t)


class Tracker:
    def __init__(self, gate_m=1.0, hold_s=1.0, memory: dict[str, deque] | None = None, meet_m: float | None = None):
        """meet_m: the gate for a camera that has not seen the track lately; None: the same."""
        self.gate, self.hold, self.meet = gate_m, hold_s, gate_m if meet_m is None else meet_m
        self.tracks: list[Track] = []
        self.now = -np.inf  # the newest time seen
        self.clock = -np.inf  # when the last picture was handled; holds count from this, or late cameras' tracks never live
        # samples of the last track of each label, so a chair's width survives its track; people differ too much
        self.memory = {} if memory is None else memory

    def learned(self, label: str, track: Track | None):
        own = None if track is None else track.learned()
        return own if own is not None else _median(self.memory.get(label))

    def _distance(self, tr, pos, cov, t, camera) -> float | None:
        """Sigma distance if the observation may join the track, else None."""
        s, off = tr.sigmas(pos, cov, t), np.asarray(pos, float)[[0, 2]] - tr.predict(t)[[0, 2]]
        if self.clock - tr.seen.get(camera, -np.inf) <= self.hold:
            return s if np.linalg.norm(off) <= self.gate or s <= JOIN_SIGMA else None
        # a camera meets this track: only its own doubt counts, or a fast track would take in whoever is near
        return s if np.linalg.norm(off) <= self.meet or np.sqrt(off @ np.linalg.solve(cov, off)) <= JOIN_SIGMA else None

    def place(self, t, items, camera="", late=0.0) -> list[tuple[Placement | None, Track | None]]:
        """Per (label, place) item its placement and the track it belongs to. place(track) is the Placement under that
        track's assumptions, or None: what a track has learned can move the position by metres, so each is tried with
        its own. Each track is claimed once, first by items that show what they stand on; the rest get place(None).
        late: how long before it is handled the picture was taken, beyond what is usual."""
        tries = []
        for i, (label, place) in enumerate(items):
            for k, tr in enumerate(self.tracks):
                p = place(tr) if tr.label == label and max(t + late, self.clock) - tr.handled <= self.hold else None
                if p is not None and (d := self._distance(tr, p.pos, p.cov, t, camera)) is not None:
                    tries.append((p.sample is None, d, i, k, p))
        out, used = {}, set()
        for _, _, i, k, p in sorted(tries, key=lambda x: x[:4]):
            if i not in out and k not in used:
                out[i] = p, self.tracks[k]
                used.add(k)
        return [out[i] if i in out else (place(None), None) for i, (_, place) in enumerate(items)]

    def update(self, t, obs: list[Obs], late=0.0) -> list[Track]:
        """The tracks after this picture, at the newest time seen. t may be older than the last one."""
        self.now, self.clock = max(self.now, t), max(self.clock, t + late)
        covs = [DEFAULT_COV if o.cov is None else o.cov for o in obs]
        pairs = sorted((d, oi, ti) for oi, o in enumerate(obs) for ti, tr in enumerate(self.tracks)
                       if tr.label == o.label and (o.track is None or o.track is tr) and (d := self._distance(tr, o.pos, covs[oi], t, o.camera)) is not None)
        track_of, used = {}, set()
        for _, oi, ti in pairs:
            if oi not in track_of and ti not in used:
                track_of[oi] = self.tracks[ti]
                used.add(ti)
        for oi, o in enumerate(obs):
            tr = track_of.get(oi)
            if tr is None:
                tr = Track(o.label, o.score, np.array(o.pos, float), np.zeros(2), first_cov(o.label, covs[oi]), t)
                tr.path.append((t, tr.pos[0], tr.pos[2]))
                self.tracks.append(tr)
            else:
                if tr.box is not None and o.box is not None:
                    o.box = tr.box + (1 - np.exp(min(tr.t - t, 0) / BOX_TAU_S)) * (o.box - tr.box)
                tr.update(o.pos, covs[oi], t)
            tr.score, tr.approx = o.score, o.approx
            tr.handled = tr.seen[o.camera] = self.clock
            own = tr.own.setdefault(o.camera, deque(maxlen=PATH))
            if own and own[-1][0] >= t:  # its delay was corrected: the old times mean nothing any more
                own.clear()
            own.append((t, o.pos[0], o.pos[2]))
            if not o.approx:
                tr.sure = self.clock
            tr.anchor = o.anchor or tr.anchor
            tr.box = tr.box if o.box is None else o.box
            if o.sample is not None:
                tr.samples.append(o.sample)
                if o.label != "person":
                    self.memory[o.label] = tr.samples
        self.tracks = [tr for tr in self.tracks if self.clock - tr.handled <= self.hold]
        return sorted((replace(tr, pos=tr.predict(self.now)) for tr in self.tracks), key=lambda tr: -tr.score)
