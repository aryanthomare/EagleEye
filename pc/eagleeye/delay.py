"""How much later one camera's pictures arrive than another's, found by comparing the paths they saw of one person walking.
The headset is a camera without delay that sees its wearer: against it, a camera's whole delay is found."""
from collections import deque
from itertools import combinations

import numpy as np

HEADSET = "headset"
SIDE = 6                            # steps, 0.3 s, to either side of an answer: they show whether it stands out
DELAYS = np.arange(-30 - SIDE, 30 + SIDE + 1) * 0.05  # tried between two cameras, s; answers go to 1.5 s
HEADSET_DELAYS = np.arange(-SIDE, 60 + SIDE + 1) * 0.05  # ... from the headset to a camera; answers 0 to 3 s
ENOUGH_S, SPREAD_M = 8.0, 0.6       # this long seen by both, and this much walked about, the odd picture left out
FIT_M, STANDS_OUT = 0.15, 2 / 3     # the paths fit this well, and this much better than 0.3 s to either side
GAP_S = 0.5                         # a path is not known across a longer gap than this
KEEP_S, SILENT_S, EVERY_S = 20.0, 2.0, 1.0
APART_M = 0.25
CHANGED_S = 0.2  # what the headset once told of two cameras is too old when the cameras differ from it by this much

Seen = tuple[np.ndarray, np.ndarray]


def _at(ts, xz, q) -> np.ndarray:
    """The path at times q; nan before, after and in gaps."""
    i = np.clip(np.searchsorted(ts, q), 1, len(ts) - 1)
    out = np.c_[np.interp(q, ts, xz[:, 0], np.nan, np.nan), np.interp(q, ts, xz[:, 1], np.nan, np.nan)]
    out[ts[i] - ts[i - 1] > GAP_S] = np.nan
    return out


def fit_delay(a: Seen, b: Seen, delays=DELAYS) -> tuple[float, np.ndarray] | None:
    """a, b: (times (N,), xz (N, 2)) of the same person, nan where unknown. How much later b's pictures are, and how far
    b's places are from a's (x, z); None when the paths can't tell."""
    (ta, za), (tb, zb) = a, b
    if min(len(ta), len(tb)) < 2:
        return None
    lasts = np.minimum(np.diff(tb, prepend=tb[0]), GAP_S)  # how long each of b's pictures stands for
    miss, offs = np.full(len(delays), np.inf), np.zeros((len(delays), 2))
    for i, delay in enumerate(delays):
        there = _at(ta, za, tb - delay)
        ok = np.isfinite(there + zb).all(axis=1)
        if lasts[ok].sum() < ENOUGH_S or min(np.ptp(np.percentile(p[ok], (10, 90), axis=0), axis=0).max() for p in (there, zb)) < SPREAD_M:
            continue
        gap = zb[ok] - there[ok]
        offs[i] = np.median(gap, axis=0)
        miss[i] = np.median(np.linalg.norm(gap - offs[i], axis=1))
    best = int(np.argmin(miss))
    if not SIDE <= best < len(delays) - SIDE or miss[best] > FIT_M:
        return None
    sides = miss[[best - SIDE, best + SIDE]]
    if not np.isfinite(sides).all() or miss[best] > STANDS_OUT * sides.min():
        return None
    return float(delays[best]), offs[best]


class DelayFinder:
    def __init__(self):
        self._seen: dict[str, deque] = {}  # camera -> (arrival, x, z), nan when not exactly one person was seen
        self._fits: dict[tuple[str, str], tuple[float, np.ndarray]] = {}  # the last answer of each pair
        self._now = self._tried = -np.inf

    def add(self, camera: str, t: float, xz) -> None:
        """xz: where the only person in the picture is; None: nobody, several, or not surely placed.
        camera HEADSET: where the wearer's head is."""
        self._now = max(self._now, t)
        self._seen.setdefault(camera, deque()).append((t, *((np.nan, np.nan) if xz is None else xz)))
        for name, seen in list(self._seen.items()):
            if self._now - seen[-1][0] > SILENT_S:
                self.forget(name)
            while seen and self._now - seen[0][0] > KEEP_S:
                seen.popleft()
        if self._now - self._tried >= EVERY_S:
            self._tried = self._now
            paths = {name: (p[:, 0], p[:, 1:]) for name, p in ((n, np.array(s)) for n, s in self._seen.items())}
            new = {(a, b): fit for a, b in combinations(sorted(paths, key=lambda name: name != HEADSET), 2)
                   if (fit := fit_delay(paths[a], paths[b], HEADSET_DELAYS if a == HEADSET else DELAYS)) is not None}
            self._fits |= new
            for (a, b), (delay, _) in new.items():
                of_a, of_b = self._fits.get((HEADSET, a)), self._fits.get((HEADSET, b))
                if of_a and of_b and abs(of_b[0] - of_a[0] - delay) > CHANGED_S:  # a video's delay has changed since
                    self._fits = {pair: fit for pair, fit in self._fits.items()
                                  if pair in new or pair not in ((HEADSET, a), (HEADSET, b))}

    def forget(self, camera: str) -> None:
        self._seen.pop(camera, None)
        self._fits = {pair: fit for pair, fit in self._fits.items() if camera not in pair}

    def groups(self) -> list[dict[str, float]]:
        """Cameras, and maybe the headset, linked by what is known: how much later each is than the least late of them."""
        steps = {}
        for (a, b), (delay, _) in self._fits.items():
            steps.setdefault(a, {})[b], steps.setdefault(b, {})[a] = delay, -delay
        out = []
        for first in steps:
            if any(first in group for group in out):
                continue
            group, todo = {first: 0.0}, [first]
            while todo:  # through any camera two of them share
                a = todo.pop(0)
                for b, delay in steps[a].items():
                    if b not in group:
                        group[b] = group[a] + delay
                        todo.append(b)
            out.append({name: delay - min(group.values()) for name, delay in group.items()})
        return out

    def late(self) -> dict[str, float]:
        """How much later than the least late camera's each camera's pictures are; only cameras it is known for."""
        out = {}
        for group in self.groups():
            cameras = {name: delay for name, delay in group.items() if name != HEADSET}
            out |= {name: delay - min(cameras.values()) for name, delay in cameras.items()}
        return out

    def total(self) -> dict[str, float]:
        """How old each camera's pictures are when they arrive; only cameras it is known for."""
        return {name: max(delay - group[HEADSET], 0.0) for group in self.groups() if HEADSET in group
                for name, delay in group.items() if name != HEADSET}

    def apart(self) -> list[tuple[str, str, float]]:
        """Pairs of cameras that place the same person further apart than they should, m."""
        return [(a, b, far) for (a, b), (_, off) in self._fits.items() if a != HEADSET and (far := float(np.linalg.norm(off))) > APART_M]
