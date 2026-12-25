"""How much later one camera's pictures arrive than another's, found by comparing the paths they saw of one person walking."""
from collections import deque
from itertools import combinations

import numpy as np

DELAYS = np.arange(-36, 37) * 0.05  # tried, s; answers go to 1.5 s, the rest shows whether a delay stands out
MOST_S, SIDE = 1.5, 6               # 6 steps, 0.3 s, to either side of the answer
ENOUGH_S, SPREAD_M = 8.0, 0.6       # this long seen by both, and this much walked about, the odd picture left out
FIT_M, STANDS_OUT = 0.15, 2 / 3     # the paths fit this well, and this much better than 0.3 s to either side
GAP_S = 0.5                         # a path is not known across a longer gap than this
KEEP_S, SILENT_S, EVERY_S = 20.0, 2.0, 1.0
APART_M = 0.25

Seen = tuple[np.ndarray, np.ndarray]


def _at(ts, xz, q) -> np.ndarray:
    """The path at times q; nan before, after and in gaps."""
    i = np.clip(np.searchsorted(ts, q), 1, len(ts) - 1)
    out = np.c_[np.interp(q, ts, xz[:, 0], np.nan, np.nan), np.interp(q, ts, xz[:, 1], np.nan, np.nan)]
    out[ts[i] - ts[i - 1] > GAP_S] = np.nan
    return out


def fit_delay(a: Seen, b: Seen) -> tuple[float, np.ndarray] | None:
    """a, b: (times (N,), xz (N, 2)) of the same person, nan where unknown. How much later b's pictures are, and how far
    b's places are from a's (x, z); None when the paths can't tell."""
    (ta, za), (tb, zb) = a, b
    if min(len(ta), len(tb)) < 2:
        return None
    lasts = np.minimum(np.diff(tb, prepend=tb[0]), GAP_S)  # how long each of b's pictures stands for
    miss, offs = np.full(len(DELAYS), np.inf), np.zeros((len(DELAYS), 2))
    for i, delay in enumerate(DELAYS):
        there = _at(ta, za, tb - delay)
        ok = np.isfinite(there + zb).all(axis=1)
        if lasts[ok].sum() < ENOUGH_S or min(np.ptp(np.percentile(p[ok], (10, 90), axis=0), axis=0).max() for p in (there, zb)) < SPREAD_M:
            continue
        gap = zb[ok] - there[ok]
        offs[i] = np.median(gap, axis=0)
        miss[i] = np.median(np.linalg.norm(gap - offs[i], axis=1))
    best = int(np.argmin(miss))
    if abs(DELAYS[best]) > MOST_S + 1e-9 or miss[best] > FIT_M:
        return None
    sides = miss[[best - SIDE, best + SIDE]]
    if not np.isfinite(sides).all() or miss[best] > STANDS_OUT * sides.min():
        return None
    return float(DELAYS[best]), offs[best]


class DelayFinder:
    def __init__(self):
        self._seen: dict[str, deque] = {}  # camera -> (arrival, x, z), nan when not exactly one person was seen
        self._fits: dict[tuple[str, str], tuple[float, np.ndarray]] = {}  # the last answer of each pair
        self._now = self._tried = -np.inf

    def add(self, camera: str, t: float, xz) -> None:
        """xz: where the only person in the picture is; None: nobody, several, or not surely placed."""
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
            for a, b in combinations(paths, 2):
                if (fit := fit_delay(paths[a], paths[b])) is not None:
                    self._fits[a, b] = fit

    def forget(self, camera: str) -> None:
        self._seen.pop(camera, None)
        self._fits = {pair: fit for pair, fit in self._fits.items() if camera not in pair}

    def late(self) -> dict[str, float]:
        """How much later than the least late camera's each camera's pictures are; only cameras it is known for."""
        steps = {}
        for (a, b), (delay, _) in self._fits.items():
            steps.setdefault(a, {})[b], steps.setdefault(b, {})[a] = delay, -delay
        out = {}
        for first in steps:
            if first in out:
                continue
            group, todo = {first: 0.0}, [first]
            while todo:  # through any camera two of them share
                a = todo.pop(0)
                for b, delay in steps[a].items():
                    if b not in group:
                        group[b] = group[a] + delay
                        todo.append(b)
            out |= {name: delay - min(group.values()) for name, delay in group.items()}
        return out

    def apart(self) -> list[tuple[str, str, float]]:
        """Pairs of cameras that place the same person further apart than they should, m."""
        return [(a, b, far) for (a, b), (_, off) in self._fits.items() if (far := float(np.linalg.norm(off))) > APART_M]
