"""The people all cameras see: one shared tracker that takes each camera's delay off, joins doubles and numbers people."""
from dataclasses import replace
from itertools import combinations
from typing import Callable

import numpy as np

from eagleeye.delay import HEADSET, DelayFinder
from eagleeye.tracker import Obs, Placement, Track, Tracker

MEET_M = 0.6  # a position joins a track its camera has not seen lately this near: it may well be someone else's
MERGE_M, MERGE_S = 0.4, 1.0  # two tracks this near for this long are one person, unless one picture showed both
DOUBT_M, DOUBT_S = 2.0, 1.0  # a new track this near another is shown once the other has gone on this long beside it
PART_M, PART_S = 0.6, 1.0  # one track whose cameras see it this far apart for this long is two people
SURE_M = 0.5  # only places at least this sure help to find a delay
CARRY_S = 0.6  # a box is carried on at the last known speed this long at most: people turn
GLIDE_S = 0.3  # someone not seen for this long is not moved on by the headset either
SURE_S = 1.0  # a sure placement counts this long over other cameras' approximate ones
REMEMBER_S, REACH_M_S, REACH_M = 5.0, 1.5, 0.5  # someone gone is known again this long, this far from where they were

Place = Callable[[Track | None], Placement | None]


def _gap(a: Track, b: Track, t) -> float:
    return float(np.linalg.norm((a.predict(t) - b.predict(t))[[0, 2]]))


def _at(path, t) -> np.ndarray | None:
    """Where a camera saw someone at time t; None before and after its path."""
    ts, xs, zs = np.array(path).T
    return np.array([np.interp(t, ts, xs), np.interp(t, ts, zs)]) if ts[0] <= t <= ts[-1] else None


class People:
    def __init__(self):
        self.tracker = Tracker(meet_m=MEET_M)
        self.late: dict[str, float] = {}  # s a camera's pictures are later than the least late one's, set by hand
        self.known: dict[str, float] = {}  # s from the moment itself to the arrival of its picture: saved, or found now
        self.finder = DelayFinder()       # ... and found, for the others
        self._near: dict[frozenset, float] = {}  # keys of two tracks -> since when they are near each other
        self._both: dict[frozenset, float] = {}  # ... -> when one picture last showed both
        self._doubt: dict[int, tuple[float, list[Track]]] = {}  # track not shown yet -> its start, whom it may be
        self._apart: dict[tuple[int, str, str], float] = {}  # track, two cameras -> since when they place it apart
        self._gone: list[Track] = []  # numbered people out of everyone's view for a short while

    def picture(self, camera: str, t: float, found: list[tuple[float, Place]]) -> list[Track]:
        """Takes one picture's people, as (score, place) each; returns everyone, where they are at the newest time."""
        self.known |= self.finder.total()
        delays, arrival, tr = self.delays(), t, self.tracker
        late = (self.finder.late() | {c: d - min(delays.values()) for c, d in delays.items()} | self.late).get(camera, 0.0)
        t -= late
        tracks = list(tr.tracks)
        before = {k.key for k in tracks}
        placed = tr.place(t, [("person", place) for _, place in found], camera, late)
        tr.update(t, [Obs("person", score, p.pos, p.cov, p.sample, p.approx, p.anchor, of, p.box, camera)
                      for (score, _), (p, of) in zip(found, placed) if p is not None], late)
        only = placed[0][0] if len(placed) == 1 else None
        sure = only is not None and np.linalg.eigvalsh(only.cov)[-1] <= SURE_M**2
        self.finder.add(camera, arrival, only.pos[[0, 2]] if sure else None)
        here = [k for k in tr.tracks if k.seen.get(camera) == tr.clock]
        self._both |= {frozenset((a.key, b.key)): tr.now for a, b in combinations(here, 2)}
        for new in (k for k in tr.tracks if k.key not in before):
            self._doubt[new.key] = t, [k for k in tr.tracks if k.key in before and _gap(k, new, t) <= DOUBT_M]
        self._part()
        self._join_doubles()
        self._gone = [k for k in self._gone + [k for k in tracks if k not in tr.tracks]
                      if k.number and tr.clock - k.handled <= REMEMBER_S]
        self._settle_doubts()
        return self._as_seen()

    def _as_seen(self) -> list[Track]:
        return self._shown(lambda k: k.predict(min(self.tracker.now, k.t + CARRY_S)))

    def _shown(self, pos: Callable[[Track], np.ndarray]) -> list[Track]:
        return sorted((replace(k, pos=pos(k)) for k in self.tracker.tracks if k.number), key=lambda k: k.number)

    def ahead(self, now: float) -> list[tuple[Track, np.ndarray]]:
        """Everyone where they are at `now`, by the clock of the arrivals, not where the pictures show them; and the
        speed (x, z) to move them on with until the next picture. As picture() has it while no delay is known."""
        tr, delays = self.tracker, self.delays()
        if not delays:
            return [(k, np.zeros(2)) for k in self._as_seen()]
        old = min(delays.values())  # the tracker's times are this much later than the moments themselves

        def pos(k):
            return k.pos + np.insert(k.sure_vel(), 1, 0.0) * np.clip(now + old - k.t, 0, CARRY_S)
        return [(k, k.sure_vel() if tr.clock - k.handled <= GLIDE_S else np.zeros(2)) for k in self._shown(pos)]

    def delays(self) -> dict[str, float]:
        """How late each camera's pictures are, where it is known. The difference between two cameras that is seen now
        counts for more than the saved ones: a delay can change when the video reconnects."""
        out = dict(self.known)
        for group in self.finder.groups():
            if shifts := [self.known[c] - late for c, late in group.items() if c in self.known]:
                shift = max(float(np.median(shifts)), 0.0)
                out |= {c: late + shift for c, late in group.items() if c != HEADSET}
        return out

    def label(self, track: Track) -> str:
        sure = not track.approx or self.tracker.clock - track.sure <= SURE_S
        return f"person {track.number}" + ("" if sure else " (approx)")

    @property
    def note(self) -> str:
        """What is wrong between the cameras, if anything."""
        return next((f"{a} and {b} disagree by {far * 100:.0f} cm: scan the room again".replace("_", " ")
                     for a, b, far in self.finder.apart()), "")

    def _free_number(self) -> int:
        used = {k.number for k in self.tracker.tracks + self._gone}
        return next(n for n in range(1, len(used) + 2) if n not in used)

    def _seen_together(self, a: Track, b: Track) -> bool:
        return self.tracker.now - self._both.get(frozenset((a.key, b.key)), -np.inf) <= MERGE_S

    def _part(self) -> None:
        """Two people who were too close to tell apart, each seen by another camera, share a track: after they part it
        jumps between them. Then the second camera's person gets a track of their own."""
        apart = {}
        for k in list(self.tracker.tracks):
            for a, b in combinations(sorted(k.own), 2):
                t = min(k.own[a][-1][0], k.own[b][-1][0])  # both have been past this
                pa, pb = _at(k.own[a], t), _at(k.own[b], t)
                if pa is None or pb is None or np.hypot(*(pa - pb)) <= PART_M:
                    continue
                since = apart[k.key, a, b] = self._apart.get((k.key, a, b), t)
                if t - since >= PART_S:
                    del apart[k.key, a, b]
                    self.tracker.tracks.append(other := k.split(b))
                    self._doubt[other.key] = t, []  # no doubt at all: gets a number now
                    break
        self._apart = apart

    def _join_doubles(self) -> None:
        now, near = self.tracker.now, {}
        for a, b in combinations(self.tracker.tracks, 2):
            pair = frozenset((a.key, b.key))
            if _gap(a, b, min(a.t, b.t)) <= MERGE_M:  # when both were seen: a late camera's track is carried too far
                near[pair] = self._near.get(pair, now)
                if now - near[pair] >= MERGE_S and not self._seen_together(a, b):
                    self._merge(a, b)
                    break  # the next picture sees to any other pair
        self._near = near

    def _merge(self, a: Track, b: Track) -> None:
        """The track seen last goes on, with the lower number and what both have learned."""
        keep, drop = (a, b) if a.t >= b.t else (b, a)
        keep.own = drop.own | keep.own
        keep.seen = {c: max(k.seen.get(c, -np.inf) for k in (a, b)) for c in a.seen | b.seen}
        self._take_over(keep, drop)
        self.tracker.tracks = [k for k in self.tracker.tracks if k is not drop]

    def _take_over(self, keep: Track, old: Track) -> None:
        keep.number = min((n for n in (keep.number, old.number) if n), default=0)
        keep.samples.extend(list(old.samples)[:keep.samples.maxlen - len(keep.samples)])
        keep.sure = max(keep.sure, old.sure)
        old.number = 0
        if keep.number:
            self._doubt.pop(keep.key, None)

    def _settle_doubts(self) -> None:
        """Shows a new track once it can't be one that was there before; if that one ends instead, it was the same person."""
        tracks = {k.key: k for k in self.tracker.tracks}
        self._doubt = {key: doubt for key, doubt in self._doubt.items() if key in tracks}
        for key, (start, others) in list(self._doubt.items()):
            new, open_ = tracks[key], []
            for old in others:
                if old.key not in tracks:
                    if old.number and not new.number:  # not merged into another
                        self._take_over(new, old)
                elif not self._seen_together(old, new) and (
                        old.t - start < DOUBT_S or frozenset((old.key, key)) in self._near):
                    open_.append(old)
            if not new.number:
                self._doubt[key] = start, open_
        back = {key: [g for g in self._gone if g.number and self._in_reach(g, tracks[key], start)]
                for key, (start, _) in self._doubt.items()}
        for key, (_, open_) in list(self._doubt.items()):
            if not open_:
                who = back[key]
                if len(who) == 1 and sum(who[0] in others for others in back.values()) == 1:  # nobody else is meant
                    self._take_over(tracks[key], who[0])
                else:
                    tracks[key].number = self._free_number()
                    del self._doubt[key]
        self._gone = [g for g in self._gone if g.number]

    @staticmethod
    def _in_reach(gone: Track, new: Track, start: float) -> bool:
        _, x, z = new.path[0]
        return np.hypot(x - gone.pos[0], z - gone.pos[2]) <= REACH_M + REACH_M_S * max(start - gone.t, 0.0)
