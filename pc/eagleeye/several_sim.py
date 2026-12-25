"""Simulated room with several cameras: is a person one box, in the right place, with the same number? Positions are made
up, not pictures; no camera, graphics card or headset needed.

    python -m eagleeye.several_sim [--check]
"""
import argparse
import sys
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from eagleeye.several import People
from eagleeye.tracker import Placement

CAMERAS = np.array([(0, -2.6), (2.6, 0), (0, 2.6)])  # (x, z), all looking at the middle of the room
FPS, SECONDS, SETTLED_S, SEEN_S = 5, 20.0, 3.0, 0.5
JITTER_S = 0.1  # a picture arrives up to this much later than its camera's delay
ACROSS_M, ALONG_M, ALONG_SHARE = 0.03, 0.03, 0.03  # noise of one position; the last is a share of the distance
OFF_ACROSS_M, OFF_ALONG_M = 0.02, 0.06  # how far off a camera is all the time

Path = Callable[[float], tuple[float, float]]


def circle(t, speed=1.5, r=1.2):
    return r * np.sin(speed * t / r), r * np.cos(speed * t / r)


def line(t, speed=1.5, z=0.3, half=1.5):
    """Back and forth along x, turning on the spot."""
    s = speed * t % (4 * half)
    return (s if s < 2 * half else 4 * half - s) - half, z


@dataclass
class Case:
    people: Callable[[int], list[Path]]  # seed -> where everyone is at a time
    delays: tuple[float, ...] = (0.5, 1.0)
    sees: Callable[[int, int, float], bool] = lambda camera, person, t: True
    targets: dict[str, float] = field(default_factory=dict)
    find_s: float = 0.0  # the delays are not given; they must be found in this time
    settled_s: float = SETTLED_S  # measured from here on


def walker(seed):
    return [circle if seed % 2 else line]


def side_by_side(seed):
    return [lambda t: line(t, z=-0.5), lambda t: line(t, z=0.5)]


ONE_BOX = {"twice": 0.01, "renumbered": 0.0}
CASES = {
    "one": Case(walker, (0.5,), targets={"median": 0.12}),
    "two": Case(walker, targets={"median": 0.12, **ONE_BOX}),
    "three": Case(walker, (0.5, 1.0, 0.7), targets={"median": 0.12, **ONE_BOX}),
    "hidden": Case(walker, sees=lambda c, p, t: c != 0 or not (6 < t < 9 or 13 < t < 16),
                   targets={"median": 0.17, **ONE_BOX}),  # 0.10 while both see them; a turn seen 0.5 s late can't be known
    "dropout": Case(walker, sees=lambda c, p, t: c != 0 or not 8 < t < 13, targets=ONE_BOX),
    "apart": Case(side_by_side, targets={"merged": 0.0}),
    "one_each": Case(side_by_side, sees=lambda c, p, t: c == p, targets={"merged": 0.0}),
    "crossing": Case(lambda seed: [lambda t: line(t, z=-0.4), lambda t: line(t + 2, z=0.4)], targets={"merged": 0.01}),
    # 2 s in nobody's view between two cameras; meanwhile someone else turns up who must not get the walker's number
    "gap": Case(lambda seed: [lambda t: line(t, half=3.0), lambda t: (0.0, 5.0)], targets={"renumbered": 0.0},
                sees=lambda c, p, t: c == 1 and t > 10.2 if p else (line(t, half=3.0)[0] * (1 if c else -1) > 1.5)),
    # only the camera that is 1 or 1.5 s later than the other sees them
    "late": Case(walker, (0.5, 1.5), sees=lambda c, p, t: c == 1, targets={"merged": 0.0, **ONE_BOX}),
    "later": Case(walker, (0.5, 2.0), sees=lambda c, p, t: c == 1, targets={"merged": 0.0, **ONE_BOX}),
    # each seen by one camera, 0.4 m apart until they part at 5 s
    "parting": Case(lambda seed: [lambda t: line(t, 0.7, z=0.0), lambda t: line(t, 0.7, z=min(1.0, 0.4 + 0.5 * max(t - 5, 0)))],
                    sees=lambda c, p, t: c == p, targets={"merged": 0.01}, settled_s=9.0),
    "finding": Case(walker, find_s=20.0, targets={"median": 0.12, "twice": 0.01}),
}


def _pictures(case: Case, seed: int):
    """(arrival, camera, taken, [(person, position, covariance)]) in the order they arrive."""
    rng, out = np.random.default_rng(seed), []
    people = case.people(seed)
    for c, delay in enumerate(case.delays):
        off = rng.normal(size=2) * [OFF_ACROSS_M, OFF_ALONG_M]
        for t in np.arange(rng.uniform(0, 1 / FPS), case.find_s + SECONDS, 1 / FPS):
            found = []
            for i, path in enumerate(people):
                if not case.sees(c, i, t):
                    continue
                p = np.array(path(t))
                d = np.linalg.norm(p - CAMERAS[c])
                u = (p - CAMERAS[c]) / d
                v = np.array([-u[1], u[0]])
                along = ALONG_M + ALONG_SHARE * d
                z = p + v * (rng.normal() * ACROSS_M + off[0]) + u * (rng.normal() * along + off[1])
                found.append((i, np.array([z[0], 0, z[1]]), np.outer(u, u) * (along**2 + OFF_ALONG_M**2)
                              + np.outer(v, v) * (ACROSS_M**2 + OFF_ACROSS_M**2)))
            out.append((t + delay + rng.uniform(0, JITTER_S), c, t, found))
    return people, sorted(out, key=lambda x: x[0])


def run_case(name: str, seed: int, know_delay=True) -> dict:
    """Median and 95 % error in metres; shares of pictures with a box too many, one too few, or a changed number.
    A person's box is taken to be the nearest one: people passing close by each other count as renumbered now and then."""
    case, people = CASES[name], People()
    if know_delay and not case.find_s:
        people.late = {str(c): d - min(case.delays) for c, d in enumerate(case.delays)}
    paths, pictures = _pictures(case, seed)
    errs, twice, merged, renumbered, first, last_seen = [], [], [], [], {}, {}
    for arrival, c, taken, found in pictures:
        tracks = people.picture(str(c), arrival, [(0.9, lambda track, p=p, cov=cov: Placement(p, cov)) for _, p, cov in found])
        last_seen |= {i: arrival for i, _, _ in found}
        if arrival < max(case.settled_s, case.find_s):
            continue
        there = [i for i, t in last_seen.items() if arrival - t <= SEEN_S]
        now = people.tracker.now - min(case.delays) - JITTER_S / 2  # when the newest picture was taken
        twice.append(len(tracks) > len(paths))
        merged.append(len(tracks) < len(there))
        for i in there:
            gaps = [np.linalg.norm(k.pos[[0, 2]] - paths[i](now)) for k in tracks] or [5.0]
            errs.append(min(gaps))
            number = tracks[int(np.argmin(gaps))].number if tracks else 0
            renumbered.append(first.setdefault(i, number) != number)
    return {"median": float(np.median(errs)), "p95": float(np.percentile(errs, 95)), "twice": float(np.mean(twice)),
            "merged": float(np.mean(merged)), "renumbered": float(np.mean(renumbered))}


def mean_of(rows: list[dict]) -> dict:
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}


def missed(rows: dict[str, dict]) -> list[str]:
    return [f"{name} {k} {r[k]:.2f}, target {limit:.2f}" for name, r in rows.items()
            for k, limit in CASES[name].targets.items() if r[k] > limit]


def main():
    ap = argparse.ArgumentParser(description="People seen by several simulated cameras")
    ap.add_argument("--check", action="store_true", help="exit 1 if a target is missed")
    a = ap.parse_args()
    rows = {name: mean_of([run_case(name, s) for s in range(10)]) for name in CASES}
    print(f"{'':10s}{'median':>8s}{'95 %':>8s}{'twice':>8s}{'merged':>8s}{'renumbered':>12s}")
    for name, r in rows.items():
        print(f"{name:10s}{r['median']:6.2f} m{r['p95']:6.2f} m{r['twice']:8.1%}{r['merged']:8.1%}{r['renumbered']:12.1%}")
    if a.check:
        misses = missed(rows)
        print("\n".join(["targets missed:", *misses]) if misses else "all targets met")
        sys.exit(1 if misses else 0)


if __name__ == "__main__":
    main()
