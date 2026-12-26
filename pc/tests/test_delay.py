import numpy as np
import pytest

from eagleeye.delay import HEADSET, DelayFinder, fit_delay
from eagleeye.several import People
from eagleeye.tracker import Placement

CAMERAS = {"a": (0, -2.6), "b": (2.6, 0), "c": (0, 2.6)}
DT = 0.05


def wander(rng, seconds=10, speed=1.2):
    """Walks between random spots, sometimes pausing; (N, 2) places every DT."""
    p, goal, wait = [rng.uniform(-1.4, 1.4, 2)], rng.uniform(-1.4, 1.4, 2), 0
    for _ in range(int(seconds / DT)):
        way = goal - p[-1]
        far = np.linalg.norm(way)
        if wait > 0:
            wait -= DT
            p.append(p[-1])
        elif far < speed * DT:
            goal, wait = rng.uniform(-1.4, 1.4, 2), rng.choice([0, 0, 1.5])
            p.append(p[-1])
        else:
            p.append(p[-1] + way / far * speed * DT)
    return np.array(p)


def look(walk, rng, camera="a", delay=0.0, shift=(0.0, 0.0)):
    """What a camera makes of it at 5 pictures/s: (arrival times, places) with noise and an offset of its own."""
    off = rng.normal(size=2) * [0.02, 0.06]
    taken = np.arange(rng.uniform(0, 0.2), (len(walk) - 1) * DT, 0.2)
    xz = []
    for p in walk[(taken / DT).astype(int)]:
        u = p - CAMERAS[camera]
        d = np.linalg.norm(u)
        u, v = u / d, np.array([-u[1], u[0]]) / d
        xz.append(p + shift + v * (rng.normal() * 0.03 + off[0]) + u * (rng.normal() * (0.03 + 0.03 * d) + off[1]))
    return taken + delay + rng.uniform(0, 0.1, len(taken)), np.array(xz)


def feed(add, looks):
    """All cameras' pictures in the order they arrive."""
    for t, camera, p in sorted(((t, c, p) for c, (ts, ps) in looks.items() for t, p in zip(ts, ps)), key=lambda x: x[0]):
        add(camera, t, p)


def test_delay_from_ten_seconds_of_walking():
    off = []
    for seed in range(20):
        rng = np.random.default_rng(seed)
        delay, walk = rng.uniform(-1, 1), wander(rng, 12)
        fit = fit_delay(look(walk, rng), look(walk, rng, "b", delay))
        if fit is not None:
            off.append(abs(fit[0] - delay))
    assert max(off) <= 0.2 and len(off) >= 18  # never wrong; now and then a walk doesn't tell yet


def test_offset_is_reported():
    rng = np.random.default_rng(1)
    walk = wander(rng, 20)
    _, off = fit_delay(look(walk, rng), look(walk, rng, "b", 0.5, (0.4, 0)))
    assert np.linalg.norm(off - [0.4, 0]) < 0.15  # both cameras are off by some cm of their own


@pytest.mark.parametrize("walk", [np.zeros((400, 2)), np.c_[np.linspace(-6, 6, 400), np.zeros(400)]],
                         ids=["standing still", "one straight walk"])
def test_paths_that_fit_any_delay_say_nothing(walk):
    for seed in range(20):
        rng = np.random.default_rng(seed)
        assert fit_delay(look(walk, rng), look(walk, rng, "b", 0.5)) is None


@pytest.mark.parametrize("apart", [0.0, 1.5], ids=["one person", "two people"])
def test_standing_people_never_give_a_delay(apart):
    """Asked again and again while the paths grow, as the panel does."""
    for seed in range(40):
        rng, finder, answers = np.random.default_rng(seed), DelayFinder(), []
        spot = np.zeros((600, 2))
        feed(lambda *x: (finder.add(*x), answers.append(finder.late())), {"a": look(spot, rng), "b": look(spot, rng, "b", 0.5, (apart, 0))})
        assert not any(answers)


def test_a_found_delay_survives_standing_still():
    for seed in range(10):
        rng, finder = np.random.default_rng(seed), DelayFinder()
        walk = wander(rng, 20)
        walk = np.vstack([walk, np.repeat(walk[-1:], 800, 0)])
        feed(finder.add, {"a": look(walk, rng), "b": look(walk, rng, "b", 0.5)})
        assert finder.late()["b"] == pytest.approx(0.5, abs=0.2)


def test_two_different_people_say_nothing():
    for seed in range(20):
        rng = np.random.default_rng(seed)
        assert fit_delay(look(wander(rng, 20), rng), look(wander(rng, 20), rng, "b")) is None


def test_pictures_with_two_people_are_left_out():
    rng, finder = np.random.default_rng(0), DelayFinder()
    walk = wander(rng, 18)
    times = iter(range(10**6))
    feed(lambda c, t, p: finder.add(c, t, p if next(times) % 60 < 20 else None),  # alone for 2 s of every 6
         {"a": look(walk, rng), "b": look(walk, rng, "b", 0.5)})
    assert finder.late() == {}


def test_three_cameras_share_one_scale():
    rng, finder = np.random.default_rng(3), DelayFinder()
    walk = wander(rng, 20)
    feed(finder.add, {c: look(walk, rng, c, d) for c, d in (("a", 0.2), ("b", 0.9), ("c", 0.5))})
    late = finder.late()
    assert min(late.values()) == 0 and late == pytest.approx({"a": 0, "b": 0.7, "c": 0.3}, abs=0.2)


def test_silent_camera_starts_over():
    rng, finder = np.random.default_rng(3), DelayFinder()
    walk = wander(rng, 20)
    feed(finder.add, {"a": look(walk, rng), "b": look(walk, rng, "b", 0.5)})
    assert "b" in finder.late()
    for i in range(15):
        finder.add("a", 21 + 0.2 * i, None)
    assert "b" not in finder.late()


def test_people_note_names_the_cameras():
    rng, people = np.random.default_rng(1), People()
    walk, cov = wander(rng, 20), np.eye(2) * 0.05**2
    a, b = look(walk, rng), look(walk, rng, "b", 0.5, (0.4, 0))
    assert people.note == ""
    feed(lambda c, t, p: people.picture(c, t, [(0.9, lambda track: Placement(np.array([p[0], 0, p[1]]), cov))]),
         {"living_room": a, "family_room": b})
    start, end = "living room and family room disagree by ", " cm: scan the room again"
    assert people.note.startswith(start) and people.note.endswith(end)
    assert 30 <= int(people.note[len(start):-len(end)]) <= 50
    assert abs(people.finder.late()["family_room"] - 0.5) <= 0.2


def test_guessed_distance_is_not_used():
    rng, people = np.random.default_rng(1), People()
    walk = wander(rng, 20)
    feed(lambda c, t, p: people.picture(c, t, [(0.9, lambda track: Placement(np.array([p[0], 0, p[1]]), np.diag([0.01, 1.0])))]),
         {"a": look(walk, rng), "b": look(walk, rng, "b", 0.5)})
    assert people.finder.late() == {}


# --- the headset: a camera without delay ---
def worn(walk, rng, shift=(0.05, 0.08)):
    """The headset's path at 10 Hz: hardly late, and the head is not quite over the body."""
    taken = np.arange(0, (len(walk) - 1) * DT, 0.1)
    return taken + 0.02, walk[(taken / DT).astype(int)] + shift + rng.normal(0, 0.01, (len(taken), 2))


@pytest.mark.parametrize("delay", [0.3, 0.6, 1.4, 2.0, 2.8])
def test_the_headset_tells_how_late_a_camera_is(delay):
    for seed in range(10):
        rng, finder = np.random.default_rng(seed), DelayFinder()
        walk = wander(rng, 30)
        t, xz = look(walk, rng, delay=delay)
        on = t < 30  # the headset stays on: pictures that arrive after its last pose don't count
        feed(finder.add, {"a": (t[on], xz[on]), HEADSET: worn(walk, rng)})
        assert finder.total() == {"a": pytest.approx(delay + 0.05, abs=0.15)}  # look() adds 0-0.1 s
        assert finder.late() == {"a": 0.0} and finder.apart() == []


def test_a_camera_linked_through_another_is_known_too():
    f = DelayFinder()
    f._fits = {(HEADSET, "a"): (0.5, np.zeros(2)), ("a", "b"): (0.3, np.zeros(2)), ("c", "d"): (0.2, np.zeros(2))}
    assert f.total() == pytest.approx({"a": 0.5, "b": 0.8})
    assert f.late() == pytest.approx({"a": 0.0, "b": 0.3, "c": 0.0, "d": 0.2})


def totals(camera, headset):
    """Everything total() says while the paths grow."""
    finder, out = DelayFinder(), []
    feed(lambda *x: (finder.add(*x), out.append(finder.total())), {"a": camera, HEADSET: headset})
    return [x["a"] for x in out if x]


def test_someone_else_than_the_wearer_says_nothing():
    for seed in range(40):
        rng = np.random.default_rng(seed)
        assert totals(look(wander(rng, 30), rng, delay=0.6), worn(wander(rng, 30), rng)) == []


def test_a_corrected_anchor_while_walking_gives_no_wrong_delay():
    for seed in range(20):
        rng = np.random.default_rng(seed)
        walk = wander(rng, 30)
        t, xz = worn(walk, rng)
        xz[t > 15] += (0.4, 0.3)
        said = totals(look(walk, rng, delay=0.6), (t, xz))
        assert said and np.abs(np.array(said) - 0.65).max() <= 0.2


def test_a_headset_that_lies_still_says_nothing():
    for seed in range(20):
        rng = np.random.default_rng(seed)
        walk = wander(rng, 30)
        assert totals(look(walk, rng, delay=0.6), worn(np.zeros_like(walk), rng)) == []


def test_a_delay_that_changes_while_the_wearer_sits_is_taken_from_the_cameras():
    """First the wearer walks; then they sit with the headset on and someone else walks, and camera b's video gets later."""
    for seed in range(2):
        rng, people = np.random.default_rng(seed), People()
        cov = np.eye(2) * 0.05**2

        def add(name, t, p):
            if name == HEADSET:
                people.finder.add(name, t, p)
            else:
                people.picture(name, t, [(0.9, lambda track: Placement(np.array([p[0], 0, p[1]]), cov))])

        def part(start, late_b, sits):
            walk = wander(rng, 25)
            looks = {"a": look(walk, rng, delay=0.4), "b": look(walk, rng, "b", late_b),
                     HEADSET: worn(np.zeros_like(walk) + 1.0 if sits else walk, rng)}
            feed(add, {name: (t + start, xz) for name, (t, xz) in looks.items()})
        part(0, 0.9, sits=False)
        assert people.delays() == pytest.approx({"a": 0.45, "b": 0.95}, abs=0.15)
        part(25, 1.6, sits=True)
        d = people.delays()
        assert d["b"] - d["a"] == pytest.approx(1.2, abs=0.2) and min(d.values()) >= 0
