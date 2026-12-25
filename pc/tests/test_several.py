from collections import deque

import numpy as np
import pytest

from eagleeye.several import People
from eagleeye.tracker import Placement


def at(x, z=0.0, sigma=0.05, sample=None, approx=False):
    return 0.9, lambda track: Placement(np.array([x, 0, z]), np.eye(2) * sigma**2, sample, approx)


def run(people, pictures, t0=0.0, dt=0.1):
    """pictures: (camera, [at(...), ...]) one after the other; returns the tracks after the last."""
    for i, (camera, found) in enumerate(pictures):
        out = people.picture(camera, t0 + i * dt, found)
    return out


def test_two_cameras_one_person():
    out = run(People(), [("a", [at(0.0)]), ("b", [at(0.1)])] * 10)
    assert [t.number for t in out] == [1] and 0 < out[0].pos[0] < 0.1 and set(out[0].seen) == {"a", "b"}


def test_two_people_in_one_picture_stay_two():
    out = run(People(), [("a", [at(0.0), at(0.3)])] * 30)
    assert sorted((t.number, round(t.pos[0], 1)) for t in out) == [(1, 0.0), (2, 0.3)]


def test_doubles_become_one():
    p = People()
    assert len(run(p, [("a", [at(0.0)]), ("b", [at(1.0)])] * 10)) == 2
    out = run(p, [("a", [at(0.0)]), ("b", [at(0.0)])] * 10, t0=2.0)
    assert [t.number for t in out] == [1]


def test_doubles_that_drew_near_become_one():  # each camera keeps feeding its own of the two
    p = People()
    for i in range(60):
        gap = max(0.2, 1.0 - 0.05 * i)
        out = p.picture("a", 0.1 * i, [at(0.0)])
        out = p.picture("b", 0.1 * i + 0.05, [at(gap)])
    assert [t.number for t in out] == [1]


def test_doubles_stay_when_one_camera_sees_both():
    out = run(People(), [("a", [at(0.0), at(0.35)]), ("b", [at(0.0), at(0.35)])] * 15)
    assert sorted(t.number for t in out) == [1, 2]


def test_two_people_stay_two_while_one_camera_loses_one_of_them():
    pics = [("a", [at(0.0), at(0.35)]), ("b", [at(0.0)]), ("b", [at(0.0)])]
    assert sorted(t.number for t in run(People(), pics * 10)) == [1, 2]


def test_known_delay_is_taken_off():
    p = People()
    p.late["b"] = 0.5
    for i in range(30):
        t = i * 0.2
        p.picture("a", t, [at(1.5 * t)])
        out = p.picture("b", t + 0.1, [at(1.5 * (t + 0.1 - 0.5))])  # handled later still, and from half a second ago
    assert len(out) == 1 and abs(out[0].pos[0] - 1.5 * t) < 0.05


def test_number_is_free_again():
    p = People()
    run(p, [("a", [at(0.0), at(3.0)])] * 10)
    out = run(p, [("a", [at(3.0)])] * 100, t0=1.0)
    assert [t.number for t in out] == [2]
    assert sorted(t.number for t in run(p, [("a", [at(3.0), at(-3.0)])] * 3, t0=11.0)) == [1, 2]


def test_size_learned_by_one_camera_is_used_by_the_other():
    p, got = People(), []
    run(p, [("a", [at(0.0, sample=1.1)])] * 5)

    def place(track):
        got.append(None if track is None else track.learned())
        return Placement(np.zeros(3), np.eye(2) * 0.05**2)
    p.picture("b", 0.5, [(0.9, place)])
    assert got[0] == pytest.approx(1.1)


def test_approx_goes_once_any_camera_is_sure():
    p = People()
    first = p.picture("a", 0.0, [at(0.0, approx=True)])
    assert p.label(first[0]) == "person 1 (approx)"
    for i in range(1, 10):
        out = p.picture("ab"[i % 2], 0.1 * i, [at(0.0, approx=i % 2 == 0)])
        assert p.label(out[0]) == "person 1"
    out = run(p, [("a", [at(0.0, approx=True)])] * 15, t0=1.0)
    assert p.label(out[0]) == "person 1 (approx)"


def test_merged_track_keeps_what_both_learned():
    p = People()
    run(p, [("a", [at(0.0, sample=1.0)]), ("b", [at(1.0, sample=1.2)])] * 5)
    out = run(p, [("a", [at(0.4)]), ("b", [at(0.6)])] * 20, t0=1.0)
    assert len(out) == 1 and isinstance(out[0].samples, deque) and set(out[0].samples) == {1.0, 1.2}


def test_new_person_near_another_is_shown_once_it_is_clear_they_are_two():
    """Camera a sees one person, camera b another a metre away: no second box at first, then one."""
    p, shown = People(), []
    for i in range(40):
        p.picture("a", 0.1 * i, [at(0.0)])
        shown.append([t.number for t in p.picture("b", 0.1 * i + 0.05, [at(1.0)])])
    assert shown[5] == [1] and shown[-1] == [1, 2] and shown.index([1, 2]) <= 15


def test_new_person_far_away_or_in_the_same_picture_is_shown_at_once():
    p = People()
    p.picture("a", 0.0, [at(0.0)])
    assert len(p.picture("b", 0.1, [at(3.0)])) == 2
    assert len(p.picture("a", 0.2, [at(0.0), at(0.9)])) == 3


def test_a_track_that_lost_its_person_hands_the_number_on():
    """The person is not where the track expected: the new track takes over instead of becoming person 2."""
    p = People()
    run(p, [("a", [at(0.0, sample=1.1)])] * 10)
    out = run(p, [("b", [at(1.2)])] * 20, t0=1.0)
    assert [t.number for t in out] == [1] and out[0].pos[0] == pytest.approx(1.2) and out[0].learned() == pytest.approx(1.1)


def test_a_late_camera_after_a_turn_does_not_make_a_second_person():
    """Only the late camera sees the walker after they turned: by now the old track has run on well past them."""
    p, shown = People(), []
    p.late["b"] = 0.5
    x = lambda t: 2 * t if t < 1.6 else 6.4 - 2 * t
    for i in range(35):
        t = 0.1 * i
        shown.append([k.number for k in p.picture("a", t, [at(x(t))] if t < 1.55 else [])])
        if i >= 24:  # b's picture arrives now, and was taken half a second ago
            shown.append([k.number for k in p.picture("b", t, [at(x(t - 0.5))])])
    assert all(n == [1] for n in shown if n) and shown[-1] == [1]


def test_doubles_on_a_curve_are_joined():
    """Each camera has its own track of one person walking a tight circle; the late one's is always carried too far."""
    p = People()
    p.late["b"] = 0.5
    p.tracker.meet = 0.0  # neither camera takes up the other's track by itself
    for i in range(40):
        t = 0.2 * i
        for camera, taken in (("a", t), ("b", t - 0.5)):
            x, z = np.sin(2 * taken), np.cos(2 * taken)
            z += 0.25 if camera == "b" else 0.0  # further off than the cameras' own doubt
            out = p.picture(camera, taken + p.late.get(camera, 0.0), [at(x, z)] if taken >= 0 else [])
    assert len(p.tracker.tracks) == 1 and [k.number for k in out] == [1]


def seen(p, xs, t, n=5, camera="a", sample=None):
    """People at these x for n pictures from time t on; returns the numbers shown after the last, and its tracks."""
    for i in range(n):
        out = p.picture(camera, t + 0.1 * i, [at(x, sample=sample) for x in xs])
    return [k.number for k in out], out


def test_same_number_after_a_short_gap():
    p = People()
    seen(p, [0.0], 0.0, sample=1.1)
    p.picture("a", 2.0, [])
    numbers, out = seen(p, [2.0], 3.4, camera="b")
    assert numbers == [1] and out[0].learned() == pytest.approx(1.1)


@pytest.mark.parametrize("x, t, number", [(6.0, 3.4, 2), (0.0, 6.5, 1)], ids=["too far", "too late"])
def test_too_far_or_too_late_is_someone_new(x, t, number):
    p = People()
    seen(p, [0.0], 0.0, sample=1.1)
    p.picture("a", 2.0, [])
    numbers, out = seen(p, [x], t)
    assert numbers == [number] and out[0].learned() is None


def test_two_who_could_be_meant_give_a_new_number():
    p = People()
    assert seen(p, [0.0, 1.0], 0.0)[0] == [1, 2]
    p.picture("a", 2.0, [])
    assert seen(p, [0.5], 3.0)[0] == [3]


def test_two_new_people_never_share_a_number():
    p = People()
    seen(p, [0.0], 0.0)
    p.picture("a", 2.0, [])
    assert seen(p, [-0.5, 0.5], 3.0)[0] == [2, 3]


def test_no_box_while_remembered():
    p = People()
    seen(p, [0.0], 0.0)
    assert p.picture("a", 2.4, []) == []


@pytest.mark.parametrize("late", [0.5, 1.0, 1.5])
def test_someone_only_a_late_camera_sees_keeps_their_box(late):
    p, shown = People(), []
    p.late["b"] = late
    for i in range(40):
        t = 0.2 * i
        shown.append(p.picture("a", t, []))
        shown.append(p.picture("b", t + 0.1, [at(0.0)]))
    assert [[k.number for k in out] for out in shown[1:]] == [[1]] * 79
    assert p.label(shown[-1][0]) == "person 1"
    for i in range(6):  # a box still goes 1 s after the last picture with them
        out = p.picture("a", 8.0 + 0.2 * i, []) if i < 5 else p.picture("a", 9.1, [])
    assert out == []


def test_a_late_box_is_not_carried_on_for_long():
    p = People()
    p.late["b"] = 1.5
    for i in range(10):
        p.picture("b", 0.2 * i + 1.5, [at(0.3 * i)])  # 1.5 m/s, last seen at 2.7 m
    out = p.picture("a", 4.0, [])
    assert out[0].pos[0] == pytest.approx(2.7 + 0.9, abs=0.2)


def test_two_people_who_were_close_become_two_when_they_part():
    """Each seen by one camera only, 0.3 m apart at first: one box, as nobody can tell. Then 1 m apart."""
    p, shown = People(), []
    for i in range(50):
        t, gap = 0.2 * i, 0.3 if i < 15 else min(1.0, 0.3 + 0.2 * (i - 15))
        p.picture("a", t, [at(0.0)])
        shown.append([k.number for k in p.picture("b", t + 0.1, [at(gap)])])
    assert shown[10] == [1] and shown[27:] == [[1, 2]] * 23
    assert sorted(round(float(k.pos[0]), 1) for k in p.tracker.tracks) == [0.0, 1.0]


def test_one_person_two_cameras_place_differently_stays_one():
    p = People()
    for i in range(50):
        p.picture("a", 0.2 * i, [at(0.0)])
        out = p.picture("b", 0.2 * i + 0.1, [at(0.45)])
    assert [k.number for k in out] == [1]
