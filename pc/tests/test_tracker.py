import numpy as np
import pytest

from eagleeye.geometry import contact_cov, floor_cov
from eagleeye.placement_sim import sim_calib
from eagleeye.tracker import Obs, Placement, Tracker


def test_new_obs_starts_track_at_its_position():
    tr = Tracker(); out = tr.update(0.0, [Obs("chair", 0.9, np.array([1.0, 0, 2.0]))])
    assert len(out) == 1 and np.allclose(out[0].pos, [1.0, 0, 2.0])


def test_smooths_noisy_positions():
    tr = Tracker(); xs = []
    for i in range(20):
        out = tr.update(i * 0.1, [Obs("chair", 0.9, np.array([1.0 + (0.2 if i % 2 else -0.2), 0, 2.0]))])
        xs.append(out[0].pos[0])
    assert np.std(xs[5:]) < 0.1  # raw spread is 0.2


def test_holds_through_gap_then_drops():
    tr = Tracker(); tr.update(0.0, [Obs("chair", 0.9, np.array([1.0, 0, 2.0]))])
    assert len(tr.update(0.5, [])) == 1
    assert tr.update(1.1, []) == []


def test_far_or_other_label_starts_new_track():
    tr = Tracker(); tr.update(0.0, [Obs("chair", 0.9, np.array([0.0, 0, 2.0]))])
    out = tr.update(0.1, [Obs("chair", 0.8, np.array([1.5, 0, 2.0])), Obs("person", 0.7, np.array([0.1, 0, 2.0]))])
    assert sorted(t.label for t in out) == ["chair", "chair", "person"]


def at(x):
    return Placement(np.array([x, 0, 3.0]), np.eye(2) * 0.05**2)


def test_samples_median_and_match():
    tr = Tracker()
    for i, h in enumerate([1.60, 1.62, 1.90]):
        tr.update(i * 0.1, [Obs("person", 0.9, np.array([0.0, 0, 3.0]), sample=h)])
    match = lambda place: tr.place(0.3, [("person", place)])[0][1]
    assert match(lambda _: at(0.3)).learned() == pytest.approx(1.62)
    assert match(lambda _: at(2.0)) is None
    assert match(lambda _: None) is None


def test_approx_label():
    tr = Tracker(); out = tr.update(0.0, [Obs("person", 0.9, np.zeros(3), approx=True)])
    assert out[0].display_label() == "person (approx)"


def test_held_still_object_does_not_drift_on_noise():
    errs = []
    for seed in range(20):
        rng, tr, t = np.random.default_rng(seed), Tracker(), 0.0
        for i in range(30):  # 2 s of a still chair at 15 fps, 5 cm detection noise
            t = i / 15
            tr.update(t, [Obs("chair", 0.9, np.array([1.0, 0, 2.0]) + rng.normal(0, 0.05, 3) * [1, 0, 1])])
        held = tr.update(t + 0.9, [])
        errs.append(np.linalg.norm(held[0].pos[[0, 2]] - [1.0, 2.0]))
    assert np.median(errs) < 0.12


def test_direction_only_obs_keeps_the_remembered_distance():
    c, tr = sim_calib(), Tracker()
    p = np.array([0.5, 0.0, 2.0])
    for i in range(45):
        tr.update(i / 15, [Obs("chair", 0.9, p, contact_cov(c, p))])
    far = p * 1.45                                   # same direction, distance unknown
    for i in range(45, 90):
        out = tr.update(i / 15, [Obs("chair", 0.9, far, floor_cov(c, far, 10.0, 0.03))])
    assert len(out) == 1 and np.linalg.norm(out[0].pos - p) < 0.05


def test_pushed_chair_keeps_one_box_that_follows():
    c, tr = sim_calib(), Tracker()
    for i in range(90):
        p = np.array([0.5 + min(1.0, max(0, i - 30) / 15), 0.0, 2.0])
        out = tr.update(i / 15, [Obs("chair", 0.9, p, contact_cov(c, p))])
        assert len(out) == 1 and np.linalg.norm(out[0].pos - p) < 0.25


def test_label_memory_outlives_the_track_but_not_for_people():
    tr = Tracker()
    tr.update(0.0, [Obs("chair", 0.9, np.zeros(3), sample=0.5), Obs("person", 0.9, np.ones(3), sample=1.1)])
    assert tr.update(5.0, []) == []
    assert tr.learned("chair", None) == pytest.approx(0.5) and tr.learned("person", None) is None


def test_direction_changes_never_turn_into_distance():
    # distance never known (chair cut off by the image from the start), then its middle shifts sideways as it turns
    c, tr = sim_calib(), Tracker()
    for i in range(60):
        a = 0.10 + 0.06 * min(1.0, max(0, i - 20) / 10)
        p = 2.3 * np.array([np.sin(a), 0, np.cos(a)])
        out = tr.update(i / 15, [Obs("chair", 0.9, p, floor_cov(c, p, 10.0, 0.03))])
        assert np.linalg.norm(out[0].pos) == pytest.approx(2.3, abs=0.1), i
    assert np.linalg.norm(out[0].pos - p) < 0.1


def test_box_follows_smoothly_and_survives_frames_without_one():
    tr, box = Tracker(), np.array([[-0.3, 0, -0.2], [0.3, 1.8, 0.2]])
    see = lambda t, b: tr.update(t, [Obs("person", 0.9, np.array([0.0, 0, 3.0]), box=b)])[0].box
    assert np.allclose(see(0.0, box), box)
    assert 1.8 < see(0.1, box * [1, 1.5, 1])[1, 1] < 2.2  # one bad frame says 2.7 m
    for i in range(2, 22):
        last = see(i / 10, box * [1, 0.7, 1])  # sits down
    assert last[1, 1] == pytest.approx(1.26, abs=0.02)
    assert np.allclose(see(2.2, None), last)


# --- positions older than the track: another camera's video arrives later ---
def person(x, z=0.0, camera="a"):
    return Obs("person", 0.9, np.array([x, 0, z]), np.eye(2) * 0.05**2, camera=camera)


def walked(late):
    """1.5 m/s along x at 5 Hz from camera a, and camera b's pictures `late` s older when they are handled."""
    tr = Tracker()
    for i in range(20):
        t = i * 0.2
        out = tr.update(t, [person(1.5 * t)])
        if t > late:
            out = tr.update(t - late, [person(1.5 * (t - late), camera="b")])
    return tr, out


@pytest.mark.parametrize("late", [0.1, 0.5, 1.0])
def test_late_position_counts_where_the_person_was_then(late):
    tr, out = walked(late)
    assert len(out) == 1 and abs(out[0].pos[0] - 1.5 * 3.8) < 0.05
    assert abs(out[0].vel[0] - 1.5) < 0.15 and tr.now == pytest.approx(3.8)
    assert set(out[0].seen) == {"a", "b"}


def test_late_position_counts_less_than_a_fresh_one():
    def moved(t):
        tr = Tracker(); tr.update(0.0, [person(0.0)]); tr.update(1.0, [person(0.0)])
        return tr.update(t, [person(0.2)])[0].pos[0]
    assert 0 < moved(0.2) < moved(1.0)


def test_late_picture_neither_drops_nor_extends_a_track():
    tr = Tracker(); tr.update(5.0, [person(0.0)])
    assert len(tr.update(4.5, [])) == 1
    assert tr.update(6.1, []) == [] and tr.update(5.5, []) == []


def test_box_of_a_late_picture_does_not_overshoot():
    box = lambda h: np.array([[-0.2, 0, -0.2], [0.2, h, 0.2]])
    tr = Tracker(); o = person(0.0); o.box = box(1.7); tr.update(1.0, [o])
    o = person(0.0); o.box = box(1.0)
    assert 1.0 <= tr.update(0.5, [o])[0].box[1, 1] <= 1.7


def test_late_position_from_before_a_turn_fits():
    """Walks right, turns on the spot at 2 s; camera b's pictures are half a second old: still one track."""
    x = lambda t: 1.5 * (t if t < 2 else 4 - t)
    tr = Tracker()
    for i in range(20):
        t = i * 0.2
        out = tr.update(t, [person(x(t))])
        if t > 0.5:
            out = tr.update(t - 0.5, [person(x(t - 0.5), camera="b")])
        assert len(out) == 1
        if t > 2.5:
            assert abs(out[0].pos[0] - x(t)) < 0.25


def test_strange_camera_needs_to_be_nearer():
    tr = Tracker(meet_m=0.6)
    tr.update(0.0, [person(0.0)])
    assert len(tr.update(0.1, [person(0.8, camera="b")])) == 2  # b has not seen the first: someone else
    tr = Tracker(meet_m=0.6)
    tr.update(0.0, [person(0.0)])
    tr.update(0.1, [person(0.1, camera="b")])
    assert len(tr.update(0.2, [person(0.9, camera="b")])) == 1  # it has now
    tr = Tracker(meet_m=0.6)
    tr.update(0.0, [person(0.0)])
    unsure = person(0.8, camera="b"); unsure.cov = np.diag([0.4**2, 0.05**2])
    assert len(tr.update(0.1, [unsure])) == 1  # may well be the same: it hardly knows the distance
