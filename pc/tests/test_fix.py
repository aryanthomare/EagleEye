import cv2
import numpy as np
from scan_scene import FakeMatch, headset_frame
from test_placement import SIDEWAYS, TARGET

from eagleeye.fix import Fix, FixFinder, locate
from eagleeye.headcam import FramePose

F = Fix(np.radians(5), np.array([0.25, 0.02, 0.165]))


def photo(center=(0.3, 1.6, 0.2), look_at=(1, 1, -2), seq=1):
    return headset_frame(seq, center, look_at)[0]


def test_point_and_back_are_inverse():
    p = np.array([1.0, 1.6, -2.0])
    assert np.linalg.norm(F.point(p) - p) > 0.1
    np.testing.assert_allclose(F.back(F.point(p)), p, atol=1e-12)


def test_frame_moves_centre_and_direction():
    f = photo()
    g = F.frame(f)
    np.testing.assert_allclose(g.center, F.point(f.center), atol=1e-9)
    np.testing.assert_allclose(g.forward, F.R @ f.forward, atol=1e-9)
    assert g.seq == f.seq and g.K is f.K


def test_between_recovers_the_fix():
    f = photo()
    got, tilt = Fix.between(f, F.frame(f))
    assert np.degrees(abs(got.yaw - F.yaw)) < 1e-6 and tilt < 1e-4
    np.testing.assert_allclose(got.shift, F.shift, atol=1e-9)


def test_between_reports_tilt():
    f = photo()
    R = cv2.Rodrigues(f.rvec)[0] @ cv2.Rodrigues(np.radians([3.0, 0, 0]))[0]  # 3 deg about the house x axis: not a yaw
    _, tilt = Fix.between(f, FramePose(1, f.K, cv2.Rodrigues(R)[0], (-R @ f.center).reshape(3, 1)))
    assert 2.9 < tilt < 3.1


def test_gap_is_measured_at_the_head():
    m, deg = Fix().gap(Fix(np.radians(1)), at=np.array([3.0, 0, 0]))
    assert abs(m - 0.052) < 0.001 and abs(deg - 1) < 1e-9


def test_gap_across_half_a_turn_is_small():
    _, deg = Fix(np.radians(179.5)).gap(Fix(np.radians(-179.5)), at=np.zeros(3))
    assert abs(deg - 1) < 1e-9


def reported(true, fix=F):
    """What a headset whose anchor is off by `fix` says about its real pose."""
    back = Fix(-fix.yaw, -(fix.R.T @ fix.shift))
    return back.frame(true)


WALK = [headset_frame(i, c, TARGET) for i, c in enumerate(SIDEWAYS)]


def test_locate_finds_a_shifted_photo():
    true, feats = headset_frame(99, [0.1, 1.4, 0.3], TARGET, noise_px=0.5)
    found = locate(reported(true), feats, WALK, FakeMatch(outliers=0.2))
    assert np.linalg.norm(found.center - true.center) < 0.02
    fix, tilt = Fix.between(reported(true), found)
    assert np.degrees(abs(fix.yaw - F.yaw)) < 0.2 and tilt < 0.2


def test_locate_refuses_when_few_points_agree():
    true, feats = headset_frame(99, [0.1, 1.4, 0.3], TARGET)
    assert locate(reported(true), feats, WALK, FakeMatch(outliers=0.9)) is None


def test_locate_refuses_an_unknown_place():
    true, feats = headset_frame(99, [0.1, 1.4, 0.3], TARGET)
    feats.desc[:, 0] += 5000
    assert locate(reported(true), feats, WALK, FakeMatch()) is None


def test_locate_with_no_walk_photos():
    true, feats = headset_frame(99, [0.1, 1.4, 0.3], TARGET)
    assert locate(reported(true), feats, [], FakeMatch()) is None


def feed(finder, *steps, fix=F):
    """Adds photos taken 0.2 m apart; each step is the error (m) of the located pose, or None for not found."""
    out = []
    for err in steps:
        feed.n += 1
        true = photo(center=(0.2 * (feed.n % 5), 1.6, 0.2))
        found = None if err is None else Fix(shift=np.array([err, 0, 0])).frame(true)
        out.append(finder.add(reported(true, fix), found))
    return out


feed.n = 0


def test_two_views_that_agree_set_the_fix():
    f = FixFinder()
    assert feed(f, 0) == [False] and f.fix.gap(Fix(), np.zeros(3)) == (0, 0) and not f.settled
    assert feed(f, 0) == [True] and f.settled
    m, deg = f.fix.gap(F, np.array([1, 1.6, 0]))
    assert m < 1e-3 and deg < 0.01


def test_one_bad_photo_changes_nothing():
    assert feed(FixFinder(), 0, 0.58, 0, 0) == [False, False, False, True]


def test_same_view_twice_is_not_enough():
    f, true = FixFinder(), photo()
    wrong = Fix(np.radians(14), np.array([0.5, 0, 0])).frame(true)
    assert [f.add(true, wrong) for _ in range(5)] == [False] * 5
    assert f.fix.yaw == 0 and not f.settled


def test_tilted_result_is_ignored():
    f = FixFinder()
    for x in (0.0, 0.3, 0.6):
        p = photo(center=(x, 1.6, 0.2))
        R = cv2.Rodrigues(p.rvec)[0] @ cv2.Rodrigues(np.radians([1.6, 0, 0]))[0]
        assert not f.add(p, FramePose(1, p.K, cv2.Rodrigues(R)[0], (-R @ p.center).reshape(3, 1)))
    assert not f.settled


def test_settled_fix_survives_a_miss():
    f = FixFinder()
    feed(f, 0, 0)
    fix = f.fix
    assert feed(f, None) == [False] and f.settled and f.fix is fix


def test_new_shift_replaces_the_old_one():
    f, G = FixFinder(), Fix(np.radians(-3), np.array([-0.1, 0, 0.4]))
    feed(f, 0, 0)
    assert feed(f, 0, fix=G) == [False] and not f.settled
    assert feed(f, 0, fix=G) == [True] and f.settled
    assert f.fix.gap(G, np.array([1, 1.6, 0]))[0] < 1e-3


def test_unsettle_keeps_the_fix_and_one_photo_confirms_it():
    f = FixFinder()
    feed(f, 0, 0)
    f.unsettle()
    assert not f.settled and f.fix.gap(F, np.zeros(3))[0] < 1e-3
    assert feed(f, 0) == [False] and f.settled


def test_after_applies_the_first_fix_then_the_second():
    a, b, p = F, Fix(0.4, np.array([1.0, 0.1, -2.0])), np.array([0.5, 1.6, -1.0])
    np.testing.assert_allclose(b.after(a).point(p), b.point(a.point(p)))
