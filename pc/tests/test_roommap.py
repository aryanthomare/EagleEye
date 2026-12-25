import numpy as np
import pytest
from scan_scene import POINTS, FakeMatch, headset_frame

from eagleeye import roommap
from eagleeye.headcam import HeadFrame
from eagleeye.roommap import RoomMap


def _frame(seq, center, look_at, paint=None):
    """HeadFrame for the synthetic scene; `paint` is a BGR colour put on every keypoint pixel."""
    pose, feats = headset_frame(seq, center, look_at)
    image = np.zeros((960, 1280, 3), np.uint8)
    if paint is not None:
        xy = np.round(feats.kp).astype(int)
        image[xy[:, 1], xy[:, 0]] = paint
    return HeadFrame(pose.seq, pose.K, pose.rvec, pose.tvec, float(seq), image, None), feats


def _walk(n, step=0.15):
    return [(i, [-0.7 + step * i, 1.5, 0.5], [-0.7 + step * i, 1.2, 3.5]) for i in range(n)]


def test_points_located_once_each():
    rm = RoomMap(FakeMatch())
    for args in _walk(10):
        rm.add_frame(*_frame(*args))
    assert len(rm.xyz) > 100
    d = np.linalg.norm(rm.xyz[:, None] - POINTS[None], axis=2)
    assert (d.min(1) < 1e-3).all()
    nearest = d.argmin(1)
    assert len(set(nearest)) == len(nearest)
    assert rm.n_obs.max() >= 3


def test_frames_too_close_make_no_points():  # all within 8 cm of each other, under PAIR_MIN_M
    rm = RoomMap(FakeMatch())
    for args in _walk(5, step=0.02):
        assert rm.add_frame(*_frame(*args)) == 0
    assert len(rm.xyz) == 0


def test_colour_from_frame_pixel():
    rm = RoomMap(FakeMatch())
    rm.add_frame(*_frame(0, [0, 1.5, 0.5], [0, 1.2, 3.5]))
    assert rm.add_frame(*_frame(1, [0.3, 1.5, 0.5], [0.3, 1.2, 3.5], paint=(10, 20, 30))) > 0
    assert (rm.rgb == (30, 20, 10)).all()
    assert rm.desc.dtype == np.float16


def test_point_cap(monkeypatch):
    monkeypatch.setattr(roommap, "MAX_POINTS", 10)
    rm = RoomMap(FakeMatch())
    for args in _walk(5):
        rm.add_frame(*_frame(*args))
    assert len(rm.xyz) == 10
    assert rm.n_obs.max() >= 3  # existing points still gain observations


def test_points_since_returns_only_new():
    rm = RoomMap(FakeMatch())
    rm.add_frame(*_frame(*_walk(2)[0]))
    rm.add_frame(*_frame(*_walk(2)[1]))
    n = len(rm.xyz)
    assert n > 0
    assert len(rm.points_since(0)[0]) == n
    rm.add_frame(*_frame(*_walk(3)[2]))
    xyz, rgb = rm.points_since(n)
    assert len(xyz) == len(rgb) == len(rm.xyz) - n
    assert np.array_equal(xyz, rm.xyz[n:])
    xyz[:] = 0  # a copy: the map is untouched
    assert rm.xyz[n:].any()
    a = rm.arrays()
    assert set(a) == {"points_xyz", "points_rgb", "points_desc", "points_nobs"}
    assert len(a["points_xyz"]) == len(a["points_nobs"]) == len(rm.xyz)
