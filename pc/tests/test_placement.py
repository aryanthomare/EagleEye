from dataclasses import replace

import cv2
import numpy as np
import pytest

from eagleeye.placement import CameraPlacement, _solve_gate, view_cone, view_outline
from scan_scene import CALIB, POINTS, RVEC, TVEC, FakeMatch, headset_frame, still_for, wyze_pixels
from test_geometry import CAM_C, camera_center

TARGET = CAM_C + 2.0 * cv2.Rodrigues(RVEC)[0][2]  # 2 m along the Wyze camera's view
SIDEWAYS = [CAM_C + [x, 0.5, 0] for x in np.linspace(-0.4, 0.4, 8)]


def place(centres, target=TARGET, still=None, noise=0.5, outliers=0.0):
    rng = np.random.default_rng(1)
    p = CameraPlacement("cam", still or still_for(), CALIB, FakeMatch(outliers))
    for seq, c in enumerate(centres):
        p.add_frame(*headset_frame(seq, c, target, noise, rng))
    return p, p.finish()


def test_places_camera_from_offset_frames():
    p, r = place(SIDEWAYS)
    assert r.ok, r.hint
    assert np.linalg.norm(camera_center(r.rvec, r.tvec) - CAM_C) < 0.03
    assert r.reproj_px < 2
    assert r.hint.startswith("ready")
    assert p.frames_matched == 8 and p.best_seq is not None and len(p.matched) == 8


def test_no_matching_frames_hint():
    p, r = place(SIDEWAYS, target=CAM_C - [0, 0, 2.0])
    assert not r.ok
    assert r.hint == "no headset frame looks the way this camera does: stand near it and look where it looks"


def test_one_position_not_located():
    p, r = place([SIDEWAYS[0]] * 4)
    assert not r.ok and p.frames_matched == 4
    assert p.result is r  # a failed final solve is kept for callers that read .result
    assert r.hint == "points not located in 3D yet: step sideways and look again"


def test_upper_half_only_says_look_lower():
    ids, raw = wyze_pixels()
    p, r = place(SIDEWAYS, still=still_for(ids[raw[:, 1] < CALIB.image_size[1] / 2]))
    assert not r.ok
    assert r.hint == "points only in part of its view: look at the lower part of what it sees"


def test_outliers_rejected():
    _, r = place(SIDEWAYS, outliers=0.3)
    assert r.ok, r.hint
    assert np.linalg.norm(camera_center(r.rvec, r.tvec) - CAM_C) < 0.05


def test_bootstrap_exact_data_is_stable():
    _, r = place(SIDEWAYS, noise=0.0)
    assert r.stable_m < 0.005


def test_view_cone_apex_is_camera_centre():
    calib = replace(CALIB, rvec=RVEC, tvec=TVEC)
    cone = np.array(view_cone(calib))
    assert cone.shape == (5, 3)
    assert np.allclose(cone[0], CAM_C)
    R = cv2.Rodrigues(RVEC)[0]
    for c in cone[1:]:
        assert np.isclose(np.linalg.norm(c - CAM_C), 1.0)
        assert (R @ c + TVEC)[2] > 0
    w, h = CALIB.image_size
    back = cv2.fisheye.projectPoints(cone[1:].reshape(-1, 1, 3), RVEC, TVEC, CALIB.K, CALIB.D)[0].reshape(-1, 2)
    assert np.allclose(back, [[0.1 * w, 0.1 * h], [0.9 * w, 0.1 * h], [0.9 * w, 0.9 * h], [0.1 * w, 0.9 * h]], atol=1e-3)


def test_view_outline_follows_the_image_border():
    calib = replace(CALIB, rvec=RVEC, tvec=TVEC, floor_y=-100.0)
    out = np.array(view_outline(calib, depth=3.0, n=8))
    assert out.shape == (33, 3) and np.allclose(out[0], CAM_C)
    assert np.allclose((out[1:] @ cv2.Rodrigues(RVEC)[0].T + np.ravel(TVEC))[:, 2], 3.0)
    w, h = CALIB.image_size
    back = cv2.fisheye.projectPoints(out[1:].reshape(-1, 1, 3), RVEC, TVEC, CALIB.K, CALIB.D)[0].reshape(-1, 2)
    assert np.allclose(back[::8], [[0, 0], [w, 0], [w, h], [0, h]], atol=0.01)
    on_edge = np.isclose(back, 0, atol=0.01) | np.isclose(back, [w, h], atol=0.01)
    assert on_edge.any(1).all()


def test_view_outline_stops_at_the_floor():
    floor = CAM_C[1] - 0.5
    calib = replace(CALIB, rvec=RVEC, tvec=TVEC, floor_y=floor)
    y = np.array(view_outline(calib))[1:, 1]
    assert y.min() == pytest.approx(floor) and (y > floor + 0.1).any()


def test_view_outline_shrinks_to_what_the_lens_model_covers():
    calib = replace(CALIB, rvec=RVEC, tvec=TVEC, floor_y=-100.0, K=CALIB.K * [[0.4, 1, 1], [1, 0.4, 1], [1, 1, 1]])
    out = np.array(view_outline(calib))
    assert out.shape == (33, 3) and np.isfinite(out).all()


@pytest.mark.parametrize("noise, n, ok", [(1.5, 400, True), (3.8, 400, True), (3.8, 80, False), (5.5, 400, False)])
def test_gate_allows_more_error_when_many_points_give_a_steady_answer(noise, n, ok):
    # clothes that moved and a slightly wrong lens add pixels to every point without moving the camera
    ids, px = wyze_pixels()
    pick = np.random.default_rng(0).choice(len(ids), min(n, len(ids)), replace=False)
    px = px[pick] + np.random.default_rng(1).normal(0, noise, (len(pick), 2))
    r = _solve_gate(POINTS[ids[pick]], px, CALIB)
    assert r.ok is ok, (r.reproj_px, len(r.inliers), r.stable_m)
    assert ok or r.reproj_px > 4
