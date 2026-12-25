import json
from dataclasses import replace
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from scan_scene import CALIB, POINTS, RVEC, SIZE, TVEC, FakeMatch, headset_frame, still_for, wyze_pixels
from test_geometry import CAM_C, camera_center
from test_placement import SIDEWAYS, TARGET

from eagleeye import lensfit
from eagleeye.config import load_calib, save_calib
from eagleeye.lensfit import STARTS, fit_lens, fit_placement, generic_calib, match_touches
from eagleeye.placement import CameraPlacement


def scanned(outliers=0.1):
    """(3D points, raw pixels) as a scan of the synthetic room gives them; the true focal length is 600."""
    rng, p = np.random.default_rng(0), CameraPlacement("cam", still_for(), CALIB, FakeMatch(outliers))
    for i, c in enumerate(SIDEWAYS):
        p.add_frame(*headset_frame(i, c, TARGET, 0.5, rng), solve=False)
    p.finish()
    idx = sorted(p.located)
    return np.array([p.located[i] for i in idx]), p.still.raw_kp[idx] + rng.normal(0, 0.5, (len(idx), 2))


@pytest.mark.parametrize("start", STARTS)
@pytest.mark.parametrize("touch", [None, CAM_C])
def test_finds_lens_and_position(start, touch):
    calib, r = fit_lens(*scanned(), generic_calib("cam", SIZE, start), touch)
    assert r.ok and abs(calib.K[0, 0] / 600 - 1) < 0.01 and calib.K[0, 0] == calib.K[1, 1]
    assert np.abs(calib.K[:2, 2] - [640, 360]).max() < 5 and calib.D[1:].tolist() == [0, 0, 0]
    assert np.linalg.norm(camera_center(r.rvec, r.tvec) - CAM_C) < (0.02 if touch is None else 1e-6)
    assert calib.lens_from == "walk" and calib.image_size == SIZE and calib.reproj_px == r.reproj_px < 2


def test_view_without_depth_needs_the_touch():
    """One wall straight ahead: zoom and distance look the same, so only a touch can tell them apart."""
    rng = np.random.default_rng(0)
    R = np.diag([-1.0, -1.0, 1.0])  # level, looking along +z
    xyz = np.c_[rng.uniform(-2.5, 2.5, 200), rng.uniform(0, 2.5, 200), rng.normal(3.5, 0.02, 200)]
    rvec, tvec = cv2.Rodrigues(R)[0], -R @ CAM_C
    px = cv2.fisheye.projectPoints(xyz.reshape(-1, 1, 3), rvec, tvec, CALIB.K, CALIB.D)[0].reshape(-1, 2)
    px += rng.normal(0, 3, px.shape)
    got = fit_lens(xyz, px, generic_calib("cam", SIZE))
    assert got is None or not got[1].ok
    calib, r = fit_lens(xyz, px, generic_calib("cam", SIZE), CAM_C)
    assert r.ok and abs(calib.K[0, 0] / 600 - 1) < 0.03


def test_second_answer_that_shows_up_rarely_refuses_it(monkeypatch):
    """A real walk whose answer was 25 cm off gave another one in a quarter of the re-solves: five often missed it."""
    real, runs = lensfit._solve, []

    def solve(*a):
        x = real(*a)
        runs.append(x)
        if len(runs) % 8 == 0:
            x[7] += 0.3
        return x
    monkeypatch.setattr(lensfit, "_solve", solve)
    r = fit_lens(*scanned(), generic_calib("cam", SIZE))[1]
    assert not r.ok and r.stable_m > 0.2


def test_too_few_points():
    xyz, px = scanned()
    assert fit_lens(xyz[:29], px[:29], generic_calib("cam", SIZE)) is None


def test_wrong_matches_are_ignored():
    ids, px = wyze_pixels()
    xyz, rng = POINTS[ids].copy(), np.random.default_rng(3)
    bad = rng.random(len(ids)) < 0.3
    xyz[bad] = rng.permutation(xyz[bad])
    calib, r = fit_lens(xyz, px + rng.normal(0, 1, px.shape), generic_calib("cam", SIZE))
    assert r.ok and abs(calib.K[0, 0] / 600 - 1) < 0.01 and np.mean(bad[r.inliers]) < 0.05


def test_starts_from_the_cameras_own_lens():
    calib, r = fit_lens(*scanned(), CALIB, CAM_C)
    assert r.ok and abs(calib.K[0, 0] / 600 - 1) < 0.01
    assert CALIB.lens_from is None and calib.rvec is None


def test_old_calibration_file_loads_without_lens_from(tmp_path):
    path = save_calib(CALIB, tmp_path)
    d = json.loads(path.read_text())
    del d["lens_from"]
    path.write_text(json.dumps(d))
    assert load_calib("cam", tmp_path).lens_from is None


def place(xyz, px, calib):
    """As much of a CameraPlacement as fit_placement needs."""
    return SimpleNamespace(located=dict(enumerate(xyz)), still=SimpleNamespace(raw_kp=px), calib=calib)


def test_touch_goes_to_the_camera_it_fits_and_the_last_one_counts():
    xyz, px = scanned()
    places = {"a": place(xyz, px, generic_calib("a", SIZE)), "b": place(xyz + [2.0, 0, 0], px, generic_calib("b", SIZE))}
    free, there = {cam: fit_placement(p) for cam, p in places.items()}, CAM_C + [2.0, 0, 0]
    got, stray = match_touches([CAM_C + [0.02, 0, 0], there, CAM_C + [1.0, 0, 0], CAM_C], places, free, {})
    assert stray == 1 and got.keys() == {"a", "b"} and got["b"][1].ok
    np.testing.assert_allclose(camera_center(got["a"][1].rvec, got["a"][1].tvec), CAM_C, atol=1e-6)
    np.testing.assert_allclose(camera_center(got["b"][1].rvec, got["b"][1].tvec), there, atol=1e-6)
    assert match_touches([CAM_C], {}, {}, {}) == ({}, 1)


def test_touch_counts_however_far_off_a_new_camera_seemed():
    """On short real walks the camera seemed up to 2.2 m off without its touch, and the touch was thrown away."""
    p = place(*scanned(), generic_calib("cam", SIZE))
    calib, r = fit_placement(p)
    free = {"cam": (calib, replace(r, tvec=r.tvec + [0, 0, 2.0], ok=False))}
    assert match_touches([CAM_C], {"cam": p}, free, {})[0]["cam"][1].ok
    assert match_touches([CAM_C + [1.0, 0, 0]], {"cam": p}, free, {}) == ({}, 1)


def test_camera_with_a_lens_needs_the_touch_on_it():
    p, off = place(*scanned(), CALIB), CAM_C + [0.3, 0, 0]
    calib, r = fit_placement(p)
    weak, sure = {"cam": (calib, replace(r, ok=False))}, {"cam": (calib, r)}
    assert match_touches([off], {"cam": p}, weak, {"cam": CAM_C}) == ({}, 1)
    assert match_touches([CAM_C], {"cam": p}, weak, {"cam": off}) == ({}, 1)  # nothing sure says it is there
    assert match_touches([CAM_C], {"cam": p}, sure, {"cam": off})[0]["cam"][1].ok  # its saved lens is very wrong
    assert match_touches([CAM_C], {"cam": p}, sure, {"cam": None})[0]["cam"][1].ok
