import cv2
import numpy as np
import pytest
from test_geometry import D, K

from eagleeye.config import CameraCalib
from eagleeye.features import (
    N_STILL, STILL_LONG_SIDE, Features, Matcher, geometric_filter, prepare_still, straighten, to_raw, wyze_mask,
)


def test_wyze_mask_blocks_logo_and_timestamp():
    m = wyze_mask(1920, 1080)
    assert not m[1000, 100] and not m[1050, 1500] and m[500, 960]


def test_to_raw_roundtrip():
    rng = np.random.default_rng(0)
    raw = np.column_stack([rng.uniform(100, 1180, 50), rng.uniform(80, 640, 50)]).astype(np.float64)
    Knew = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(K, D, (1280, 720), np.eye(3), balance=0.3)
    u = cv2.fisheye.undistortPoints(raw.reshape(-1, 1, 2), K, D, P=Knew).reshape(-1, 2)
    assert np.abs(to_raw(u, Knew, K, D) - raw).max() < 0.05


def test_straighten_valid_excludes_logo_and_border():
    img = np.full((720, 1280, 3), 128, np.uint8)
    img_u, Knew, valid = straighten(img, K, D)
    assert img_u.shape == img.shape and valid.shape == img.shape[:2]

    def at(raw):  # where a raw pixel lands in the straightened image
        u = cv2.fisheye.undistortPoints(np.float64([[raw]]), K, D, P=Knew).reshape(2)
        return int(round(u[1])), int(round(u[0]))

    assert valid[at((640, 360))] and not valid[at((150, 662))] and not valid[at((1000, 668))]
    assert not valid.all()  # black borders excluded
def test_prepare_still_scales_keypoints_back():
    class Fake:
        def extract(self, image, n, mask=None):
            self.got = image.shape, n, mask.shape
            kp = np.float32([[100, 50], [800, 400]])
            return Features(kp, np.ones((2, 128), np.float32), (image.shape[1], image.shape[0]))

    m, calib = Fake(), CameraCalib("c", (1920, 1080), K, D, 0.3)
    st = prepare_still("c", np.full((1080, 1920, 3), 128, np.uint8), calib, m)
    s = STILL_LONG_SIDE / 1920
    assert m.got == ((900, 1600, 3), N_STILL, (900, 1600))  # features found on the downscaled copy
    assert st.feats.size == (1920, 1080)
    assert np.allclose(st.feats.kp, np.float32([[100, 50], [800, 400]]) / s)
    assert np.allclose(st.raw_kp, to_raw(st.feats.kp, st.Knew, K, D))


def test_geometric_filter_rejects_outliers():
    rng = np.random.default_rng(1)
    X = np.column_stack([rng.uniform(-1, 1, 200), rng.uniform(-1, 1, 200), rng.uniform(4, 8, 200)])
    Kp = np.array([[800.0, 0, 640], [0, 800, 480], [0, 0, 1]])
    rvec2 = np.array([0.0, 0.15, 0.0])
    pa = cv2.projectPoints(X, np.zeros(3), np.zeros(3), Kp, None)[0].reshape(-1, 2)
    pb = cv2.projectPoints(X, rvec2, np.array([-0.5, 0.0, 0.0]), Kp, None)[0].reshape(-1, 2)
    pa_all = np.vstack([pa, rng.uniform(0, 1000, (50, 2))])
    pb_all = np.vstack([pb, rng.uniform(0, 1000, (50, 2))])
    keep = geometric_filter(pa_all, pb_all)
    assert keep[:200].mean() >= 0.95 and keep[200:].sum() <= 5


def test_geometric_filter_survives_an_opencv_failure(monkeypatch):
    def broken(*a):
        raise cv2.error("Assertion failed: !model.empty()")  # seen with real photos that hardly match
    monkeypatch.setattr(cv2, "findFundamentalMat", broken)
    assert not geometric_filter(np.zeros((9, 2)), np.zeros((9, 2))).any()


def test_geometric_filter_too_few_points():
    assert not geometric_filter(np.zeros((3, 2)), np.zeros((3, 2))).any()


def _textured(w=1280, h=960, seed=0):
    rng = np.random.default_rng(seed)
    img = np.full((h, w, 3), 128, np.uint8)
    for scale in (4, 16, 64):  # blobs and lines at several scales
        noise = rng.integers(0, 256, (h // scale + 1, w // scale + 1, 3), dtype=np.uint8)
        img = cv2.addWeighted(img, 0.6, cv2.resize(noise, (w, h), interpolation=cv2.INTER_CUBIC), 0.4, 0)
    for _ in range(150):
        c = tuple(int(v) for v in rng.integers(0, 256, 3))
        if rng.random() < 0.5:
            cv2.circle(img, (int(rng.integers(w)), int(rng.integers(h))), int(rng.integers(5, 60)), c, -1)
        else:
            cv2.line(img, (int(rng.integers(w)), int(rng.integers(h))), (int(rng.integers(w)), int(rng.integers(h))), c, 3)
    return cv2.GaussianBlur(img, (0, 0), 1.2)


@pytest.mark.slow
def test_matcher_matches_warped_copy():
    img = _textured()
    h, w = img.shape[:2]
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = src + np.float32([[40, 25], [-30, 10], [-45, -20], [20, -35]])  # roughly a 10 degree perspective tilt
    warped = cv2.warpPerspective(img, cv2.getPerspectiveTransform(src, dst), (w, h))
    m = Matcher()
    fa, fb = m.extract(img, 2048), m.extract(warped, 2048)
    assert fa.desc.dtype == np.float32 and fa.size == (w, h)
    idx = m.match(fa, fb)
    assert idx.shape[1] == 2 and len(idx) >= 200
