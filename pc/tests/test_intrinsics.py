import cv2
import numpy as np

from eagleeye.intrinsics import calibrate_fisheye, detect_charuco, make_board

K = np.array([[600.0, 0, 640], [0, 600, 360], [0, 0, 1]])
D = np.array([0.05, -0.01, 0.002, 0.0])


def test_detect_charuco_on_generated_board():
    board = make_board(0.03)
    img = board.generateImage((1400, 1000), marginSize=40)
    got = detect_charuco(img, board)
    assert got is not None
    obj, px = got
    assert len(obj) >= 20 and obj.shape[1:] == (1, 3) and px.shape[1:] == (1, 2)


def test_detect_charuco_none_on_blank():
    assert detect_charuco(np.full((480, 640), 255, np.uint8), make_board(0.03)) is None


def synthetic_views(noise, seed=2, n=20):
    board = make_board(0.03)
    obj = board.getChessboardCorners().reshape(-1, 1, 3).astype(np.float64)
    obj -= obj.mean(axis=0)
    rng = np.random.default_rng(seed)
    obj_list, img_list = [], []
    while len(obj_list) < n:  # spread views over the whole frame, as a real session must
        rvec = rng.uniform(-0.5, 0.5, 3)
        tvec = np.array([rng.uniform(-0.6, 0.6), rng.uniform(-0.3, 0.3), rng.uniform(0.35, 0.6)])
        px, _ = cv2.fisheye.projectPoints(obj, rvec, tvec, K, D)
        p = px.reshape(-1, 2)
        if not ((p >= 0).all() and (p[:, 0] < 1280).all() and (p[:, 1] < 720).all()):
            continue
        obj_list.append(obj)
        img_list.append(px + rng.normal(scale=noise, size=px.shape))
    return obj_list, img_list


def test_calibrate_fisheye_recovers_K():
    Kc, Dc, rms = calibrate_fisheye(*synthetic_views(noise=0.0), (1280, 720))
    assert abs(Kc[0, 0] / 600 - 1) < 0.01 and abs(Kc[1, 1] / 600 - 1) < 0.01
    assert abs(Kc[0, 2] - 640) < 3 and abs(Kc[1, 2] - 360) < 3
    assert np.allclose(Dc, D, atol=1e-3)


def test_calibrate_fisheye_rms_with_noise():
    # With 0.2 px corner noise, f and k1..k4 trade off; rms is the gate. Real ray accuracy is checked on hardware (Task 9/11).
    _, _, rms = calibrate_fisheye(*synthetic_views(noise=0.2), (1280, 720))
    assert rms < 0.5


def test_auto_capture_saves_still_new_views_only():
    from eagleeye.intrinsics import AutoCapture
    ac = AutoCapture(still_frames=3)
    board = np.array([[0, 0], [100, 0], [0, 100], [100, 100]], float)
    feed = lambda off, n: [ac.update(board + off) for _ in range(n)]
    assert feed(0, 3) == [False] * 3 and feed(0, 1) == [True]  # held still -> one save
    assert not any(feed(0, 10))                                  # same spot: no duplicates
    assert not any(ac.update(board + (k * 50, 0)) for k in range(1, 6))  # moving: nothing
    assert any(feed((250, 0), 5)) and len(ac.saved) == 2         # still somewhere new -> save
    assert ac.update(None) is False and ac.still == 0
