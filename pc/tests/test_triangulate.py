import cv2
import numpy as np

from eagleeye.headcam import FramePose
from eagleeye.triangulate import triangulate

K = np.array([[500.0, 0, 320], [0, 500.0, 240], [0, 0, 1]])


def look_at(center, target) -> FramePose:
    """OpenCV camera (x right, y down, z forward) at center looking at target, house y up."""
    center, target = np.asarray(center, float), np.asarray(target, float)
    z = target - center
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 1.0, 0])
    x /= np.linalg.norm(x)
    R = np.stack([x, np.cross(z, x), z])
    return FramePose(0, K, cv2.Rodrigues(R)[0], (-R @ center).reshape(3, 1))


def project(view: FramePose, X) -> np.ndarray:
    return cv2.projectPoints(np.asarray(X, float).reshape(1, 3), view.rvec, view.tvec, view.K, None)[0].reshape(2)


def pixels_of(views, X) -> np.ndarray:
    return np.array([project(v, X) for v in views])


def test_two_views_exact():
    X = np.array([0.1, 1.2, 2.0])
    views = [look_at([-0.15, 1.5, 0], X), look_at([0.15, 1.5, 0], X)]
    xyz, kept = triangulate(views, pixels_of(views, X))
    assert np.linalg.norm(xyz - X) < 1e-3
    assert kept.tolist() == [True, True]


def test_small_angle_rejected():
    X = np.array([0.0, 1.5, 3.0])
    views = [look_at([-0.01, 1.5, 0], X), look_at([0.01, 1.5, 0], X)]
    assert triangulate(views, pixels_of(views, X)) is None


def test_outlier_view_dropped():
    X = np.array([0.2, 1.0, 2.5])
    views = [look_at([x, 1.5, 0], X) for x in (-0.4, -0.15, 0.15, 0.4)]
    px = pixels_of(views, X)
    px[3] += [0.0, 30.0]  # vertical: along-baseline error could slide the point in depth instead
    xyz, kept = triangulate(views, px)
    assert np.linalg.norm(xyz - X) < 5e-3
    assert kept.tolist() == [True, True, True, False]


def test_point_behind_rejected():
    X = np.array([0.0, 1.5, 2.0])
    views = [look_at([-0.15, 1.5, 0], [-0.15, 1.5, 1]), look_at([0.15, 1.5, 0], [0.15, 1.5, 1])]
    px = pixels_of(views, X)[::-1]  # parallel cameras, swapped pixels: the rays diverge and meet behind them
    assert triangulate(views, px) is None


def test_too_far_rejected():
    X = np.array([0.0, 1.5, 12.0])
    views = [look_at([-1.0, 1.5, 0], X), look_at([1.0, 1.5, 0], X)]
    assert triangulate(views, pixels_of(views, X)) is None


def test_noise_is_bounded():
    rng = np.random.default_rng(0)
    errs = []
    for _ in range(100):
        X = np.array([0.0, 1.5, 2.0]) + rng.uniform(-0.3, 0.3, 3)
        views = [look_at([-0.25, 1.5, 0], X), look_at([0.25, 1.5, 0], X)]
        out = triangulate(views, pixels_of(views, X) + rng.normal(0, 1.0, (2, 2)))
        if out is not None:
            errs.append(np.linalg.norm(out[0] - X))
    assert len(errs) >= 90 and np.median(errs) < 0.02
