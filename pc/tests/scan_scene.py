"""Shared synthetic room for room-scan tests: a fisheye Wyze camera, posed pinhole headset frames,
and a fake matcher that pairs keypoints by the true room point behind them (its id is desc[:, 0])."""
import cv2
import numpy as np

from eagleeye.config import CameraCalib
from eagleeye.features import Features, Still
from eagleeye.headcam import FramePose
from test_geometry import CAM_C, D, K, look_pose

SIZE = (1280, 720)
YAW_DEG = 25  # a yaw makes R non-symmetric, so a R vs R.T mix-up shows in tests
_R = cv2.Rodrigues(look_pose(CAM_C, 30)[0])[0] @ cv2.Rodrigues(np.array([0, np.radians(YAW_DEG), 0]))[0].T
RVEC, TVEC = cv2.Rodrigues(_R)[0].ravel(), -_R @ CAM_C
CALIB = CameraCalib("cam", SIZE, K, D, 0.3)
HEAD_K = np.array([[500.0, 0, 640], [0, 500.0, 480], [0, 0, 1]])
HEAD_SIZE = (1280, 960)
BOX = (-2.5, 2.5), (0.0, 2.5), (-0.5, 3.5)  # x, y, z extent of the 5 x 4 x 2.5 m room


def _room(n=1500, seed=0) -> np.ndarray:
    """Random points on the floor and the four walls."""
    rng = np.random.default_rng(seed)
    lo, hi = np.array([b[0] for b in BOX]), np.array([b[1] for b in BOX])
    pts = rng.uniform(lo, hi, (n, 3))
    side = rng.integers(0, 5, n)  # 0 floor, 1/2 x walls, 3/4 z walls
    pts[side == 0, 1] = 0.0
    pts[side == 1, 0], pts[side == 2, 0] = lo[0], hi[0]
    pts[side == 3, 2], pts[side == 4, 2] = lo[2], hi[2]
    return pts


POINTS = _room()  # under 2048 points, so ids survive a float16 descriptor copy exactly


def _features(kp, ids, size) -> Features:
    desc = np.zeros((len(ids), 128), np.float32)
    desc[:, 0] = ids
    return Features(np.asarray(kp, np.float32), desc, size)


def wyze_pixels(ids=None, rvec=RVEC, tvec=TVEC) -> tuple[np.ndarray, np.ndarray]:
    """(ids, raw fisheye pixels) of the given room points (default all) that the Wyze camera sees."""
    ids = np.arange(len(POINTS)) if ids is None else np.asarray(ids)
    R = cv2.Rodrigues(rvec)[0]
    front = (POINTS[ids] @ R.T + tvec)[:, 2] > 0.1
    ids = ids[front]
    px = cv2.fisheye.projectPoints(POINTS[ids].reshape(-1, 1, 3), rvec, tvec, K, D)[0].reshape(-1, 2)
    inside = (px >= 0).all(1) & (px[:, 0] < SIZE[0]) & (px[:, 1] < SIZE[1])
    return ids[inside], px[inside]


def still_for(ids=None, rvec=RVEC, tvec=TVEC) -> Still:
    """Still of the Wyze camera holding the given room points it sees (default all)."""
    ids, raw = wyze_pixels(ids, rvec, tvec)
    Knew = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(K, D, SIZE, np.eye(3), balance=0.3)
    kp = cv2.fisheye.undistortPoints(raw.reshape(-1, 1, 2), K, D, P=Knew).reshape(-1, 2)
    return Still("cam", _features(kp, ids, SIZE), raw, Knew)


def headset_frame(seq, center, look_at, noise_px=0.0, rng=None) -> tuple[FramePose, Features]:
    """Pinhole headset frame at center looking at look_at, with the room points it sees as keypoints."""
    center = np.asarray(center, float)
    z = np.asarray(look_at, float) - center
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 1.0, 0])
    x /= np.linalg.norm(x)
    R = np.stack([x, np.cross(z, x), z])
    rvec, tvec = cv2.Rodrigues(R)[0], (-R @ center).reshape(3, 1)
    cam = POINTS @ R.T + tvec.ravel()
    ids = np.flatnonzero(cam[:, 2] > 0.1)
    px = cam[ids] @ HEAD_K.T
    px = px[:, :2] / px[:, 2:]
    inside = (px >= 0).all(1) & (px[:, 0] < HEAD_SIZE[0]) & (px[:, 1] < HEAD_SIZE[1])
    ids, px = ids[inside], px[inside]
    if noise_px:
        px = px + (rng or np.random.default_rng(0)).normal(0, noise_px, px.shape)
    return FramePose(seq, HEAD_K, rvec, tvec), _features(px, ids, HEAD_SIZE)


class FakeMatch:
    """match(a, b) -> index pairs of keypoints showing the same true point; `outliers` of them re-paired at random."""

    def __init__(self, outliers=0.0, seed=0):
        self.outliers = outliers
        self.rng = np.random.default_rng(seed)

    def __call__(self, a: Features, b: Features) -> np.ndarray:
        _, ia, ib = np.intersect1d(a.desc[:, 0], b.desc[:, 0], return_indices=True)
        pairs = np.stack([ia, ib], 1).astype(int)
        bad = self.rng.random(len(pairs)) < self.outliers
        pairs[bad, 1] = self.rng.integers(0, len(b.kp), bad.sum())
        return pairs
