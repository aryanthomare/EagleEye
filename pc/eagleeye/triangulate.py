"""Multi-view triangulation of one point from posed pinhole views (no distortion)."""
import cv2
import numpy as np

from eagleeye.headcam import FramePose

MIN_ANGLE_DEG, MAX_REPROJ_PX, MAX_DEPTH_M = 3.0, 4.0, 10.0


def _dlt(views, pixels) -> np.ndarray | None:
    rows = []
    for v, (u, w) in zip(views, pixels):
        x, y, _ = np.linalg.solve(v.K, [u, w, 1.0])  # normalised coords keep rows well scaled
        P = np.hstack([cv2.Rodrigues(v.rvec)[0], v.tvec.reshape(3, 1)])
        rows += [x * P[2] - P[0], y * P[2] - P[1]]
    X = np.linalg.svd(np.array(rows))[2][-1]
    return None if abs(X[3]) < 1e-12 else X[:3] / X[3]


def _cam(v: FramePose, X) -> np.ndarray:
    return cv2.Rodrigues(v.rvec)[0] @ X + v.tvec.reshape(3)


def _reproj(v: FramePose, X, pix) -> float:
    c = _cam(v, X)
    return float(np.linalg.norm((v.K @ c)[:2] / c[2] - pix)) if c[2] != 0 else np.inf


def triangulate(views: list[FramePose], pixels: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """(xyz, kept): DLT over all views, dropping the worst view above MAX_REPROJ_PX until none is.

    None if fewer than 2 views remain, the widest ray angle is under MIN_ANGLE_DEG, or the point
    is behind a kept view or beyond MAX_DEPTH_M.
    """
    pixels = np.asarray(pixels, float).reshape(len(views), 2)
    kept = np.ones(len(views), bool)
    while kept.sum() >= 2:
        idx = np.flatnonzero(kept)
        X = _dlt([views[i] for i in idx], pixels[idx])
        if X is None:
            return None
        errs = [_reproj(views[i], X, pixels[i]) for i in idx]
        if max(errs) <= MAX_REPROJ_PX:
            break
        kept[idx[int(np.argmax(errs))]] = False
    else:
        return None
    depths = [_cam(views[i], X)[2] for i in idx]
    if min(depths) <= 0 or max(depths) > MAX_DEPTH_M:
        return None
    rays = np.array([X - views[i].center for i in idx])
    rays /= np.linalg.norm(rays, axis=1)[:, None]
    if np.degrees(np.arccos(np.clip((rays @ rays.T).min(), -1, 1))) < MIN_ANGLE_DEG:
        return None
    return X, kept
