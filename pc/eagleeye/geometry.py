"""Frames, fisheye undistortion, camera pose solving and ground ray-casting.

House frame = the Quest anchor's frame made right-handed by negating Unity z (y up).
All Unity <-> house conversion lives here.
"""
from dataclasses import dataclass

import cv2
import numpy as np

_S = np.diag([1.0, 1.0, -1.0])


def unity_to_house(p) -> np.ndarray:
    return np.asarray(p, dtype=float) * [1.0, 1.0, -1.0]


house_to_unity = unity_to_house  # the mirror is its own inverse


def unity_quat_to_house_R(q) -> np.ndarray:
    x, y, z, w = np.asarray(q, dtype=float) / np.linalg.norm(q)
    R = np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)],
        [2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)],
    ])
    return _S @ R @ _S


def undistort_to_normalized(pixels, K, D) -> np.ndarray:
    pts = np.asarray(pixels, dtype=float).reshape(-1, 1, 2)
    return cv2.fisheye.undistortPoints(pts, np.asarray(K, float), np.asarray(D, float)).reshape(-1, 2)


class CalibrationError(Exception):
    pass


@dataclass
class PoseResult:
    rvec: np.ndarray
    tvec: np.ndarray
    reproj_px: float
    inliers: np.ndarray


def solve_pose(world_pts, pixels, K, D, reproj_thresh_px=8.0) -> PoseResult:
    world = np.asarray(world_pts, dtype=float).reshape(-1, 3)
    px = np.asarray(pixels, dtype=float).reshape(-1, 2)
    if len(world) < 6:
        raise CalibrationError(f"need at least 6 spots, have {len(world)}")
    s = np.linalg.svd(world - world.mean(axis=0), compute_uv=False)
    if s[1] < 0.05 * s[0]:
        raise CalibrationError("spots are in a line - spread them left/right and near/far")

    K, D = np.asarray(K, float), np.asarray(D, float)
    norm = undistort_to_normalized(px, K, D)

    def pixel_err(rvec, tvec):
        proj, _ = cv2.fisheye.projectPoints(world.reshape(-1, 1, 3), rvec, tvec, K, D)
        return np.linalg.norm(proj.reshape(-1, 2) - px, axis=1)

    # Normalized-plane thresholds shrink in pixels toward a fisheye's edge, so RANSAC only seeds a pose
    # with a loose threshold; inliers are then chosen by true pixel error.
    ok, rvec, tvec, inl = cv2.solvePnPRansac(
        world, norm, np.eye(3), None, reprojectionError=4 * reproj_thresh_px / K[0, 0],
        iterationsCount=500, flags=cv2.SOLVEPNP_EPNP)
    if not ok or inl is None or len(inl) < 6:
        raise CalibrationError("pose solve failed - add more spread-out spots")
    rvec, tvec = cv2.solvePnPRefineLM(world[inl.ravel()], norm[inl.ravel()], np.eye(3), None, rvec, tvec)
    for _ in range(3):
        inl = np.flatnonzero(pixel_err(rvec, tvec) < reproj_thresh_px)
        if len(inl) < 6:
            raise CalibrationError("pose solve failed - fewer than 6 consistent spots; add more spread-out spots")
        rvec, tvec = cv2.solvePnPRefineLM(world[inl], norm[inl], np.eye(3), None, rvec, tvec)

    err = pixel_err(rvec, tvec)
    inl = np.flatnonzero(err < reproj_thresh_px)
    return PoseResult(rvec.ravel(), tvec.ravel(), float(np.sqrt(np.mean(err[inl] ** 2))), inl)


def _camera_ray(pixel, K, D, rvec, tvec):
    """(camera centre, ray direction) in the house frame, or None past the lens model's valid angle."""
    n = undistort_to_normalized(pixel, K, D)
    back = cv2.fisheye.distortPoints(n.reshape(1, 1, 2), np.asarray(K, float), np.asarray(D, float)).ravel()
    if not np.isfinite(back).all() or np.linalg.norm(back - np.ravel(pixel)) > 1.0:
        return None  # undistortion is garbage there
    xn, yn = n[0]
    R = cv2.Rodrigues(np.asarray(rvec, dtype=float))[0]
    return -R.T @ np.asarray(tvec, dtype=float).ravel(), R.T @ np.array([xn, yn, 1.0])


def project_house(points, calib) -> np.ndarray:
    """Image pixels (N, 2) of house-frame points seen by a placed camera."""
    px, _ = cv2.fisheye.projectPoints(np.asarray(points, float).reshape(-1, 1, 3), np.asarray(calib.rvec, float),
                                      np.asarray(calib.tvec, float), np.asarray(calib.K, float), np.asarray(calib.D, float))
    return px.reshape(-1, 2)


def camera_center(calib) -> np.ndarray:
    R = cv2.Rodrigues(np.asarray(calib.rvec, float))[0]
    return -R.T @ np.asarray(calib.tvec, float).ravel()


def floor_cov(calib, pos, sigma_range, sigma_cross) -> np.ndarray:
    """(2, 2) covariance over (x, z) of a floor position: sigma_range along the camera's line of sight, sigma_cross
    across it."""
    d = (np.asarray(pos, float) - camera_center(calib))[[0, 2]]
    n = np.linalg.norm(d)
    u = d / n if n > 1e-6 else np.array([1.0, 0.0])
    v = np.array([-u[1], u[0]])
    return sigma_range**2 * np.outer(u, u) + sigma_cross**2 * np.outer(v, v)


def cross_sigma(calib, r, px=5.0) -> float:
    """Sideways error at floor distance r of a direction read `px` pixels off."""
    return float(np.hypot(0.03, r * px / calib.K[0, 0]))


def contact_cov(calib, pos, px=5.0) -> np.ndarray:
    """Covariance of a floor-contact position whose pixel is `px` off: the more grazing the ray, the worse the range."""
    d = np.asarray(pos, float) - camera_center(calib)
    r, h = float(np.hypot(d[0], d[2])), max(abs(float(d[1])), 1e-3)
    return floor_cov(calib, pos, np.hypot(0.03, (r * r + h * h) / h * px / calib.K[0, 0]), cross_sigma(calib, r, px))


def pixel_to_ground(pixel, K, D, rvec, tvec, floor_y: float, max_range_m=15.0) -> np.ndarray | None:
    ray = _camera_ray(pixel, K, D, rvec, tvec)
    if ray is None:
        return None
    C, d = ray
    if abs(d[1]) < 1e-6:
        return None
    s = (floor_y - C[1]) / d[1]
    if s <= 0:
        return None  # ground hit is behind the camera: the pixel looks above the horizon
    if s * np.linalg.norm(d) > max_range_m:
        return None  # grazing ray just below the horizon: position would be meaningless
    return C + s * d


def ray_angles(pixels, calib) -> tuple[np.ndarray, np.ndarray]:
    """(azimuth atan2(dx, dz), slope dy / |dxz|) of each pixel's ray in the house frame; NaN past the lens model's
    valid angle."""
    px = np.asarray(pixels, float).reshape(-1, 2)
    K, D = np.asarray(calib.K, float), np.asarray(calib.D, float)
    n = undistort_to_normalized(px, K, D)
    back = cv2.fisheye.distortPoints(n.reshape(-1, 1, 2), K, D).reshape(-1, 2)
    d = np.c_[n, np.ones(len(n))] @ cv2.Rodrigues(np.asarray(calib.rvec, float))[0]
    d[~(np.linalg.norm(back - px, axis=1) <= 1.0)] = np.nan
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.arctan2(d[:, 0], d[:, 2]), d[:, 1] / np.hypot(d[:, 0], d[:, 2])


def ray_height_at(pixel, K, D, rvec, tvec, xz) -> float | None:
    """House-frame y where the ray through `pixel` passes the vertical line at floor position xz = (x, z)."""
    ray = _camera_ray(pixel, K, D, rvec, tvec)
    if ray is None:
        return None
    C, d = ray
    dxz = d[[0, 2]]
    n2 = float(dxz @ dxz)
    if n2 < 1e-12:
        return None  # ray looks straight up or down
    s = float((np.asarray(xz, float) - C[[0, 2]]) @ dxz) / n2
    return float(C[1] + s * d[1]) if s > 0 else None
