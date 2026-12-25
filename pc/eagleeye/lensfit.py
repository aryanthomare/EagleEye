"""A camera's lens and position together, from room points the walkthrough located: no printed board needed.

One view can't easily tell zoom from distance. Holding the controller against the lens once gives the position and
settles it; without that the answer is only used when it holds still under re-solves.
"""
from dataclasses import replace

import cv2
import numpy as np

from eagleeye.config import CameraCalib
from eagleeye.geometry import CalibrationError, PoseResult, solve_pose
from eagleeye.placement import BOOTSTRAP_FRAC, MIN_INLIERS, SOLVE_THRESH_PX, CameraPlacement, Result, _center, gate

STARTS = (0.52, 0.83)  # focal length / image width of the generic lens; each finds true ones 0.8-1.3 times as long
START_PX = 60.0  # how far off points may be with the generic lens
SCALES_PX = (30, 15, 8, 4)  # points further off than this count less and less; tightened as the lens gets better
STEADY_F = 0.015  # good answers from one real walk varied by up to 1.1 %
STEADY_RUNS = 20  # a real answer 25-37 cm off gave another one in only a quarter of the re-solves; 5 often missed it

NEAR_M = 0.2  # a camera's own lens or a steady answer puts it within 0.16 m of where it is
# How many of the points that fit without a touch must still fit with it. On 45 real walks, most of them shortened, the
# right touch kept at least 0.89 of them, one 1-2 m off at most 0.74; 0.3-0.5 m off can't always be told apart.
KEEPS = 0.88


def generic_calib(camera: str, size: tuple[int, int], start=STARTS[0]) -> CameraCalib:
    w, h = size
    return CameraCalib(camera, (w, h), np.array([[start * w, 0, w / 2], [0, start * w, h / 2], [0, 0, 1.0]]), np.zeros(4), 0.0)


def _lens(x) -> tuple[np.ndarray, np.ndarray]:
    return np.array([[x[0], 0, x[1]], [0, x[0], x[2]], [0, 0, 1.0]]), np.array([x[3], 0, 0, 0])


def _off(x, xyz, px) -> np.ndarray:
    """(N, 2) pixels each point is off. x: focal length, centre x and y, bend, rotation (3), position (3)."""
    tvec = -cv2.Rodrigues(x[4:7])[0] @ x[7:]
    return cv2.fisheye.projectPoints(xyz.reshape(-1, 1, 3), x[4:7], tvec, *_lens(x))[0].reshape(-1, 2) - px


def _refine(x, xyz, px, scale, n) -> np.ndarray:
    """Levenberg-Marquardt on the first n values of x, with Cauchy weights so that wrong points hardly count."""
    step = np.r_[[1e-2] * 3, [1e-6] * 7]

    def cost(r):
        return np.sum(np.log1p(np.sum(r**2, 1) / scale**2))
    r, damp = _off(x, xyz, px), 1e-3
    c = cost(r)
    for _ in range(40):
        w = np.repeat(1 / (1 + np.sum(r**2, 1) / scale**2), 2)
        J = np.stack([(_off(x + step * (np.arange(10) == i), xyz, px) - r).ravel() / step[i] for i in range(n)], 1)
        H, g = J.T @ (J * w[:, None]), J.T @ (w * r.ravel())
        for _ in range(8):
            y = x.copy()
            y[:n] -= np.linalg.solve(H + damp * np.diag(np.diag(H)), g)
            r2 = _off(y, xyz, px)
            if (c2 := cost(r2)) < c:
                break
            damp *= 5
        else:
            return x
        gain, x, r, c, damp = c - c2, y, r2, c2, damp / 5
        if gain < 1e-7 * c:
            return x
    return x


def _solve(xyz, px, start: CameraCalib, centre) -> np.ndarray | None:
    try:
        p = solve_pose(xyz, px, start.K, start.D, reproj_thresh_px=START_PX)
        at = -cv2.Rodrigues(p.rvec)[0].T @ p.tvec if centre is None else np.asarray(centre, float)
        x = np.r_[start.K[0, 0], start.K[:2, 2], np.ravel(start.D)[0], p.rvec, at]
        for scale in SCALES_PX:
            x = _refine(x, xyz, px, scale, 10 if centre is None else 7)
    except (CalibrationError, np.linalg.LinAlgError, cv2.error):
        return None
    return x if np.isfinite(x).all() and x[0] > 0 else None


def fit_lens(xyz, raw_px, start: CameraCalib, centre=None) -> tuple[CameraCalib, Result] | None:
    """start with the lens these points give, and the camera's pose. centre: where the wearer touched the lens.
    None when there is no answer; Result.ok says whether it is good enough to keep."""
    xyz, px = np.asarray(xyz, float).reshape(-1, 3), np.asarray(raw_px, float).reshape(-1, 2)
    if len(xyz) < MIN_INLIERS or (x := _solve(xyz, px, start, centre)) is None:
        return None
    off = np.linalg.norm(_off(x, xyz, px), axis=1)
    inl = np.flatnonzero(off < SOLVE_THRESH_PX)
    if len(inl) < MIN_INLIERS:
        return None
    rng, wobble_f, wobble_m = np.random.default_rng(0), 0.0, 0.0
    for _ in range(STEADY_RUNS):
        some = rng.choice(len(xyz), int(BOOTSTRAP_FRAC * len(xyz)), replace=False)
        y = _solve(xyz[some], px[some], start, centre)
        if y is None:
            wobble_f = wobble_m = np.inf
            break
        wobble_f, wobble_m = max(wobble_f, abs(y[0] / x[0] - 1)), max(wobble_m, float(np.linalg.norm(y[7:] - x[7:])))
    pose = PoseResult(x[4:7], -cv2.Rodrigues(x[4:7])[0] @ x[7:], float(np.sqrt(np.mean(off[inl] ** 2))), inl)
    r = gate(pose, wobble_m, px, start.image_size)
    r.ok = bool(r.ok and wobble_f <= STEADY_F)
    K, D = _lens(x)
    return replace(start, K=K, D=D, reproj_px=r.reproj_px, lens_from="walk"), r


def fit_placement(place: CameraPlacement, centre=None) -> tuple[CameraCalib, Result] | None:
    """fit_lens on the points a placement located; inliers are its still's keypoints."""
    idx = np.array(sorted(place.located), int)
    got = fit_lens([place.located[i] for i in idx], place.still.raw_kp[idx], place.calib, centre)
    if got is not None:
        got[1].inliers = idx[got[1].inliers]
        got[1].hint = f"ready ({got[1].reproj_px:.1f} px)" if got[1].ok else ""
    return got


def match_touches(touches, places: dict[str, CameraPlacement], free: dict, own: dict) -> tuple[dict, int]:
    """Each touched camera's lens and pose from the last touch on it (None: the solve did not pass), and how many
    touches were on no camera. free: each camera's fit_placement without a touch. own: only the cameras that have a lens,
    and where that lens puts them (None: nowhere); they need the touch near there too, to not lose a working lens."""
    got, stray = {}, 0
    for t in touches:
        best, best_keeps = None, -1.0
        for cam, p in places.items():
            f = free.get(cam)
            if cam in own:
                sure = [c for c in (own[cam], _center(f[1].rvec, f[1].tvec) if f and f[1].ok else None) if c is not None]
                if not any(np.linalg.norm(t - c) <= NEAR_M for c in sure):
                    continue
            fit = fit_placement(p, t)
            keeps = len(fit[1].inliers) / len(f[1].inliers) if f and fit and fit[1].ok else 0.0
            if keeps < KEEPS:
                fit = None
            if (fit is not None or cam in own) and keeps > best_keeps:
                best, best_keeps = (cam, fit), keeps
        if best is None:
            stray += 1
        elif best[1] is not None or best[0] not in got:
            got[best[0]] = best[1]
    return got, stray
