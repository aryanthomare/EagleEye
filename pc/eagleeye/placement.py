"""Place a lens-calibrated Wyze camera in the house frame from posed headset frames.

Still keypoints matched in >= 2 headset frames are triangulated with the known headset poses, then the
camera is solved with the fisheye solve_pose. "Stable across re-solves" is measured by bootstrap
re-solves on random subsets, so the same check works live, offline and from a stored walkthrough.
"""
import shutil
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from eagleeye.config import CALIB_LOCK, CameraCalib, load_calib, save_calib
from eagleeye.features import Features, Still
from eagleeye.geometry import CalibrationError, PoseResult, ray_angles, solve_pose, undistort_to_normalized
from eagleeye.headcam import FramePose
from eagleeye.triangulate import triangulate

GRID = 4
MIN_INLIERS = 30
MIN_CELLS = 6
MAX_SOLVE_PX = 4.0
# Good placements in a real room read 3.3-4.2 px (moved clothes, lens errors) whatever the position's quality; when
# this many points give an answer this steady, that much error is fine. The one bad placement varied by 0.97 m.
MANY_INLIERS, STEADY_M, MANY_SOLVE_PX = 150, 0.03, 5.0
SOLVE_THRESH_PX = 8.0
STABLE_M = 0.05
RESOLVE_EVERY = 10
BOOTSTRAP_RUNS, BOOTSTRAP_FRAC = 5, 0.8
HINTS = {
    "unseen": "no headset frame looks the way this camera does: stand near it and look where it looks",
    "locate": "points not located in 3D yet: step sideways and look again",
    "part": "points only in part of its view: look at the {part} part of what it sees",
    "spots": "points only in a few spots: look across its whole view",
    "ready": "ready ({px:.1f} px)",
    "disagree": "points don't agree yet: keep scanning near it",
    "moving": "placement still moving: look again from a different spot",
}


@dataclass
class Result:
    rvec: np.ndarray | None
    tvec: np.ndarray | None
    reproj_px: float
    inliers: np.ndarray  # still keypoint indices
    cells: np.ndarray    # (GRID, GRID) bool, [row, col] over calib.image_size
    stable_m: float
    ok: bool
    hint: str


def _center(rvec, tvec) -> np.ndarray:
    return -cv2.Rodrigues(np.asarray(rvec, float))[0].T @ np.ravel(tvec)


def _empty_half(cells) -> str | None:
    h = GRID // 2
    for part, half in (("lower", cells[h:]), ("upper", cells[:h]), ("left", cells[:, :h]), ("right", cells[:, h:])):
        if not half.any():
            return part
    return None


def _grid(px, size) -> np.ndarray:
    """(GRID, GRID) bool over an image of `size` (w, h): the cells holding at least one pixel of px."""
    w, h = size
    px = np.asarray(px, float).reshape(-1, 2)
    cells = np.zeros((GRID, GRID), bool)
    cells[np.clip((px[:, 1] * GRID / h).astype(int), 0, GRID - 1),
          np.clip((px[:, 0] * GRID / w).astype(int), 0, GRID - 1)] = True
    return cells


def _solve_gate(xyz, raw_px, calib: CameraCalib) -> Result | None:
    """Solve the camera from 3D points and their raw pixels, check it by bootstrap re-solves, apply the gate.
    None when the solve fails; inliers index into the given points and hint is left empty."""
    xyz, raw_px = np.asarray(xyz, float).reshape(-1, 3), np.asarray(raw_px, float).reshape(-1, 2)

    def pose(sub):
        return solve_pose(xyz[sub], raw_px[sub], calib.K, calib.D, reproj_thresh_px=SOLVE_THRESH_PX)

    all_ = np.arange(len(xyz))
    try:
        p = pose(all_)
    except CalibrationError:
        return None
    rng, c0, stable = np.random.default_rng(0), _center(p.rvec, p.tvec), 0.0
    for _ in range(BOOTSTRAP_RUNS):
        try:
            q = pose(rng.choice(all_, int(BOOTSTRAP_FRAC * len(all_)), replace=False))
            stable = max(stable, float(np.linalg.norm(_center(q.rvec, q.tvec) - c0)))
        except CalibrationError:
            stable = np.inf
    return gate(p, stable, raw_px, calib.image_size)


def gate(p: PoseResult, stable: float, raw_px, size) -> Result:
    """Is this pose good enough to save? stable: how far the camera moved in re-solves; hint is left empty."""
    cells = _grid(raw_px[p.inliers], size)
    # Points in only one half of the view (e.g. all far away) pin the pose poorly even over many cells.
    max_px = MANY_SOLVE_PX if len(p.inliers) >= MANY_INLIERS and stable <= STEADY_M else MAX_SOLVE_PX
    ok = bool(len(p.inliers) >= MIN_INLIERS and cells.sum() >= MIN_CELLS and _empty_half(cells) is None
              and p.reproj_px <= max_px and stable <= STABLE_M)
    return Result(p.rvec, p.tvec, p.reproj_px, p.inliers, cells, stable, ok, "")


class CameraPlacement:
    def __init__(self, camera: str, still: Still, calib: CameraCalib,
                 match: Callable[[Features, Features], np.ndarray]):
        self.camera, self.still, self.calib, self._match = camera, still, calib, match
        self.frames_matched = 0
        self.best_seq: int | None = None
        self.located: dict[int, np.ndarray] = {}
        self.matched: dict[int, np.ndarray] = {}
        self.result: Result | None = None
        self.ask = ""  # set while the lens is unknown: what to tell the wearer once enough is seen; nothing is solved
        self._obs: dict[int, list[tuple[FramePose, np.ndarray]]] = {}
        self._late: set[int] = set()  # points with observations that are not triangulated yet
        self._best_n = 0
        self._solved_at = 0

    def add_frame(self, frame: FramePose, feats: Features, solve=True) -> int:
        """Match the still against one frame, (re)triangulate the still keypoints it saw; returns the match count.
        solve=False only collects: finish() then triangulates each point once, much faster when nobody is watching."""
        pairs = np.asarray(self._match(self.still.feats, feats), int).reshape(-1, 2)
        if not len(pairs):
            return 0
        self.frames_matched += 1
        self.matched[frame.seq] = pairs[:, 1].copy()
        if len(pairs) > self._best_n:
            self.best_seq, self._best_n = frame.seq, len(pairs)
        for i, j in pairs:
            obs = self._obs.setdefault(int(i), [])
            obs.append((frame, feats.kp[j].astype(float)))
            if solve:
                self._locate(int(i))
            else:
                self._late.add(int(i))
        if len(self.located) - self._solved_at >= RESOLVE_EVERY:
            self._solve()
        return len(pairs)

    def _locate(self, i: int):
        obs = self._obs[i]
        t = triangulate([v for v, _ in obs], [px for _, px in obs]) if len(obs) >= 2 else None
        if t is None:
            self.located.pop(i, None)
        else:
            self.located[i] = t[0]

    def finish(self) -> Result:
        """Final solve on every located point, with the stability check, gate and hint."""
        while self._late:
            self._locate(self._late.pop())
        self._solve()
        if self.result is None:
            hint = self.hint()
            self.result = Result(None, None, np.inf, np.zeros(0, int), self._cells(self._idx()), np.inf, False, hint)
        return self.result

    def seen(self) -> np.ndarray:
        """Still keypoint indices matched in at least one headset frame."""
        return np.array(sorted(self._obs), int)

    def cells(self) -> np.ndarray:
        """(GRID, GRID) bool: image cells holding located points (the solve's inliers once it has run)."""
        return self.result.cells if self.result else self._cells(self._idx())

    def need(self) -> tuple[str, str]:
        """What this camera still needs: a key of HINTS, or "ask" while its lens is unknown and all else is seen; and
        for "part", which part of its view."""
        if self.frames_matched == 0:
            return "unseen", ""
        if len(self.located) < MIN_INLIERS:
            return "locate", ""
        r = self.result
        cells = self.cells()
        part = _empty_half(cells)
        if part:
            return "part", part
        if cells.sum() < MIN_CELLS:
            return "spots", ""
        if self.ask:
            return "ask", ""
        if r is not None and r.ok:
            return "ready", ""
        if r is None or r.reproj_px > MAX_SOLVE_PX or len(r.inliers) < MIN_INLIERS:
            return "disagree", ""
        return "moving", ""

    def hint(self) -> str:
        key, part = self.need()
        return self.ask if key == "ask" else HINTS[key].format(part=part, px=self.result.reproj_px if self.result else 0)

    def progress(self) -> float:
        """0 to 1: how much of what a placement needs has been seen."""
        if self.need()[0] in ("ask", "ready"):
            return 1.0
        seen = min(1, len(self.located) / MIN_INLIERS) + min(1, self.cells().sum() / MIN_CELLS)
        return min(0.9, seen / 2)

    def _idx(self) -> np.ndarray:
        return np.array(sorted(self.located), int)

    def _cells(self, idx) -> np.ndarray:
        return _grid(self.still.raw_kp[idx], self.calib.image_size)

    def _solve(self):
        idx = self._idx()
        self._solved_at = len(idx)
        if self.ask:
            return
        self.result = r = _solve_gate([self.located[i] for i in idx], self.still.raw_kp[idx], self.calib)
        if r is not None:
            r.inliers = idx[r.inliers]
            r.hint = self.hint()


def save_placement(calib_dir, camera: str, result: Result, floor_y: float, scan_id: str,
                   lens: CameraCalib | None = None) -> Path:
    """Back up calib/<camera>.json, then write the scan's pose into it; K, D and latency are kept unless a new lens
    is given."""
    with CALIB_LOCK:
        c = load_calib(camera, calib_dir) if lens is None else replace(lens)
        path = Path(calib_dir) / f"{camera}.json"
        if path.exists():
            shutil.copyfile(path, path.with_name(f"{camera}.{time.strftime('%Y%m%d-%H%M%S')}.bak.json"))
        c.rvec, c.tvec, c.floor_y = result.rvec, result.tvec, float(floor_y)
        c.pose_reproj_px, c.scan_id = float(result.reproj_px), scan_id
        return save_calib(c, calib_dir)


def view_cone(calib: CameraCalib, depth=1.0) -> list[list[float]]:
    """Camera centre, then `depth` m along the rays through raw pixels at 10%/90% of width and height."""
    w, h = calib.image_size
    px = np.array([[0.1 * w, 0.1 * h], [0.9 * w, 0.1 * h], [0.9 * w, 0.9 * h], [0.1 * w, 0.9 * h]])
    n = undistort_to_normalized(px, calib.K, calib.D)
    R = cv2.Rodrigues(np.asarray(calib.rvec, float))[0]
    C = _center(calib.rvec, calib.tvec)
    rays = np.hstack([n, np.ones((4, 1))]) @ R  # rows: R.T @ ray
    rays /= np.linalg.norm(rays, axis=1)[:, None]
    return [C.tolist()] + (C + depth * rays).tolist()


def view_outline(calib: CameraCalib, depth=3.0, n=8) -> list[list[float]]:
    """Camera centre, then points along the image border (n per side, from the top left corner) cast to the plane
    `depth` m in front of the camera, or to the floor if that is nearer."""
    side = np.arange(n) / n
    border = np.vstack([np.c_[side, 0 * side], np.c_[0 * side + 1, side], np.c_[1 - side, 0 * side + 1],
                        np.c_[0 * side, 1 - side]]) - 0.5
    for shrink in np.arange(1.0, 0.0, -0.05):  # a very wide lens: the corners can lie outside the lens model
        px = (border * shrink + 0.5) * calib.image_size
        if np.isfinite(ray_angles(px, calib)[0]).all():
            break
    rays = np.c_[undistort_to_normalized(px, calib.K, calib.D), np.ones(len(px))]
    rays = rays @ cv2.Rodrigues(np.asarray(calib.rvec, float))[0]  # house axes, 1 m deep
    C = _center(calib.rvec, calib.tvec)
    with np.errstate(divide="ignore"):
        floor = np.where(rays[:, 1] < 0, (calib.floor_y - C[1]) / rays[:, 1], np.inf)
    return [C.tolist()] + (C + np.minimum(depth, floor)[:, None] * rays).tolist()
