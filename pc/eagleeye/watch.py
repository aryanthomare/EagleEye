"""Notices that a camera moved, by comparing what it sees with its reference view, and places it again from the
area's walkthroughs."""
import time
from dataclasses import replace
from typing import Callable

import cv2
import numpy as np

from eagleeye.area import Area, Reference, reference_from
from eagleeye.config import CameraCalib, load_calib
from eagleeye.features import Still, prepare_still
from eagleeye.fix import Fix
from eagleeye.geometry import CalibrationError, camera_center, solve_pose
from eagleeye.placement import CameraPlacement, Result, save_placement
from eagleeye.scanstore import nearest

MOVED_M, MOVED_DEG = 0.03, 0.5  # an untouched camera reads at most 0.005 m and 0.08 deg
MIN_POINTS = 30
MOVED_LOOKS, UNKNOWN_LOOKS = 2, 5  # in a row before acting
CHECK_S, AGAIN_S, RETRY_S = 60.0, 5.0, 300.0
FIXED_S = 300.0  # how long "fixed" stays on the page
PHOTOS = 600  # of the walkthroughs, nearest first; 150 gave answers 2 cm less accurate, 600 take under a minute


def _apart(calib: CameraCalib, a, b) -> tuple[float, float]:
    """Metres and degrees between two camera poses (anything with rvec and tvec)."""
    ca, cb = (camera_center(replace(calib, rvec=np.ravel(p.rvec), tvec=np.ravel(p.tvec))) for p in (a, b))
    Ra, Rb = (cv2.Rodrigues(np.ravel(p.rvec).astype(float))[0] for p in (a, b))
    return float(np.linalg.norm(ca - cb)), float(np.degrees(np.linalg.norm(cv2.Rodrigues(Ra @ Rb.T)[0])))


def _moved(m: float, deg: float) -> bool:
    return m > MOVED_M or deg > MOVED_DEG


def compare(ref: Reference, live: Still, calib: CameraCalib, match) -> tuple[str, float, float]:
    """("same" | "moved" | "unknown", metres, degrees) between the reference view and the live one.
    Both poses are solved from the same matched points, so errors in the points cancel out."""
    pairs = np.asarray(match(ref.still.feats, live.feats), int).reshape(-1, 2)
    pairs = pairs[np.isfinite(ref.xyz[pairs[:, 0]]).all(1)]
    if len(pairs) < MIN_POINTS:
        return "unknown", 0.0, 0.0
    xyz = ref.xyz[pairs[:, 0]]
    try:
        then = solve_pose(xyz, ref.still.raw_kp[pairs[:, 0]], calib.K, calib.D)
        now = solve_pose(xyz, live.raw_kp[pairs[:, 1]], calib.K, calib.D)
    except CalibrationError:
        return "unknown", 0.0, 0.0
    if len(now.inliers) < MIN_POINTS:
        return "unknown", 0.0, 0.0
    m, deg = _apart(calib, then, now)
    return "moved" if _moved(m, deg) else "same", m, deg


def replace_camera(area: Area, camera: str, live: Still, calib: CameraCalib, match,
                   rest=1.0, sleep=time.sleep, go_on: Callable[[], bool] = lambda: True
                   ) -> tuple[Result, CameraPlacement] | None:
    """Place the camera from the walkthrough photos nearest to its old pose (no old pose: from any).
    Rests `rest` times as long as each photo took, so the video keeps its share of the GPU. None: go_on() said stop."""
    frames = area.frames()
    if calib.rvec is not None:
        frames = nearest(frames, camera_center(calib), cv2.Rodrigues(np.ravel(calib.rvec))[0][2])
    place = CameraPlacement(camera, live, calib, match)
    for pose, feats in frames[:PHOTOS]:
        if not go_on():
            return None
        t = time.perf_counter()
        place.add_frame(pose, feats, solve=False)
        sleep(rest * (time.perf_counter() - t))
    return place.finish(), place


class CameraWatch:
    """Decides, look by look, whether one camera moved and what to do about it. Used from one thread.
    matcher: zero-argument factory of a features.Matcher."""

    def __init__(self, camera: str, calib_dir, area_root, matcher: Callable, sleep=time.sleep):
        self.camera, self.calib_dir, self.area_root, self.matcher, self.sleep = camera, calib_dir, area_root, matcher, sleep
        self.note, self.next_t, self._fixed_t = "", 0.0, -FIXED_S
        self._reset()

    def _reset(self):
        self._moved = self._unknown = 0
        self._tried = None  # when the last placement was refused

    def floor_known(self):
        """The floor was missing: look again at once."""
        self._tried, self.note, self.next_t = None, "", 0.0

    def check(self, image, now: float, allowed: Callable[[], bool]) -> bool:
        """One look at the camera's picture; True when its calibration changed. Nothing is saved once allowed() is False."""
        self.next_t = now + CHECK_S
        area = Area.current(self.area_root)
        try:
            calib = load_calib(self.camera, self.calib_dir)
        except FileNotFoundError:
            calib = None
        if area is None or calib is None or image.shape[1::-1] != tuple(calib.image_size):
            self.note = ""
            return False
        m = self.matcher()
        live = prepare_still(self.camera, image, calib, m)
        state = self._state(area, live, calib, m)
        if state == "same":
            self._reset()
            if now - self._fixed_t >= FIXED_S:
                self.note = ""
            return False
        self._moved = self._moved + 1 if state == "moved" else 0
        self._unknown = self._unknown + 1 if state == "unknown" else 0
        if state == "moved" and self._moved < MOVED_LOOKS:
            self.next_t = now + AGAIN_S
            return False
        if state == "unknown" and self._unknown < UNKNOWN_LOOKS:
            return False
        if self._tried is not None and now - self._tried < RETRY_S:
            return False
        return self._place(area, live, calib, m, state, now, allowed)

    def _state(self, area, live, calib, m) -> str:
        ref = area.reference(self.camera)
        if ref is None or calib.rvec is None or not (np.allclose(ref.rvec, np.ravel(calib.rvec))
                                                     and np.allclose(ref.tvec, np.ravel(calib.tvec))):
            return "new"  # nothing to compare with: the camera was placed some other way
        return compare(ref, live, calib, m.match)[0]

    def _place(self, area, live, calib, m, state, now, allowed) -> bool:
        if state == "moved":
            self.note = "camera moved: finding its new place, up to a minute"
        got = replace_camera(area, self.camera, live, calib, m.match, sleep=self.sleep, go_on=allowed)
        if got is None:
            self.note = ""
            return False
        r, place = got
        print(f"{self.camera} looks {state}: {len(live.feats.kp)} keypoints, {place.frames_matched} photos matched, "
              f"{len(r.inliers)} points, {r.reproj_px:.2f} px, stable {r.stable_m:.3f} m, {r.hint}", flush=True)
        if not r.ok:
            self._tried = now
            self.note = {"moved": "camera moved, can't find it: walk past it once",
                         "unknown": "camera can't recognise the room (dark or covered?)",
                         "new": "camera isn't in the walkthrough: walk past it once"}[state]
            return False
        if area.floor_y is None:
            self._tried, self.note = now, "press A on the floor"
            return False
        if not allowed():
            self.note = ""
            return False
        save_placement(self.calib_dir, self.camera, r, area.floor_y, area.id)
        area.save_reference(self.camera, reference_from(place, Fix()))
        dist, deg = (0.0, 0.0) if calib.rvec is None else _apart(calib, calib, r)
        self.note = "" if not _moved(dist, deg) else (
            f"camera position corrected by {100 * dist:.0f} cm, {deg:.0f}°" if state == "new"  # it may never have moved
            else f"camera moved {100 * dist:.0f} cm, turned {deg:.0f}°, fixed")
        self._reset()
        self._fixed_t = now
        return True
