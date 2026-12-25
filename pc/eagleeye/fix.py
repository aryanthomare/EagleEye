"""Where the headset really is: the turn about the vertical and the shift between its anchor and the room map."""
from dataclasses import dataclass, field, replace

import cv2
import numpy as np

from eagleeye.headcam import FramePose
from eagleeye.scanstore import keep_frame, nearest
from eagleeye.triangulate import triangulate

MIN_POINTS, MIN_SHARE = 30, 0.6  # points that must agree on a photo's pose; a photo 58 cm off had 48 %
TILT_DEG = 1.0  # the headset knows which way is up: a located photo that disagrees is wrong
AGREE_M, AGREE_DEG = 0.03, 1.0


@dataclass(frozen=True)
class Fix:
    """area point = R @ anchor point + shift; both frames have y up."""
    yaw: float = 0.0  # radians about +y
    shift: np.ndarray = field(default_factory=lambda: np.zeros(3))

    @property
    def R(self) -> np.ndarray:
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        return np.array([[c, 0, s], [0, 1.0, 0], [-s, 0, c]])

    def point(self, p) -> np.ndarray:
        return self.R @ np.asarray(p, float) + self.shift

    def back(self, p) -> np.ndarray:
        return self.R.T @ (np.asarray(p, float) - self.shift)

    def after(self, first: "Fix") -> "Fix":
        """The one fix that does `first` and then this one."""
        return Fix(self.yaw + first.yaw, self.point(first.shift))

    def pose(self, rvec, tvec) -> tuple[np.ndarray, np.ndarray]:
        """The same camera, its house-to-camera pose given in the anchor's frame, in the area's frame."""
        R = cv2.Rodrigues(np.asarray(rvec, float))[0] @ self.R.T
        return cv2.Rodrigues(R)[0], (np.reshape(tvec, 3) - R @ self.shift).reshape(3, 1)

    def frame(self, f: FramePose) -> FramePose:
        rvec, tvec = self.pose(f.rvec, f.tvec)
        return replace(f, rvec=rvec, tvec=tvec)

    @classmethod
    def between(cls, anchor: FramePose, area: FramePose) -> tuple["Fix", float]:
        """The fix taking a reported pose to the located one, and the tilt in degrees that no such fix explains."""
        D = cv2.Rodrigues(area.rvec)[0].T @ cv2.Rodrigues(anchor.rvec)[0]
        turn = cls(float(np.arctan2(D[0, 2] - D[2, 0], D[0, 0] + D[2, 2])))
        tilt = float(np.degrees(np.arccos(np.clip(D[1, 1], -1, 1))))
        return cls(turn.yaw, area.center - turn.R @ anchor.center), tilt

    def gap(self, other: "Fix", at) -> tuple[float, float]:
        """How far apart two fixes put the anchor-frame point `at` (metres), and their yaw difference (degrees)."""
        turn = (other.yaw - self.yaw + np.pi) % (2 * np.pi) - np.pi
        return float(np.linalg.norm(self.point(at) - other.point(at))), float(np.degrees(abs(turn)))


def locate(guess: FramePose, feats, frames: list, match, n=30) -> FramePose | None:
    """Pose of a headset photo in the walkthrough's frame, from the n walkthrough photos nearest to the guess;
    None when too little of it is recognised."""
    seen = {}
    for pose, f in nearest(frames, guess.center, guess.forward)[:n]:
        for i, j in match(feats, f):
            seen.setdefault(int(i), []).append((pose, f.kp[j]))
    xyz, px = [], []
    for i, obs in seen.items():
        if len(obs) >= 2 and (t := triangulate([p for p, _ in obs], [k for _, k in obs])) is not None:
            xyz.append(t[0])
            px.append(feats.kp[i])
    if len(xyz) < MIN_POINTS:
        return None
    xyz, px = np.array(xyz, float), np.array(px, float)
    ok, rvec, tvec, inl = cv2.solvePnPRansac(xyz, px, guess.K, None, reprojectionError=4, iterationsCount=2000,
                                             flags=cv2.SOLVEPNP_SQPNP)
    if not ok or inl is None or len(inl) < max(MIN_POINTS, MIN_SHARE * len(xyz)):
        return None
    inl = inl.ravel()
    rvec, tvec = cv2.solvePnPRefineLM(xyz[inl], px[inl], guess.K, None, rvec, tvec)
    return FramePose(guess.seq, guess.K, rvec, tvec)


class FixFinder:
    """Turns located photos into a fix. One photo can be wrong by half a metre, so a new fix needs two in a row,
    from different views, that agree; a photo that agrees with the fix in use confirms it."""

    def __init__(self):
        self.fix, self.settled, self._pending = Fix(), False, None

    def unsettle(self) -> None:
        self.settled, self._pending = False, None

    def add(self, photo: FramePose, found: FramePose | None) -> bool:
        """photo: the pose the headset reported; found: the same photo located, or None. True when the fix changed."""
        new, tilt = (None, 0.0) if found is None else Fix.between(photo, found)
        if new is None or tilt > TILT_DEG:
            self._pending = None
            return False
        if self._agree(self.fix, new, photo):
            self.settled, self._pending = True, None
            return False
        self.settled = False
        if self._pending is None or not self._agree(self._pending[1], new, photo):
            self._pending = photo, new
            return False
        if not keep_frame(self._pending[0], photo):  # the same view repeats the same mistake
            return False
        self.fix, self.settled, self._pending = new, True, None
        return True

    @staticmethod
    def _agree(a: Fix, b: Fix, photo: FramePose) -> bool:
        m, deg = a.gap(b, photo.center)
        return m <= AGREE_M and deg <= AGREE_DEG
