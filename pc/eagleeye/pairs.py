"""Stand-still pair collection and stream-latency estimation."""
from collections import deque
from dataclasses import dataclass

import numpy as np

from eagleeye.headpose import ankle_pair, head_pair
from eagleeye.link import HeadsetPose


@dataclass
class Pair:
    pixel: np.ndarray   # (2,)
    point: np.ndarray   # (3,) house frame
    kind: str           # "head" | "ankle"


class PairCollector:
    def __init__(self, still_s=2.0, max_drift_m=0.03, max_px_std=3.0, min_det_frac=0.8, min_move_m=0.5,
                 max_latency_s=2.0):
        # Frames show the wearer up to max_latency_s late, so the headset must be still for
        # still_s + max_latency_s while only the last still_s of frames are judged.
        self.still_s, self.max_drift_m, self.max_px_std = still_s, max_drift_m, max_px_std
        self.max_latency_s = max_latency_s
        self.min_det_frac, self.min_move_m = min_det_frac, min_move_m
        self.poses: deque[HeadsetPose] = deque()
        self.frames: deque[tuple[float, np.ndarray | None]] = deque()
        self.last_spot = None

    def add_pose(self, p: HeadsetPose):
        self.poses.append(p)

    def add_frame(self, t: float, kpts):
        self.frames.append((t, kpts))

    def poll(self, now: float, floor_y: float | None) -> list[Pair]:
        start = now - self.still_s
        pose_start = start - self.max_latency_s
        while self.poses and self.poses[0].t < pose_start:
            self.poses.popleft()
        while self.frames and self.frames[0][0] < start:
            self.frames.popleft()
        # the pose window must be (nearly) fully covered by headset samples
        if len(self.poses) < 2 or self.poses[0].t > pose_start + 0.1 * self.still_s or not self.frames:
            return []

        pos = np.array([p.pos for p in self.poses])
        mean_pos = pos.mean(axis=0)
        if np.linalg.norm(pos - mean_pos, axis=1).max() >= self.max_drift_m:
            return []
        if self.last_spot is not None and np.linalg.norm(mean_pos - self.last_spot) < self.min_move_m:
            return []
        U, _, Vt = np.linalg.svd(np.mean([p.R for p in self.poses], axis=0))
        pose = HeadsetPose(now, mean_pos, U @ Vt)  # nearest rotation to the mean

        heads = [head_pair(k, pose) for _, k in self.frames if k is not None]
        heads = [h for h in heads if h is not None]
        head = self._stable(heads)
        if head is None:
            return []
        out = [Pair(*head, "head")]
        if floor_y is not None:
            ankles = [ankle_pair(k, pose, floor_y) for _, k in self.frames if k is not None]
            ankle = self._stable([a for a in ankles if a is not None])
            if ankle is not None:
                out.append(Pair(*ankle, "ankle"))
        self.last_spot = mean_pos
        return out

    def _stable(self, pairs):
        """Average (pixel, point) pairs if detected often enough and the pixel held still."""
        if len(pairs) < self.min_det_frac * len(self.frames):
            return None
        px = np.array([p[0] for p in pairs])
        if np.sqrt(px.var(axis=0).sum()) >= self.max_px_std:
            return None
        return px.mean(axis=0), np.mean([p[1] for p in pairs], axis=0)


def estimate_latency(t_a, x_a, t_b, x_b, max_lag_s=3.0, dt=0.02) -> float:
    """Lag (s, >= 0) of signal b behind signal a, at peak normalized cross-correlation."""
    t0, t1 = max(t_a[0], t_b[0]), min(t_a[-1], t_b[-1])
    grid = np.arange(t0, t1, dt)
    a = np.interp(grid, t_a, x_a)
    b = np.interp(grid, t_b, x_b)
    best, best_lag = -np.inf, 0.0
    for k in range(int(max_lag_s / dt) + 1):
        aa, bb = a[: len(a) - k], b[k:]
        if len(aa) < 10:
            break
        c = np.corrcoef(aa, bb)[0, 1]
        if c > best:
            best, best_lag = c, k * dt
    return best_lag
