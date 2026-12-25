"""Coloured 3D room map: points triangulated from pairs of nearby, posed headset frames."""
from typing import Callable

import numpy as np

from eagleeye.features import Features
from eagleeye.headcam import FramePose, HeadFrame
from eagleeye.triangulate import triangulate

PAIR_WITH, PAIR_MIN_M, PAIR_MAX_M, PAIR_MAX_DEG, MAX_POINTS = 3, 0.10, 1.5, 45.0, 200_000


class RoomMap:
    def __init__(self, match: Callable[[Features, Features], np.ndarray]):
        self._match = match
        # per earlier frame: pose, features (float16 desc), point id per keypoint (-1 none), centre, forward
        self._frames: list[tuple[FramePose, Features, np.ndarray, np.ndarray, np.ndarray]] = []
        self._obs: list[list[tuple[int, np.ndarray]]] = []  # per point: (frame index, pixel)
        self._n = 0
        self._cols = [np.empty((1024,) + s, d) for s, d in
                      [((3,), np.float32), ((3,), np.uint8), ((128,), np.float16), ((), np.int32)]]

    xyz = property(lambda s: s._cols[0][:s._n])
    rgb = property(lambda s: s._cols[1][:s._n])
    desc = property(lambda s: s._cols[2][:s._n])
    n_obs = property(lambda s: s._cols[3][:s._n])

    def _partners(self, center, fwd) -> list[int]:
        """The PAIR_WITH most recent earlier frames at a useful baseline and a similar viewing direction."""
        out = []
        for i in range(len(self._frames) - 1, -1, -1):
            _, _, _, c, f = self._frames[i]
            if (PAIR_MIN_M <= np.linalg.norm(c - center) <= PAIR_MAX_M
                    and np.degrees(np.arccos(np.clip(f @ fwd, -1, 1))) <= PAIR_MAX_DEG):
                out.append(i)
                if len(out) == PAIR_WITH:
                    break
        return out

    def _append(self, xyz, rgb, desc) -> int:
        if self._n == len(self._cols[0]):
            self._cols = [np.concatenate([c, np.empty_like(c)]) for c in self._cols]
        for col, v in zip(self._cols, (xyz, rgb, desc, 2)):
            col[self._n] = v
        self._n += 1
        return self._n - 1

    def add_frame(self, frame: HeadFrame, feats: Features) -> int:
        """Pair the frame with nearby earlier ones and grow the map; returns the number of new points."""
        pose = FramePose(frame.seq, frame.K, frame.rvec, frame.tvec)
        fi = len(self._frames)
        pid = np.full(len(feats.kp), -1, np.int64)
        partners = self._partners(pose.center, pose.forward)
        self._frames.append((pose, Features(feats.kp, feats.desc.astype(np.float16), feats.size),
                             pid, pose.center, pose.forward))
        h, w = frame.image.shape[:2]
        new = 0
        for ei in partners:
            epose, efeats, epid, _, _ = self._frames[ei]
            for ia, ib in self._match(efeats, feats):
                if pid[ib] >= 0:  # attached already by a closer partner
                    continue
                p, pix = epid[ia], feats.kp[ib]
                if p >= 0:
                    obs = self._obs[p] + [(fi, pix)]
                    res = triangulate([self._frames[f][0] for f, _ in obs], np.array([o[1] for o in obs]))
                    if res is not None and res[1][-1]:
                        self._cols[0][p] = res[0]
                        self._obs[p] = [o for o, k in zip(obs, res[1]) if k]
                        self._cols[3][p] = len(self._obs[p])
                        pid[ib] = p
                elif self._n < MAX_POINTS:
                    res = triangulate([epose, pose], np.array([efeats.kp[ia], pix]))
                    if res is not None:
                        x, y = np.clip(np.round(pix).astype(int), 0, [w - 1, h - 1])
                        p = self._append(res[0], frame.image[y, x][::-1], feats.desc[ib])
                        self._obs.append([(ei, efeats.kp[ia]), (fi, pix)])
                        epid[ia] = pid[ib] = p
                        new += 1
        return new

    def points_since(self, n: int) -> tuple[np.ndarray, np.ndarray]:
        return self.xyz[n:].copy(), self.rgb[n:].copy()

    def arrays(self) -> dict:
        return {"points_xyz": self.xyz.copy(), "points_rgb": self.rgb.copy(),
                "points_desc": self.desc.copy(), "points_nobs": self.n_obs.copy()}
