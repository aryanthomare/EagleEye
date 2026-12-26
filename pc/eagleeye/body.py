"""Floor position of a person from a 3D body model (NLF), so sitting or partly hidden people are placed too.

The model gives a whole body with its distance from one image. Seen feet lock it to the floor, which also shows how far
off the model's size guess is for this person; that correction is reused when the feet are hidden.
"""
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from eagleeye.geometry import camera_center, contact_cov, cross_sigma, floor_cov
from eagleeye.headpose import ANKLE_H
from eagleeye.tracker import Placement

# github.com/isarandi/nlf release v0.3.2, non-commercial research use only; kept at the repo root (setup: pc/README.md)
NLF_WEIGHTS = Path(__file__).resolve().parents[2] / "nlf_l_multi_0.3.2.patch6.torchscript"
PELVIS, HIPS, ANKLES, HEAD = 0, (1, 2), (7, 8), 15  # SMPL joint order
BONES = [(0, 1), (1, 4), (4, 7), (7, 10), (0, 2), (2, 5), (5, 8), (8, 11), (0, 3), (3, 6), (6, 9), (9, 12), (12, 15),
         (9, 13), (13, 16), (16, 18), (18, 20), (20, 22), (9, 14), (14, 17), (17, 19), (19, 21), (21, 23)]
SEEN_SIGMA_M = 0.20          # an ankle the model is less sure of than this is a guess
SCALE_RANGE = (0.6, 1.2)     # beyond this the feet are not on the floor (up on a couch), or the body is wrong
MAX_ANKLE_M = 0.30           # same, by the model's own size: a high camera hardly sees the difference in scale
NOBODY_SIGMA_M = 0.5         # surest joint of a hand taken for a person: 2.2; of real people, however hidden: 0.02-0.19
SAME_BODY_M = 0.25           # median joint gap of one person found twice: 0.04; people side by side are 0.45 apart
RANGE_SIGMA, RANGE_SIGMA_NO_HIPS, SIZE_SIGMA = 0.05, 0.10, 0.08  # shares of the distance


@dataclass
class Body:
    joints: np.ndarray  # (24, 3) metres, camera frame
    px: np.ndarray      # (24, 2) image pixels
    sigma: np.ndarray   # (24,) metres, the model's own uncertainty
    verts: np.ndarray | None = None  # (N, 3) metres, camera frame: the body's surface


class BodyModel:
    def __init__(self, weights=NLF_WEIGHTS):
        import torch
        import torchvision  # noqa: F401  (the saved model needs its nms operator)
        self._torch = torch
        self.model = torch.jit.load(str(weights), map_location="cuda").eval()

    def estimate(self, frame_bgr, boxes_xyxy, calib) -> list[Body]:
        """One Body per box, in order."""
        return self.estimate_many([(frame_bgr, boxes_xyxy, calib)])[0]

    def estimate_many(self, pictures) -> list[list[Body]]:
        """pictures: (frame, boxes, calib) each. Three pictures at once take hardly longer than one."""
        out, seen = [[] for _ in pictures], [i for i, (_, boxes, _) in enumerate(pictures) if len(boxes)]
        if not seen:
            return out
        torch = self._torch
        tensor = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device="cuda")
        frames, boxes, calibs = zip(*(pictures[i] for i in seen))
        # smaller pictures get a black edge on the right and below, which leaves the lens numbers as they are
        images = np.zeros((len(seen), max(f.shape[0] for f in frames), max(f.shape[1] for f in frames), 3), np.uint8)
        for image, f in zip(images, frames):
            image[:f.shape[0], :f.shape[1]] = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
        corners = [np.asarray(b, float) for b in boxes]
        # unoptimized is as fast, and doesn't freeze for seconds at each new number of people or pictures
        # four distortion numbers select the model's fisheye lens
        with torch.inference_mode(), torch.jit.optimized_execution(False):
            r = self.model.estimate_smpl_batched(
                torch.from_numpy(images).cuda().permute(0, 3, 1, 2), [tensor(np.c_[b[:, :2], b[:, 2:] - b[:, :2]]) for b in corners],
                intrinsic_matrix=tensor([c.K for c in calibs]), distortion_coeffs=tensor([np.ravel(c.D) for c in calibs]))
        for k, i in enumerate(seen):
            joints, px, sigma, verts = (r[name][k].float().cpu().numpy() for name in
                                        ("joints3d", "joints2d", "joint_uncertainties", "vertices3d"))
            out[i] = [Body(j / 1000, p, s / 1000, v / 1000) for j, p, s, v in zip(joints, px, sigma, verts)]
        return out


def real_people(bodies) -> list[int]:
    """Indices of the bodies to keep: not those without any sure joint, and each person once, by their surest body."""
    kept = []
    for i in sorted(range(len(bodies)), key=lambda i: bodies[i].sigma.mean()):
        gaps = (np.median(np.linalg.norm(bodies[i].joints - bodies[k].joints, axis=1)) for k in kept)
        if not bodies[i].sigma.min() > NOBODY_SIGMA_M and not any(g < SAME_BODY_M for g in gaps):
            kept.append(i)
    return sorted(kept)


def _inside(px, mask, near=0) -> bool:
    """In the picture and on the mask, or at most `near` pixels beside it."""
    u, v = np.round(px).astype(int)
    return bool(0 <= v < mask.shape[0] and 0 <= u < mask.shape[1]
                and mask[max(0, v - near):v + near + 1, max(0, u - near):u + near + 1].any())


def _box(body, R, C, s, pos) -> np.ndarray | None:
    """(2, 3) lowest and highest corner of the body's surface from `pos`, its place on the floor."""
    if body.verts is None:
        return None
    v = C + body.verts @ R * s - pos
    box = np.array([v.min(0), v.max(0)])
    if box[0, 1] < MAX_ANKLE_M:  # standing or sitting; higher up they lie on something
        box[0, 1] = 0.0
    return box


def head_position(body, pos, calib) -> np.ndarray:
    """House-frame head joint of a body whose pelvis was placed over `pos`."""
    C, J = camera_center(calib), body.joints @ cv2.Rodrigues(np.asarray(calib.rvec, float))[0]
    return C + J[HEAD] * np.linalg.norm((pos - C)[[0, 2]]) / np.linalg.norm(J[PELVIS, [0, 2]])


def place_body(body: Body, mask, calib, scale=None) -> Placement | None:
    """scale: this person's size correction, if their feet were ever seen. The sample is the correction measured this
    frame. Scaling a body about the camera moves it along the line of sight without moving it in the image."""
    if not (np.isfinite(body.joints).all() and np.isfinite(body.px).all()) or body.joints[PELVIS, 2] <= 0:
        return None
    C = camera_center(calib)
    R = cv2.Rodrigues(np.asarray(calib.rvec, float))[0]
    J = body.joints @ R  # house axes, from the camera
    rows = np.flatnonzero(mask.any(1))
    if len(rows) == 0:
        return None
    near = max(1, round(0.03 * (rows[-1] - rows[0] + 1)))
    seen = [a for a in ANKLES if body.sigma[a] < SEEN_SIGMA_M and _inside(body.px[a], mask, near)]
    if seen:
        drop = min(J[a, 1] for a in seen)
        s = (calib.floor_y + ANKLE_H - C[1]) / drop if drop < 0 else np.inf
        if SCALE_RANGE[0] <= s <= SCALE_RANGE[1] and C[1] + drop - calib.floor_y <= MAX_ANKLE_M:
            pos = C + J[PELVIS] * s
            pos[1] = calib.floor_y
            return Placement(pos, contact_cov(calib, pos), float(s), box=_box(body, R, C, s, pos))
    s = 1.0 if scale is None else scale
    pos = C + J[PELVIS] * s
    pos[1] = calib.floor_y
    r = float(np.hypot(*(pos - C)[[0, 2]]))
    share = RANGE_SIGMA if any(_inside(body.px[i], mask) for i in HIPS) else RANGE_SIGMA_NO_HIPS
    if scale is None:
        share = np.hypot(share, SIZE_SIGMA)
    return Placement(pos, floor_cov(calib, pos, share * r, cross_sigma(calib, r)), approx=scale is None,
                     box=_box(body, R, C, s, pos))
