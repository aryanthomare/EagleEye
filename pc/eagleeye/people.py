"""Floor position of a person from pose keypoints: by the ankles when visible, else by the head at a head height."""
import numpy as np

from eagleeye.geometry import camera_center, contact_cov, cross_sigma, floor_cov, pixel_to_ground, ray_height_at
from eagleeye.headpose import ANKLE_H, L_ANKLE, R_ANKLE, head_pixel
from eagleeye.tracker import Placement

DEFAULT_HEAD_H = 1.60  # ear level of an adult never seen whole
HEAD_H_SIGMA = 0.05


def match_pose(mask, poses):
    """First pose whose head pixel lies inside the detection mask."""
    h, w = mask.shape
    for k in poses:
        hp = head_pixel(k)
        if hp is None:
            continue
        u, v = np.round(hp[0]).astype(int)
        if 0 <= u < w and 0 <= v < h and mask[v, u]:
            return k
    return None


def place_person(kpts, calib, head_h) -> Placement | None:
    """head_h: this person's head height if known. The sample is the head height measured while the feet are visible."""
    c = calib
    hp = head_pixel(kpts)
    if kpts[L_ANKLE, 2] >= 0.5 and kpts[R_ANKLE, 2] >= 0.5:
        g = pixel_to_ground((kpts[L_ANKLE, :2] + kpts[R_ANKLE, :2]) / 2, c.K, c.D, c.rvec, c.tvec,
                            c.floor_y + ANKLE_H)
        if g is not None:
            g[1] = c.floor_y
            y = None if hp is None else ray_height_at(hp[0], c.K, c.D, c.rvec, c.tvec, g[[0, 2]])
            return Placement(g, contact_cov(c, g), None if y is None else y - c.floor_y)
    if hp is None:
        return None
    head_y = c.floor_y + (head_h or DEFAULT_HEAD_H)
    g = pixel_to_ground(hp[0], c.K, c.D, c.rvec, c.tvec, head_y)
    if g is None:
        return None  # head ray never reaches the head plane in range
    g[1] = c.floor_y
    C = camera_center(c)
    r = float(np.hypot(*(g - C)[[0, 2]]))
    sigma = np.clip(r * HEAD_H_SIGMA / max(abs(head_y - C[1]), 1e-3), 0.1, 10.0)  # a head level with the camera says nothing
    return Placement(g, floor_cov(c, g, sigma, cross_sigma(c, r)), approx=head_h is None)
