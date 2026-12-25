"""Floor position of an object from its outline: by its floor contact when the bottom is visible, else by comparing the
visible part's width with the widths remembered from when it was whole.

Whether the bottom is visible is decided by what changed since the track's anchor (contact distance, full width). A
hidden bottom moves the lowest visible point away, and the object seems to grow by about as much. If only the width
changes, it turned or something at its side uncovered it; if only the distance changes, it was moved in full view.
"""
from dataclasses import dataclass

import numpy as np

from eagleeye.detector import base_pixel
from eagleeye.geometry import camera_center, contact_cov, cross_sigma, floor_cov, pixel_to_ground, ray_angles
from eagleeye.tracker import Placement

BIN_M, BINS = 0.05, 50  # a width profile covers the top 2.5 m of an object
EDGE_PX = 3             # an outline this close to the image border is cut off by it
CHANGED, SAME = 0.10, 0.05  # log ratios to the anchor: a real change, and noise
MAX_MISS, TIE = 0.10, 0.02  # mean width error of a distance that fits; this close to the best fits as well
AGREES = 0.97           # remembered width and floor contact give the same distance: nothing is hidden
WIDTH_SIGMA = 0.10      # distance from a remembered width, as a share of the distance
UNKNOWN_RANGE_M = 10.0  # range sigma when only the direction is known
NO_CONTACT_M = 3.0      # where to put an object of unknown range whose lowest pixel never meets the floor


def _rows(mask, calib):
    """Per visible row, top to bottom: left and right azimuth, slope of its middle."""
    v = np.flatnonzero(mask.any(1))
    left = mask[v].argmax(1)
    right = mask.shape[1] - 1 - mask[v][:, ::-1].argmax(1)
    az, slope = ray_angles(np.c_[np.r_[left, right, (left + right) / 2], np.r_[v, v, v]], calib)
    (a, b, _), (_, _, s) = az.reshape(3, -1), slope.reshape(3, -1)
    ok = np.isfinite(a) & np.isfinite(b) & np.isfinite(s)
    return a[ok], b[ok], s[ok]


def _turn(a, b):
    return np.angle(np.exp(1j * (b - a)))


@dataclass
class Outline:
    """What one mask says about its object, measured once however many tracks it is compared with."""
    left: np.ndarray            # azimuth per visible row, top to bottom
    right: np.ndarray
    slope: np.ndarray
    contact: np.ndarray | None  # floor point under the lowest pixel
    r: float | None             # its floor distance from the camera
    profile: np.ndarray | None  # width profile if the lowest pixel is the object's floor contact
    cut_bottom: bool            # cut off by the image border
    cut_else: bool


def measure(mask, calib) -> Outline | None:
    c, bp = calib, base_pixel(mask)
    if bp is None:
        return None
    a, b, s = _rows(mask, c)
    if len(s) == 0:
        return None
    h, w = mask.shape
    rows, cols = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
    g = pixel_to_ground(bp, c.K, c.D, c.rvec, c.tvec, c.floor_y)
    r = None if g is None else float(np.hypot(*(g - camera_center(c))[[0, 2]]))
    return Outline(a, b, s, g, r, None if r is None else _profile(a, b, s, r), bool(rows[-1] >= h - EDGE_PX),
                   bool(rows[0] < EDGE_PX or cols[0] < EDGE_PX or cols[-1] >= w - EDGE_PX))


def _profile(a, b, s, r) -> np.ndarray | None:
    """Entry i: the widest extent (m) within the top (i + 1) * BIN_M of the object, seen from floor distance r.
    Below its base the last value repeats."""
    out = np.zeros(BINS)
    depth = np.clip((r * (s[0] - s) / BIN_M).astype(int), 0, BINS - 1)
    np.maximum.at(out, depth, 2 * r * np.tan(np.abs(_turn(a, b)) / 2))
    out = np.maximum.accumulate(out)
    return out if out[0] > 0 else None


def range_from_profile(profile, o: Outline, r_max, near=None) -> tuple[float, float] | None:
    """(floor distance, sigma) at which the visible part has the widths of the same part of the remembered object. Some
    shapes fit at several distances: `near`, the track's distance, picks one and sigma covers the others."""
    r = np.arange(0.3, min(r_max, 10.0), 0.02)
    if len(r) == 0:
        return None
    # the visible part's own profile, as _profile measures it, for every r at once
    width = np.maximum.accumulate(np.abs(_turn(o.left, o.right)))
    drop = np.maximum.accumulate(o.slope[0] - o.slope)
    top = np.arange(BINS) * BIN_M / r[:, None]
    last = np.searchsorted(drop, top + BIN_M / r[:, None]) - 1
    miss = np.abs(2 * r[:, None] * np.tan(width[last] / 2) / profile - 1)
    miss = np.average(miss, axis=1, weights=top <= drop[-1])
    fits = miss < min(MAX_MISS, miss.min() + TIE)
    if not fits.any():
        return None
    m = np.r_[np.inf, miss, np.inf]
    best = r[fits & (miss <= m[:-2]) & (miss <= m[2:])]  # best fits only, so a track can't confirm itself
    best = float(best[0] if near is None else best[np.argmin(np.abs(best - near))])
    return best, max(WIDTH_SIGMA * best, float(np.abs(r[fits] - best).max()))


def place_object(o: Outline | None, calib, learned=None, near=None, anchor=None) -> Placement | None:
    """learned: the object's width profile, if it was ever seen whole; near: its track's floor distance from the camera;
    anchor: its track's (contact distance, full width). The sample is the width profile measured this frame, while the
    object is whole."""
    if o is None:
        return None
    by_width = None
    if learned is not None and not o.cut_else:
        by_width = range_from_profile(learned, o, np.inf if o.r is None else 1.02 * o.r, near)
    if not o.cut_bottom and o.r is not None:
        seen = Placement(o.contact, contact_cov(calib, o.contact))
        if o.cut_else or o.profile is None:
            return seen
        now = (o.r, float(o.profile[-1]))
        moved, grown = (0.0, 0.0) if anchor is None else np.log(np.divide(now, anchor))
        if not (abs(grown) > CHANGED and moved > abs(grown) / 2) or (by_width and by_width[0] > AGREES * o.r):
            if anchor is None or abs(grown) > CHANGED:
                seen.anchor = now
            elif abs(moved) > CHANGED and abs(grown) <= SAME:
                seen.anchor = (now[0], anchor[1])  # keep the first width: slow hiding must not creep into it
            if seen.anchor or abs(grown) <= SAME:
                seen.sample = o.profile
            return seen
    if by_width is None:  # only the direction is known
        r, sigma = near or o.r or NO_CONTACT_M, UNKNOWN_RANGE_M
    else:
        r, sigma = by_width
    sides = _turn(o.left[0], np.r_[o.left, o.right])
    mid = o.left[0] + (sides.min() + sides.max()) / 2  # direction of the outline's middle
    C = camera_center(calib)
    pos = np.array([C[0] + r * np.sin(mid), calib.floor_y, C[2] + r * np.cos(mid)])
    guess = near is None or sigma > 1.01 * WIDTH_SIGMA * r
    return Placement(pos, floor_cov(calib, pos, sigma, cross_sigma(calib, r)), approx=guess)
