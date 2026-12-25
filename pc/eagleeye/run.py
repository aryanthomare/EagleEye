"""Helpers for the panel's Accuracy step: box sizes per label and the err/jitter readout."""
import numpy as np

DEFAULT_SIZE = (0.4, 0.6, 0.4)  # w, h, d metres
SIZES = {"person": (0.5, 1.8, 0.5)}
STATS_WINDOW = 30


def size_for(label: str):
    return SIZES.get(label, DEFAULT_SIZE)


def base_and_size(track):
    """(centre of the box's underside, (w, h, d)) of a track: the body's own box if it has one."""
    if track.box is None:
        return track.pos, size_for(track.label)
    lo, hi = track.box
    return track.pos + [(lo[0] + hi[0]) / 2, lo[1], (lo[2] + hi[2]) / 2], hi - lo


def track_stats(estimates, truth):
    """(err_m, jitter_m) on the floor plane (x, z): median estimate vs truth, RMS spread around the median."""
    if len(estimates) < 5:
        return None, None
    xz = np.asarray(estimates, dtype=float)[:, [0, 2]]
    med = np.median(xz, axis=0)
    jitter = float(np.sqrt(np.mean(np.sum((xz - med) ** 2, axis=1))))
    err = None if truth is None else float(np.linalg.norm(med - np.asarray(truth, dtype=float)[[0, 2]]))
    return err, jitter
