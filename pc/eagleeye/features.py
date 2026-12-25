"""DISK features + LightGlue matching, and straightened Wyze stills for room-scan placement.

torch/kornia are imported lazily inside Matcher so the unit suite runs without them.
"""
import threading
from dataclasses import dataclass

import cv2
import numpy as np

N_STILL, N_FRAME = 4096, 2048
STILL_LONG_SIDE = 1600


@dataclass
class Features:
    kp: np.ndarray    # (N, 2) float32, pixels of the image that was passed in
    desc: np.ndarray  # (N, 128) float32
    size: tuple[int, int]  # (w, h) of the image the keypoints are in


def geometric_filter(pa, pb, thresh_px=1.5) -> np.ndarray:
    """Boolean inlier mask of a MAGSAC fundamental-matrix fit; all False if it can't be fitted."""
    keep = np.zeros(len(pa), bool)
    if len(pa) >= 8:
        try:
            _, m = cv2.findFundamentalMat(np.asarray(pa, np.float32), np.asarray(pb, np.float32),
                                          cv2.USAC_MAGSAC, thresh_px, 0.999, 10000)
        except cv2.error:  # some hopeless sets of matches trip an assertion inside OpenCV
            m = None
        if m is not None:
            keep = m.ravel().astype(bool)
    return keep


def wyze_mask(w: int, h: int) -> np.ndarray:
    """True where a Wyze image is usable: False over the logo (bottom left) and timestamp (bottom right)."""
    y, x = np.mgrid[0:h, 0:w]
    return ~(((y >= 0.917 * h) & (x < 0.146 * w)) | ((y >= 0.926 * h) & (x >= 0.719 * w)))


class Matcher:
    def __init__(self, device="cuda"):
        import torch
        import kornia.feature as KF

        self._torch = torch
        self._KF = KF
        self._lock = threading.Lock()  # the scan and the caretaker share one matcher from two threads
        self.dev = torch.device(device)
        self.disk = KF.DISK.from_pretrained("depth").to(self.dev).eval()
        self.lg = KF.LightGlueMatcher("disk").to(self.dev).eval()

    def extract(self, image_bgr, n: int, mask=None) -> Features:
        """DISK keypoints on the image (cropped to a multiple of 16); keypoints on mask==False pixels are dropped."""
        h, w = image_bgr.shape[:2]
        h16, w16 = h // 16 * 16, w // 16 * 16
        rgb = cv2.cvtColor(np.ascontiguousarray(image_bgr[:h16, :w16]), cv2.COLOR_BGR2RGB)
        t = self._torch.from_numpy(rgb).permute(2, 0, 1)[None].float().div(255).to(self.dev)
        with self._lock, self._torch.inference_mode():
            f = self.disk(t, n)[0]
        kp = f.keypoints.cpu().numpy().astype(np.float32)
        desc = f.descriptors.cpu().numpy().astype(np.float32)
        if mask is not None and len(kp):
            xi = kp[:, 0].astype(int).clip(0, w - 1)
            yi = kp[:, 1].astype(int).clip(0, h - 1)
            ok = np.asarray(mask, bool)[yi, xi]
            kp, desc = kp[ok], desc[ok]
        return Features(kp, desc, (w, h))

    def match(self, a: Features, b: Features) -> np.ndarray:
        """(M, 2) index pairs (into a.kp, b.kp) from LightGlue that pass the geometric filter."""
        if len(a.kp) < 8 or len(b.kp) < 8:
            return np.zeros((0, 2), int)
        torch, KF, dev = self._torch, self._KF, self.dev

        def prep(f):
            kp = torch.from_numpy(f.kp).to(dev)
            laf = KF.laf_from_center_scale_ori(kp[None], torch.ones(1, len(kp), 1, 1, device=dev))
            return torch.from_numpy(f.desc).to(dev).float(), laf, torch.tensor([f.size[1], f.size[0]], device=dev)

        (da, la, hwa), (db, lb, hwb) = prep(a), prep(b)
        with self._lock, torch.inference_mode():
            _, idx = self.lg(da, db, la, lb, hw1=hwa, hw2=hwb)
        idx = idx.cpu().numpy()
        if len(idx) < 8:
            return np.zeros((0, 2), int)
        return idx[geometric_filter(a.kp[idx[:, 0]], b.kp[idx[:, 1]])]


def straighten(image, K, D, balance=0.3):
    """Undistort a fisheye image to a pinhole one. Returns (image_u, Knew, valid); valid excludes the
    black borders the undistortion creates and the masked logo/timestamp."""
    h, w = image.shape[:2]
    mask = wyze_mask(w, h)
    Knew = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(K, D, (w, h), np.eye(3), balance=balance)
    img = image.copy()
    img[~mask] = 0
    img_u = cv2.fisheye.undistortImage(img, K, D, Knew=Knew)
    valid = cv2.fisheye.undistortImage(mask.astype(np.uint8) * 255, K, D, Knew=Knew) > 200
    return img_u, Knew, valid


def to_raw(pts_u, Knew, K, D) -> np.ndarray:
    """Straightened-image pixels -> raw fisheye pixels."""
    p = np.asarray(pts_u, np.float64).reshape(-1, 2)
    n = (p - Knew[:2, 2]) / np.array([Knew[0, 0], Knew[1, 1]])
    return cv2.fisheye.distortPoints(n.reshape(-1, 1, 2), K, D).reshape(-1, 2)


@dataclass
class Still:
    camera: str
    feats: Features        # keypoints in straightened-image pixels (matching Knew)
    raw_kp: np.ndarray     # the same keypoints in raw fisheye pixels
    Knew: np.ndarray


def prepare_still(camera: str, image, calib, matcher: Matcher) -> Still:
    """Straighten a raw Wyze frame, extract features (on a copy downscaled to STILL_LONG_SIDE),
    and report the keypoints in full straightened-image pixels plus their raw fisheye positions."""
    img_u, Knew, valid = straighten(image, calib.K, calib.D)
    h, w = img_u.shape[:2]
    s = min(1.0, STILL_LONG_SIDE / max(h, w))
    if s < 1:
        small = cv2.resize(img_u, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        vsmall = cv2.resize(valid.astype(np.uint8), (small.shape[1], small.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    else:
        small, vsmall = img_u, valid
    f = matcher.extract(small, N_STILL, vsmall)
    kp = (f.kp / s).astype(np.float32)
    return Still(camera, Features(kp, f.desc, (w, h)), to_raw(kp, Knew, calib.K, calib.D), Knew)
