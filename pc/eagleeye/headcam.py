"""Quest passthrough-camera frames -> house-frame OpenCV poses.

The headset sends anchor-local Unity poses; everything here comes out in the house frame
(y up) with OpenCV camera conventions (rvec, tvec = house -> camera).
"""
from dataclasses import dataclass

import cv2
import numpy as np

from eagleeye.geometry import unity_quat_to_house_R, unity_to_house

_CV_FROM_HOUSE_CAM = np.diag([1.0, -1.0, -1.0])  # house-frame camera is x right, y up, -z forward


@dataclass
class FramePose:
    seq: int
    K: np.ndarray
    rvec: np.ndarray
    tvec: np.ndarray

    @property
    def center(self) -> np.ndarray:
        return (-cv2.Rodrigues(self.rvec)[0].T @ self.tvec.reshape(3))

    @property
    def forward(self) -> np.ndarray:
        return cv2.Rodrigues(self.rvec)[0][2].copy()


@dataclass
class HeadFrame(FramePose):
    t: float
    image: np.ndarray  # BGR, upright
    floor_y: float | None


def quest_K(focal, principal, sensor, size) -> np.ndarray:
    """Intrinsics of the delivered image: a centred crop of the sensor with the image's aspect, scaled."""
    sensor = np.asarray(sensor, float)
    size = np.asarray(size, float)
    scale = size / sensor
    crop = sensor * scale / scale.max()
    off = (sensor - crop) / 2
    s = size[0] / crop[0]
    return np.array([[focal[0] * s, 0, (principal[0] - off[0]) * s],
                     [0, focal[1] * s, (principal[1] - off[1]) * s],
                     [0, 0, 1.0]])


def quest_pose(pos, rot) -> tuple[np.ndarray, np.ndarray]:
    """rvec, tvec from the anchor-local Unity camera position and quaternion (x, y, z, w)."""
    R = (unity_quat_to_house_R(rot) @ _CV_FROM_HOUSE_CAM).T
    tvec = -R @ unity_to_house(pos)
    return cv2.Rodrigues(R)[0].reshape(3, 1), tvec.reshape(3, 1)


def _nums(meta, key, n) -> np.ndarray:
    v = np.asarray(meta[key], dtype=float)
    if v.shape != (n,) or not np.isfinite(v).all():
        raise ValueError(f"bad {key}")
    return v


def parse_frame(meta: dict, jpeg: bytes) -> HeadFrame:
    """Validate one wire frame; raises ValueError on anything malformed."""
    try:
        seq, t = int(meta["seq"]), float(meta["t"])
        focal, principal = _nums(meta, "focal", 2), _nums(meta, "principal", 2)
        sensor, size = _nums(meta, "sensor", 2), _nums(meta, "size", 2)
        pos, rot = _nums(meta, "pos", 3), _nums(meta, "rot", 4)
        floor = meta.get("floor")
        floor = None if floor is None else float(floor)
    except (KeyError, TypeError, OverflowError, AttributeError) as e:
        raise ValueError(f"bad frame meta: {e!r}") from e
    if not np.isfinite(t) or (floor is not None and not np.isfinite(floor)):
        raise ValueError("non-finite t/floor")
    if (sensor <= 0).any() or (size <= 0).any() or (focal <= 0).any():
        raise ValueError("non-positive sensor/size/focal")
    if np.linalg.norm(rot) < 0.5:
        raise ValueError("bad quaternion")
    try:
        image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    except cv2.error:  # an empty body
        image = None
    if image is None:
        raise ValueError("not a JPEG")
    if (image.shape[1], image.shape[0]) != tuple(size.astype(int)):
        raise ValueError("image size does not match meta size")
    rvec, tvec = quest_pose(pos, rot)
    return HeadFrame(seq, quest_K(focal, principal, sensor, size), rvec, tvec, t, image, floor)
