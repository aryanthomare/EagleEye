"""Camera URLs and per-camera calibration files (JSON, arrays stored as lists)."""
import json
import threading
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

import numpy as np

_ARRAYS = ("K", "D", "rvec", "tvec")


ROTATIONS = ("cw", "ccw", "180")


@dataclass
class CameraSource:
    url: str
    rotate: str | None = None  # applied to every frame; the doorbell via go2rtc arrives sideways ("cw")


def load_cameras(path="cameras.json") -> dict[str, CameraSource]:
    """cameras.json: {"name": "<url>"} or {"name": {"url": "<url>", "rotate": "cw" | "ccw" | "180"}}."""
    out = {}
    for name, v in json.loads(Path(path).read_text()).items():
        src = CameraSource(v) if isinstance(v, str) else CameraSource(v["url"], v.get("rotate"))
        if src.rotate not in (None, *ROTATIONS):
            raise ValueError(f"camera '{name}': rotate must be one of {ROTATIONS}, got {src.rotate!r}")
        out[name] = src
    return out


@dataclass
class CameraCalib:
    name: str
    image_size: tuple[int, int]
    K: np.ndarray
    D: np.ndarray
    reproj_px: float
    rvec: np.ndarray | None = None
    tvec: np.ndarray | None = None
    floor_y: float | None = None
    pose_reproj_px: float | None = None
    latency_s: float | None = None
    scan_id: str | None = None  # the room scan that placed the camera
    lens_from: str | None = None  # where K and D come from: "board" | "walk"; None: a file from before 2026-12-23 (board)


CALIB_LOCK = threading.RLock()  # held from reading a calibration to writing it back: a worker places cameras


def save_latency(name: str, latency_s: float, dir="calib") -> None:
    with CALIB_LOCK:
        save_calib(replace(load_calib(name, dir), latency_s=latency_s), dir)


def save_calib(c: CameraCalib, dir="calib") -> Path:
    d = asdict(c)
    for k in _ARRAYS:
        if d[k] is not None:
            d[k] = np.asarray(d[k], dtype=float).tolist()
    d["image_size"] = list(c.image_size)
    path = Path(dir) / f"{c.name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(d, indent=2))
    return path


def load_calib(name: str, dir="calib") -> CameraCalib:
    path = Path(dir) / f"{name}.json"
    if not path.exists():
        raise FileNotFoundError(f"no calibration for camera '{name}' at {path}")
    d = json.loads(path.read_text())
    d = {f.name: d.get(f.name) for f in fields(CameraCalib)}
    for k in _ARRAYS:
        if d[k] is not None:
            d[k] = np.array(d[k], dtype=float)
    d["image_size"] = tuple(d["image_size"])
    return CameraCalib(**d)
