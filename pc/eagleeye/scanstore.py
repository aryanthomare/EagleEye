"""On-disk storage for one room scan: headset frames, camera stills, poses and the finished map.

Layout of <root>/<scan id>/: frames/<seq>.jpg, stills/<camera>.jpg, frames.json, map.npz.
The images are only needed while the scan runs; delete_images() removes them and keeps the rest.
"""
import json
import os
import shutil
from pathlib import Path

import cv2
import numpy as np

from eagleeye.headcam import FramePose, HeadFrame

MOVE_M, TURN_DEG = 0.10, 10.0  # a frame is kept after moving this far or turning this much since the last kept one


def _data_root() -> Path:
    """Outside OneDrive and the repo: scan data is bulky and shows the inside of the house."""
    if os.name == "nt":
        return Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local") / "EagleEye"
    return Path.home() / ".local" / "share" / "eagleeye"


def scan_root() -> Path:
    return _data_root() / "scans"


def area_root() -> Path:
    return _data_root() / "areas"


def keep_frame(last: FramePose | None, f: FramePose) -> bool:
    if last is None:
        return True
    if np.linalg.norm(f.center - last.center) >= MOVE_M:
        return True
    cos = np.clip(float(f.forward @ last.forward), -1.0, 1.0)
    return bool(np.degrees(np.arccos(cos)) >= TURN_DEG)


def floor_ok(frames: list[FramePose], floor_y: float) -> bool:
    """A standing or sitting wearer's head is 1.0-2.1 m above the floor for most of a walk."""
    return 2 * sum(1.0 <= f.center[1] - floor_y <= 2.1 for f in frames) > len(frames)


def nearest(frames: list, center, forward) -> list:
    """Photos taken closest to this place and direction first: a metre away counts as much as 45 degrees."""
    def far(fr):
        p = fr[0]
        return np.linalg.norm(p.center - center) + np.degrees(np.arccos(np.clip(p.forward @ forward, -1, 1))) / 45
    return sorted(frames, key=far)


class ScanStore:
    def __init__(self, root: Path, scan_id: str):
        self.dir = Path(root) / scan_id
        self.dir.mkdir(parents=True, exist_ok=True)

    def add_frame(self, f: HeadFrame, jpeg: bytes) -> None:
        (self.dir / "frames").mkdir(exist_ok=True)
        (self.dir / "frames" / f"{f.seq}.jpg").write_bytes(jpeg)

    def add_still(self, camera: str, image: np.ndarray) -> None:
        (self.dir / "stills").mkdir(exist_ok=True)
        if not cv2.imwrite(str(self.dir / "stills" / f"{camera}.jpg"), image):
            raise OSError(f"could not write still for {camera}")

    def delete_images(self) -> None:
        for d in ("frames", "stills"):
            shutil.rmtree(self.dir / d, ignore_errors=True)

    def save_meta(self, frames: list[FramePose], floor_y: float | None) -> None:
        (self.dir / "frames.json").write_text(json.dumps({
            "floor_y": floor_y,
            "frames": [{"seq": f.seq, "K": f.K.tolist(), "rvec": f.rvec.ravel().tolist(), "tvec": f.tvec.ravel().tolist()}
                       for f in frames]}))

    def save_map(self, arrays: dict) -> None:
        np.savez_compressed(self.dir / "map.npz", **arrays)


def load_poses(dir) -> tuple[float | None, list[FramePose]]:
    """(floor height, photo poses by seq) of a finished scan."""
    meta = json.loads((Path(dir) / "frames.json").read_text())
    return meta["floor_y"], [FramePose(f["seq"], np.array(f["K"]), np.array(f["rvec"]).reshape(3, 1), np.array(f["tvec"]).reshape(3, 1))
                             for f in sorted(meta["frames"], key=lambda f: f["seq"])]


def load_map(dir) -> dict:
    with np.load(Path(dir) / "map.npz", allow_pickle=False) as z:
        return {k: z[k] for k in z.files}
