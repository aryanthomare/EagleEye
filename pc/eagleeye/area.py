"""Areas: the space around one anchor, with every walkthrough of it and one reference view per camera.

Layout of <root>/<area id>/: area.json, walks/<scan id>.npz (each kept photo's pose, keypoints and descriptors),
views/<camera>.npz. No pictures. Everything is in the area's frame: the anchor frame of its first walkthrough.
"""
import argparse
import functools
import json
import os
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from eagleeye.features import N_FRAME, Features, Still
from eagleeye.fix import AGREE_DEG, AGREE_M, TILT_DEG, Fix, locate
from eagleeye.headcam import FramePose
from eagleeye.placement import CameraPlacement
from eagleeye.scanstore import area_root, floor_ok, load_poses, scan_root

JOIN_TRIES, JOIN_AGREE = 8, 3  # photos of a new walk looked up in the area, and how many must give the same fix
NEW_AREA_PHOTOS = 30  # a shorter walk that fits nowhere (Y pressed by accident) must not become the area in use

Frames = list[tuple[FramePose, Features]]


@dataclass
class Walk:
    id: str
    frames: Frames


@dataclass
class Reference:
    """What a camera saw when it was placed, and where that is in the room."""
    still: Still
    xyz: np.ndarray   # (N, 3), one row per still keypoint; NaN where it has no 3D point
    rvec: np.ndarray  # the calibration this view belongs to
    tvec: np.ndarray


def _write(path: Path, save) -> None:
    """A crash must not leave half a file under the real name."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        save(f)
    os.replace(tmp, path)


@functools.lru_cache(maxsize=8)
def _load_walk(path: Path, mtime_ns: int) -> Frames:
    with np.load(path, allow_pickle=False) as z:
        z = {k: z[k] for k in z.files}
    out, end = [], np.cumsum(z["n"])
    for i, e in enumerate(end):
        s = slice(e - z["n"][i], e)
        pose = FramePose(int(z["seq"][i]), z["K"][i], z["rvec"][i].reshape(3, 1), z["tvec"][i].reshape(3, 1))
        out.append((pose, Features(z["kp"][s], z["desc"][s], tuple(int(v) for v in z["size"][i]))))
    return out


class Area:
    def __init__(self, root: Path, id: str, floor_y: float | None):
        self.id, self.dir, self.floor_y = id, Path(root) / id, floor_y

    @classmethod
    def create(cls, root: Path, id: str, floor_y: float | None) -> "Area":
        a = cls(root, id, floor_y)
        a._save_meta()
        return a

    @classmethod
    def current(cls, root: Path) -> "Area | None":
        """The area walked last."""
        dirs = cls._newest_first(root)
        return cls._open(dirs[0]) if dirs else None

    @staticmethod
    def _newest_first(root: Path) -> list[Path]:
        """By last walk: scan ids sort by time. An area whose first walk could not be written comes last."""
        def last_walk(d: Path):
            return max((w.stem for w in (d / "walks").glob("*.npz")), default=""), d.name
        return sorted((p.parent for p in Path(root).glob("*/area.json")), key=last_walk, reverse=True)

    @classmethod
    def _open(cls, d: Path) -> "Area | None":
        try:
            floor = json.loads((d / "area.json").read_text())["floor_y"]
            return cls(d.parent, d.name, None if floor is None else float(floor))
        except (OSError, ValueError, KeyError, TypeError):
            return None

    @classmethod
    def all(cls, root: Path) -> "list[Area]":
        """Every readable area, the one walked last first."""
        return [a for d in cls._newest_first(root) if (a := cls._open(d)) is not None]

    def _save_meta(self) -> None:
        _write(self.dir / "area.json", lambda f: f.write(json.dumps({"floor_y": self.floor_y}).encode()))

    def frames(self) -> Frames:
        """Every photo of every walkthrough."""
        files = sorted((self.dir / "walks").glob("*.npz"))
        return [fr for p in files for fr in _load_walk(p, p.stat().st_mtime_ns)]

    def add_walk(self, walk: Walk, floor_y: float | None = None) -> None:
        """Adds the walkthrough to the ones already there; floor_y replaces the area's floor when given."""
        poses, feats = [p for p, _ in walk.frames], [f for _, f in walk.frames]
        arrays = {"seq": [p.seq for p in poses], "K": [p.K for p in poses],
                  "rvec": [np.ravel(p.rvec) for p in poses], "tvec": [np.ravel(p.tvec) for p in poses],
                  "size": [f.size for f in feats], "n": [len(f.kp) for f in feats],
                  "kp": np.vstack([f.kp for f in feats]).astype(np.float32),
                  "desc": np.vstack([f.desc for f in feats]).astype(np.float16)}
        _write(self.dir / "walks" / f"{walk.id}.npz", lambda f: np.savez(f, **arrays))
        if floor_y is not None:
            self.set_floor(floor_y)

    def set_floor(self, y: float) -> None:
        self.floor_y = float(y)
        self._save_meta()

    def join(self, walk: Walk, match) -> Fix | None:
        """What takes the walk's frame to this area's: several of its photos must be found here and agree."""
        frames, found = self.frames(), []
        for i in np.unique(np.linspace(0, len(walk.frames) - 1, JOIN_TRIES).astype(int)):
            pose, feats = walk.frames[i]
            if (there := locate(pose, feats, frames, match)) is not None:
                fix, tilt = Fix.between(pose, there)
                if tilt <= TILT_DEG:
                    found.append((fix, pose, there))

        def agree(fix):
            gaps = [(fix.gap(f, p.center), (f, p, there)) for f, p, there in found]
            return [x for (m, deg), x in gaps if m <= AGREE_M and deg <= AGREE_DEG]
        best = max((agree(f) for f, _, _ in found), key=len, default=[])
        if len(best) < JOIN_AGREE:
            return None
        turn = Fix(float(np.angle(np.mean([np.exp(1j * f.yaw) for f, _, _ in best]))))
        return Fix(turn.yaw, np.mean([there.center - turn.R @ p.center for _, p, there in best], axis=0))

    def reference(self, camera: str) -> Reference | None:
        path = self.dir / "views" / f"{camera}.npz"
        if not path.exists():
            return None
        with np.load(path, allow_pickle=False) as z:
            still = Still(camera, Features(z["kp"], z["desc"], tuple(int(v) for v in z["size"])), z["raw_kp"], z["Knew"])
            return Reference(still, z["xyz"], z["rvec"], z["tvec"])

    def save_reference(self, camera: str, ref: Reference) -> None:
        s = ref.still
        _write(self.dir / "views" / f"{camera}.npz", lambda f: np.savez(
            f, kp=s.feats.kp, desc=s.feats.desc.astype(np.float16), size=s.feats.size, raw_kp=s.raw_kp, Knew=s.Knew,
            xyz=ref.xyz, rvec=np.ravel(ref.rvec), tvec=np.ravel(ref.tvec)))


def placed_elsewhere(root: Path, camera: str) -> bool:
    """Another map has this camera's view and the one in use does not: its numbers mean nothing here."""
    has = lambda a: (a.dir / "views" / f"{camera}.npz").exists()
    here = Area.current(root)
    return here is not None and not has(here) and any(has(a) for a in Area.all(root))


def reference_from(place: CameraPlacement, fix: Fix) -> Reference:
    """The view a camera was placed with; fix takes the placement's frame to the area's."""
    xyz = np.full((len(place.still.raw_kp), 3), np.nan)
    for i in place.result.inliers:
        xyz[i] = fix.point(place.located[int(i)])
    return Reference(place.still, xyz, *fix.pose(place.result.rvec, place.result.tvec))


def store_walk(root: Path, walk: Walk, floor_y: float | None, match, pressed=False) -> tuple[Area | None, Fix]:
    """Adds a walk to the area it was taken in, in that area's frame, or starts a new area with it if none knows it.
    Returns the area (None: too short for one of its own) and what takes the walk's frame to it.
    The area's floor changes only when it has none, or when the walk's came from an A press."""
    areas, fix = Area.all(root), None
    for area in areas:
        if (fix := area.join(walk, match)) is not None:
            break
    if fix is None:
        if areas and len(walk.frames) < NEW_AREA_PHOTOS:
            return None, Fix()
        area, fix = Area.create(root, walk.id, floor_y), Fix()
        floor_y = None
    elif floor_y is not None:
        floor_y = fix.point([0, floor_y, 0])[1] if pressed or area.floor_y is None else None
    area.add_walk(Walk(walk.id, [(fix.frame(p), f) for p, f in walk.frames]), floor_y)
    return area, fix


def import_scans(dirs: list[Path], root: Path, matcher) -> None:
    """Adds finished scans that still have their photos and are not in an area yet."""
    for d in dirs:
        floor, poses = load_poses(d)
        files = [(p, d / "frames" / f"{p.seq}.jpg") for p in poses]
        files = [(p, f) for p, f in files if f.exists()]
        if not files or list(Path(root).glob(f"*/walks/{d.name}.npz")):
            print(f"{d.name}: skipped, {'already there' if files else 'no photos kept'}")
            continue
        frames = [(p, matcher.extract(cv2.imread(str(f)), N_FRAME)) for p, f in files]
        good = floor is not None and floor_ok([p for p, _ in files], floor)
        area, fix = store_walk(root, Walk(d.name, frames), floor if good else None, matcher.match)
        where = "too short, and not a place the map knows" if area is None else (
            f"in area {area.id}, moved {100 * np.linalg.norm(fix.shift):.0f} cm and {np.degrees(fix.yaw):.1f} deg to fit")
        print(f"{d.name}: {len(frames)} photos, floor {'used' if good else 'not used'}, {where}", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Add saved scans to the stored map.")
    ap.add_argument("command", choices=["import"])
    ap.add_argument("scans", nargs="*", type=Path, help="scan folders; default: all of them, oldest first")
    a = ap.parse_args()
    from eagleeye.features import Matcher  # torch only when there is something to match
    import_scans(a.scans or sorted(p.parent for p in scan_root().glob("*/frames.json")), area_root(), Matcher())


if __name__ == "__main__":
    main()
