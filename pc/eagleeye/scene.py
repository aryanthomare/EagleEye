"""What the page's 3D view shows of the map in use: the room's points and the placed cameras, in the area's frame."""
import threading
import zipfile
from dataclasses import replace
from pathlib import Path

import numpy as np

from eagleeye.area import Area, placed_elsewhere
from eagleeye.config import load_calib
from eagleeye.fix import Fix
from eagleeye.placement import view_outline
from eagleeye.scanstore import load_map, load_poses

SURE_OBS = 3  # photos that must have seen a point: with two, many are wrong
CELL_M = 0.02  # one point per cube of this size, so more walks do not mean more to draw
CONE_M = 0.5
POINTS_PER_CALL = 50_000
DAMAGED = (OSError, ValueError, KeyError, TypeError, IndexError, zipfile.BadZipFile)


def _walk_points(walk: Path, scan: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(xyz, rgb, photos) of one walk. The scan has them in its own frame, and the walk the same photos in the area's."""
    own = {p.seq: p for p in load_poses(scan)[1]}
    with np.load(walk, allow_pickle=False) as z:  # only the poses: the descriptors are most of the file
        seq, rvec, tvec = z["seq"], z["rvec"], z["tvec"]
    i = next((i for i, s in enumerate(seq) if int(s) in own), None)
    if i is None:
        raise ValueError("the walk and its scan share no photo")
    here = own[int(seq[i])]
    fix, _ = Fix.between(here, replace(here, rvec=rvec[i].reshape(3, 1), tvec=tvec[i].reshape(3, 1)))
    m = load_map(scan)
    sure = m["points_nobs"] >= SURE_OBS
    return m["points_xyz"][sure] @ fix.R.T + fix.shift, m["points_rgb"][sure], m["points_nobs"][sure]


class Scene:
    def __init__(self, area_root: Path, scan_root: Path, calib_dir, cameras: list[str]):
        self.area_root, self.scan_root, self.calib_dir, self.cameras = Path(area_root), Path(scan_root), calib_dir, cameras
        self._lock = threading.Lock()  # several pages can ask at once
        self._id, self._xyz, self._rgb = None, np.empty((0, 3)), np.empty((0, 3), np.uint8)

    def _room(self, area: Area | None):
        """(id, xyz, rgb); read again only when a walk was added or changed. The id changes with it."""
        files = [] if area is None else [(w, self.scan_root / w.stem) for w in sorted((area.dir / "walks").glob("*.npz"))]
        stamps = [(w.stem, (s / "map.npz").stat().st_mtime_ns) for w, s in files if (s / "map.npz").exists()]
        id = None if area is None else f"{area.id}-{hash(tuple(stamps)) & 0xffffffff:08x}"
        with self._lock:
            if id != self._id:
                got = []
                for w, s in files:
                    try:
                        got.append(_walk_points(w, s))
                    except DAMAGED as e:  # one walk less to show
                        print(f"3D view: walk {w.stem} left out: {e!r}", flush=True)
                xyz, rgb, n = (np.concatenate(c) for c in zip(*got)) if got else (np.empty((0, 3)), np.empty((0, 3), np.uint8), np.empty(0))
                best = np.argsort(-n, kind="stable")  # the point most photos saw stands for its cube
                _, keep = np.unique(np.floor(xyz[best] / CELL_M).astype(int), axis=0, return_index=True)
                self._id, self._xyz, self._rgb = id, xyz[best[keep]], rgb[best[keep]]
            return self._id, self._xyz, self._rgb

    def _cone(self, camera: str) -> list | None:
        """The camera's lens and its picture's corners; None without a place in this map."""
        if placed_elsewhere(self.area_root, camera):
            return None
        try:
            c = load_calib(camera, self.calib_dir)
            if c.rvec is None or c.floor_y is None:
                return None
            return np.round(view_outline(c, CONE_M, n=1), 3).tolist()
        except DAMAGED:
            return None

    def state(self) -> dict:
        area = Area.current(self.area_root)
        id, xyz, _ = self._room(area)
        return {"room": {"id": id, "points": len(xyz), "floor_y": area and area.floor_y},
                "cameras": [{"name": c, "cone": self._cone(c)} for c in self.cameras]}

    def points_since(self, n: int) -> dict:
        id, xyz, rgb = self._room(Area.current(self.area_root))
        s = slice(n, n + POINTS_PER_CALL)
        return {"id": id, "start": n, "xyz": np.round(xyz[s], 3).ravel().tolist(), "rgb": rgb[s].ravel().tolist()}
