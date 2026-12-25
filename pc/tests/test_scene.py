import json
from dataclasses import replace

import numpy as np
import pytest
from scan_scene import CALIB, RVEC, TVEC, headset_frame, still_for
from test_placement import SIDEWAYS, TARGET

from eagleeye.area import Area, Reference, Walk
from eagleeye.config import save_calib
from eagleeye.fix import Fix
from eagleeye.scanstore import ScanStore
from eagleeye.scene import Scene

MOVED = Fix(np.radians(30), np.array([1.0, 0.2, -2.0]))
PTS = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [2, 0, 2]], np.float32)


@pytest.fixture
def roots(tmp_path):
    return tmp_path / "areas", tmp_path / "scans", tmp_path / "calib"


def scan(roots, id="w1", fix=Fix(), pts=PTS, nobs=3, area="a"):
    """A finished scan: its own files in its own frame, its walk in the area's."""
    frames = [headset_frame(i, c, TARGET) for i, c in enumerate(SIDEWAYS[:4])]
    store = ScanStore(roots[1], id)
    store.save_meta([p for p, _ in frames], 0.0)
    store.save_map({"points_xyz": np.asarray(pts, np.float32), "points_rgb": np.full((len(pts), 3), 9, np.uint8),
                    "points_desc": np.zeros((len(pts), 2)), "points_nobs": np.broadcast_to(nobs, len(pts))})
    a = Area.current(roots[0]) or Area.create(roots[0], area, -0.8)
    a.add_walk(Walk(id, [(fix.frame(p), f) for p, f in frames]))
    return a


def points(scene):
    return np.reshape(scene.points_since(0)["xyz"], (-1, 3))


def close(a, b):
    """The same set of points, in any order."""
    np.testing.assert_allclose(sorted(np.round(a, 2).tolist()), sorted(np.round(b, 2).tolist()), atol=0.011)


def test_points_come_in_the_maps_frame(roots):
    scan(roots, fix=MOVED)
    s = Scene(*roots, [])
    close(points(s), [MOVED.point(p) for p in PTS])
    room = s.state()["room"]
    assert room["points"] == 4 and room["floor_y"] == -0.8 and s.points_since(0)["id"] == room["id"]


def test_walks_are_joined_and_repeated_or_unsure_points_dropped(roots):
    scan(roots, "w1")
    scan(roots, "w2", pts=np.vstack([PTS, [[3, 0, 0], [9, 9, 9]]]), nobs=[3, 3, 3, 3, 3, 2])
    close(points(Scene(*roots, [])), np.vstack([PTS, [[3, 0, 0]]]))


def test_a_new_walk_shows_up_and_a_missing_or_damaged_scan_does_not_break_it(roots):
    scan(roots, "w1")
    s = Scene(*roots, [])
    first = s.state()["room"]["id"]
    scan(roots, "w2", pts=PTS + 5)
    assert s.state()["room"]["id"] != first and len(points(s)) == 8
    (roots[1] / "w1" / "map.npz").unlink()
    (roots[1] / "w2" / "map.npz").write_bytes(b"half a file")
    assert len(points(s)) == 0


def test_no_map_yet(roots):
    s = Scene(*roots, ["cam"])
    assert s.state() == {"room": {"id": None, "points": 0, "floor_y": None}, "cameras": [{"name": "cam", "cone": None}]}
    assert s.points_since(0) == {"id": None, "start": 0, "xyz": [], "rgb": []}


def test_points_are_paged(roots, monkeypatch):
    monkeypatch.setattr("eagleeye.scene.POINTS_PER_CALL", 3)
    scan(roots)
    s = Scene(*roots, [])
    assert [len(s.points_since(n)["xyz"]) // 3 for n in (0, 3, 9)] == [3, 1, 0]


def test_cameras_with_a_place_get_a_pyramid(roots):
    scan(roots)
    save_calib(replace(CALIB, name="placed", rvec=RVEC, tvec=TVEC, floor_y=0.0), roots[2])
    save_calib(replace(CALIB, name="lens_only", rvec=None, tvec=None, floor_y=None), roots[2])
    (roots[2] / "damaged.json").write_text("{")
    cams = {c["name"]: c["cone"] for c in Scene(*roots, ["placed", "lens_only", "damaged", "none"]).state()["cameras"]}
    assert len(cams["placed"]) == 5  # the lens and the four corners of the picture
    import cv2
    np.testing.assert_allclose(cams["placed"][0], -cv2.Rodrigues(RVEC)[0].T @ np.ravel(TVEC), atol=1e-3)
    assert cams["lens_only"] is cams["damaged"] is cams["none"] is None


def test_a_camera_of_another_room_is_not_drawn_in_this_one(roots):
    old = Area.create(roots[0], "20260101-000000", 0.0)
    old.save_reference("cam", Reference(still_for(), np.zeros((len(still_for().raw_kp), 3)), RVEC, TVEC))
    save_calib(replace(CALIB, name="cam", rvec=RVEC, tvec=TVEC, floor_y=0.0), roots[2])
    s = Scene(*roots, ["cam"])
    assert s.state()["cameras"][0]["cone"] is not None
    Area.create(roots[0], "20270101-000000", 0.0)
    assert s.state()["cameras"][0]["cone"] is None


def test_state_is_plain_json(roots):
    scan(roots)
    s = Scene(*roots, ["cam"])
    json.dumps([s.state(), s.points_since(0)], allow_nan=False)
