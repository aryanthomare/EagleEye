from dataclasses import replace

import cv2
import numpy as np
import pytest
from scan_scene import CALIB, RVEC, TVEC, FakeMatch, headset_frame, still_for
from test_geometry import CAM_C, camera_center
from test_placement import SIDEWAYS, TARGET

from eagleeye.area import Area, Walk, reference_from
from eagleeye.config import load_calib, save_calib
from eagleeye.fix import Fix
from eagleeye.placement import CameraPlacement, save_placement
from eagleeye.watch import CameraWatch, compare, replace_camera

IMAGE = np.zeros((720, 1280, 3), np.uint8)
MOVED_C = CAM_C + [0.1, 0, 0]
MOVED_R = cv2.Rodrigues(np.radians([0, 10.0, 0]))[0] @ cv2.Rodrigues(RVEC)[0]  # turned 10 deg about its own axis
MOVED = cv2.Rodrigues(MOVED_R)[0].ravel(), -MOVED_R @ MOVED_C
WALK = [headset_frame(i, c, TARGET, 0.5, np.random.default_rng(i)) for i, c in enumerate(SIDEWAYS)]
DARK = still_for(ids=np.arange(20))


def placed(solve=True):
    p = CameraPlacement("cam", still_for(), CALIB, FakeMatch())
    for f in WALK:
        p.add_frame(*f, solve=solve)
    return p, p.finish()


class Matcher:
    """extract() returns the features of whatever the camera sees now."""

    def __init__(self):
        self.now, self.match, self.calls = still_for(), FakeMatch(outliers=0.1), 0

    def extract(self, image, n, mask=None):
        self.calls += 1
        return self.now.feats


class Room:
    """One placed camera with its walkthrough and reference on disk; look() runs a check at the watch's own pace."""

    def __init__(self, tmp_path, walk=WALK, floor=0.0, reference=True):
        self.calib_dir, self.m, self.now = tmp_path / "calib", Matcher(), 0.0
        self.area = Area.create(tmp_path / "areas", "a", floor)
        self.area.add_walk(Walk("w", walk))
        p, r = placed()
        save_calib(CALIB, self.calib_dir)
        save_placement(self.calib_dir, "cam", r, 0.0, "a")
        for bak in self.calib_dir.glob("*.bak.json"):
            bak.unlink()
        if reference:
            self.area.save_reference("cam", reference_from(p, Fix()))
        self.before = self.bytes()
        self.watch = CameraWatch("cam", self.calib_dir, tmp_path / "areas", lambda: self.m)

    def bytes(self):
        return (self.calib_dir / "cam.json").read_bytes()

    def look(self, still, allowed=lambda: True):
        self.m.now, self.now = still, max(self.now, self.watch.next_t)
        return self.watch.check(IMAGE, self.now, allowed)


@pytest.fixture
def room(tmp_path):
    return Room(tmp_path)


def at_moved_pose(calib_dir):
    c = load_calib("cam", calib_dir)
    turn = np.degrees(np.linalg.norm(cv2.Rodrigues(cv2.Rodrigues(c.rvec)[0] @ MOVED_R.T)[0]))
    return np.linalg.norm(camera_center(c.rvec, c.tvec) - MOVED_C) < 0.02 and turn < 0.3


def test_same_view_is_not_moved():
    state, m, deg = compare(reference_from(placed()[0], Fix()), still_for(), CALIB, FakeMatch(outliers=0.2))
    assert state == "same" and m < 0.01 and deg < 0.1


def test_moved_view_is_moved():
    state, m, deg = compare(reference_from(placed()[0], Fix()), still_for(None, *MOVED), CALIB, FakeMatch(outliers=0.2))
    assert state == "moved" and abs(m - 0.10) < 0.02 and abs(deg - 10) < 0.5


def test_few_matches_are_unknown():
    assert compare(reference_from(placed()[0], Fix()), DARK, CALIB, FakeMatch())[0] == "unknown"


def test_collecting_gives_the_same_placement():
    a, b = placed()[1], placed(solve=False)[1]
    assert b.ok and np.linalg.norm(camera_center(a.rvec, a.tvec) - camera_center(b.rvec, b.tvec)) < 0.01


def test_replace_camera_can_be_stopped():
    room_frames = type("A", (), {"frames": lambda self: WALK})()
    left = [True, True, False]
    assert replace_camera(room_frames, "cam", still_for(), CALIB, FakeMatch(), rest=0, go_on=lambda: left.pop(0)) is None


def test_moved_twice_then_fixed(room):
    seen = still_for(None, *MOVED)
    assert room.look(seen) is False and room.bytes() == room.before
    assert room.watch.next_t == room.now + 5
    assert room.look(seen) is True and at_moved_pose(room.calib_dir)
    assert room.watch.note == "camera moved 10 cm, turned 10°, fixed"
    [bak] = room.calib_dir.glob("cam.*.bak.json")
    assert bak.read_bytes() == room.before
    assert room.watch.next_t == room.now + 60
    assert room.look(seen) is False and room.watch.note.endswith("fixed")  # long enough to walk back and read it
    room.now += 300
    assert room.look(seen) is False and room.watch.note == ""


def test_says_it_is_working_while_placing(room):
    notes, seen = [], still_for(None, *MOVED)
    room.look(seen)
    room.look(seen, allowed=lambda: notes.append(room.watch.note) or True)
    assert notes[0] == "camera moved: finding its new place, up to a minute"
    room.look(still_for())
    room.look(still_for(), allowed=lambda: False)  # dropped
    assert "finding" not in room.watch.note


def test_one_moved_look_changes_nothing(room):
    for still in (still_for(None, *MOVED), still_for(), still_for(None, *MOVED), still_for()):
        assert room.look(still) is False
    assert room.bytes() == room.before and room.watch.note == ""


def test_dark_picture_keeps_the_calibration(room):
    for i in range(6):
        assert room.look(DARK) is False
        assert room.watch.note == ("" if i < 4 else "camera can't recognise the room (dark or covered?)")
    assert room.bytes() == room.before
    assert room.look(still_for()) is False and room.watch.note == ""


def test_camera_turned_far_away_is_found_again(tmp_path):
    room = Room(tmp_path)
    room.area.save_reference("cam", replace(room.area.reference("cam"), xyz=np.full((len(still_for().raw_kp), 3), np.nan)))
    assert [room.look(still_for(None, *MOVED)) for _ in range(5)] == [False] * 4 + [True]
    assert at_moved_pose(room.calib_dir)


def test_refused_keeps_old_and_retries_later(tmp_path):
    away = [headset_frame(i, c, CAM_C - [0, 0, 2.0]) for i, c in enumerate(SIDEWAYS)]
    room, tries = Room(tmp_path, walk=away), []
    for _ in range(9):
        before = room.m.match
        room.m.match = lambda a, b: (tries.append(room.now), before(a, b))[1]
        room.look(still_for(None, *MOVED))
        room.m.match = before
    assert room.bytes() == room.before
    assert room.watch.note == "camera moved, can't find it: walk past it once"
    times = sorted(t for t in set(tries) if tries.count(t) > 1)  # more than the one reference match: a re-placement
    assert len(times) == 2 and times[1] - times[0] >= 300


def test_nothing_saved_when_not_allowed(room):
    for _ in range(3):
        assert room.look(still_for(None, *MOVED), allowed=lambda: False) is False
    assert room.bytes() == room.before


def test_missing_reference_is_made(tmp_path):
    room = Room(tmp_path, reference=False)
    assert room.look(still_for()) is True and room.watch.note == ""
    c, ref = load_calib("cam", room.calib_dir), room.area.reference("cam")
    np.testing.assert_allclose(ref.rvec, c.rvec.ravel())
    assert room.look(still_for()) is False


def test_calibration_made_by_hand_gets_its_own_reference(room):
    c = load_calib("cam", room.calib_dir)
    save_calib(replace(c, tvec=c.tvec + 0.2), room.calib_dir)
    assert room.look(still_for()) is True
    assert room.watch.note == "camera position corrected by 35 cm, 0°"


def test_area_without_floor_asks_for_it(tmp_path):
    room = Room(tmp_path, floor=None)
    for _ in range(2):
        assert room.look(still_for(None, *MOVED)) is False
    assert room.watch.note == "press A on the floor" and room.bytes() == room.before


def test_no_area_no_lens_or_other_size_does_nothing(tmp_path, room):
    w = CameraWatch("cam", room.calib_dir, tmp_path / "none", lambda: room.m)
    assert w.check(IMAGE, 0.0, lambda: True) is False and w.note == "" and w.next_t == 60
    w = CameraWatch("other", room.calib_dir, tmp_path / "areas", lambda: room.m)
    assert w.check(IMAGE, 0.0, lambda: True) is False and w.note == ""
    assert room.watch.check(IMAGE[:360, :640], 0.0, lambda: True) is False
    assert room.m.calls == 0
