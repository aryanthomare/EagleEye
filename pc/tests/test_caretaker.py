import threading
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from scan_scene import FakeMatch, headset_frame, still_for
from test_fix import F, reported
from test_headcam import quest_meta
from test_panel import Clock
from test_placement import SIDEWAYS, TARGET
from test_watch import IMAGE, MOVED, WALK, Room, at_moved_pose

from eagleeye import caretaker as mod
from eagleeye.caretaker import Caretaker
from eagleeye.features import N_STILL
from eagleeye.headcam import HeadFrame


class Matcher:
    """extract(): the camera's still for N_STILL, else the features prepared for that headset photo's image."""

    def __init__(self):
        self.match, self.now, self.photos, self.fail = FakeMatch(), still_for(), {}, 0

    def extract(self, image, n, mask=None):
        if self.fail:
            self.fail -= 1
            raise RuntimeError("CUDA out of memory")
        return self.now.feats if n == N_STILL else self.photos[id(image)]


class Rig:
    def __init__(self, tmp_path, monkeypatch, room=True):
        self.room = Room(tmp_path) if room else None
        self.clock, self.m, self.link, self.frames = Clock(100.0), Matcher(), SimpleNamespace(fix=mod.Fix()), {}
        monkeypatch.setattr(mod, "parse_frame", lambda meta, jpeg: self.frames[meta["seq"]])
        self.c = Caretaker(tmp_path / "areas", tmp_path / "calib", lambda: self.m, self.link, clock=self.clock)

    def idle(self, timeout=20):
        assert self.c.join(timeout)

    def photo(self, centre, fix=F):
        """One headset photo taken at a true position, sent with the pose a headset off by `fix` reports."""
        true, feats = headset_frame(len(self.frames), centre, TARGET)
        p, image = reported(true, fix), np.zeros((960, 1280, 3), np.uint8)
        self.frames[p.seq] = HeadFrame(p.seq, p.K, p.rvec, p.tvec, 0.0, image, None)
        self.m.photos[id(image)] = feats
        err = self.c.submit({"seq": p.seq}, b"jpeg")
        self.idle()
        return err

    def look(self, still):
        self.m.now = still
        self.c.on_frame(IMAGE)
        self.idle()


@pytest.fixture
def rig(tmp_path, monkeypatch):
    r = Rig(tmp_path, monkeypatch)
    r.c.watch("cam")
    r.c.on_headset()
    yield r
    r.c.close()


def test_two_photos_set_the_links_fix(rig):
    assert rig.c.wants_photo()
    assert rig.photo(SIDEWAYS[1]) is None and rig.link.fix.yaw == 0
    rig.clock.t += 10
    rig.c.on_headset()
    assert rig.photo(SIDEWAYS[5]) is None
    m, deg = rig.link.fix.gap(F, np.array([0, 1.6, 0]))
    assert m < 0.01 and deg < 0.2
    assert rig.c.note.startswith("headset was off by ") and rig.c.note.endswith(" cm, corrected")
    for _ in range(12):
        assert not rig.c.wants_photo()
        rig.clock.t += 9.9
        rig.c.on_headset()
    assert rig.c.note == ""
    rig.clock.t += 2
    assert rig.c.wants_photo()


def test_unrecognised_photo_says_what_to_do(rig):
    rig.m.match = lambda a, b: np.empty((0, 2), int)
    rig.photo(SIDEWAYS[0])
    assert rig.c.note == "headset photo not recognised: stand up and look across the room"


def test_photo_cadence_until_settled(rig):
    rig.photo(SIDEWAYS[1])
    assert not rig.c.wants_photo()
    assert rig.c.submit({"seq": 0}, b"jpeg") == "not wanted"
    rig.clock.t += 9
    rig.c.on_headset()
    assert not rig.c.wants_photo()
    rig.clock.t += 1
    assert rig.c.wants_photo()


def test_headset_back_after_silence_wants_photo_at_once(rig):
    for x in (1, 5):
        rig.photo(SIDEWAYS[x])
        rig.clock.t += 10
        rig.c.on_headset()
    assert not rig.c.wants_photo()
    fix = rig.link.fix
    rig.clock.t += 11
    assert not rig.c.wants_photo()  # nobody there to take it
    rig.c.on_headset()
    assert rig.c.wants_photo() and rig.link.fix is fix


def test_moved_camera_is_reported_once(rig):
    seen = still_for(None, *MOVED)
    rig.look(seen)
    rig.clock.t += 5
    rig.look(seen)
    assert rig.c.take_placed() == "cam" and rig.c.take_placed() is None
    assert at_moved_pose(rig.room.calib_dir) and "camera moved 10 cm" in rig.c.note


def test_frame_is_copied_only_when_a_check_is_due(rig):
    rig.look(still_for())
    rig.m.now = None  # a check now would fail
    rig.c.on_frame(IMAGE)
    rig.idle()
    assert rig.c.note == ""


def test_paused_does_nothing(rig):
    rig.c.watch(None)
    rig.look(still_for(None, *MOVED))
    assert not rig.c.wants_photo() and rig.c.submit({"seq": 0}, b"jpeg") == "not wanted" and rig.c.note == ""
    assert rig.room.bytes() == rig.room.before


def slow_match(rig):
    """Blocks the worker in its next match until released."""
    entered, release, real = threading.Event(), threading.Event(), rig.m.match

    def match(a, b):
        entered.set()
        release.wait(10)
        return real(a, b)
    rig.m.match = match
    return entered, release


def test_switching_camera_mid_check_saves_nothing_for_the_old_one(rig):
    seen = still_for(None, *MOVED)
    rig.look(seen)
    rig.clock.t += 5
    rig.m.now = seen
    entered, release = slow_match(rig)
    rig.c.on_frame(IMAGE)
    assert entered.wait(10)
    rig.c.watch("other")
    release.set()
    rig.idle()
    assert rig.room.bytes() == rig.room.before and rig.c.take_placed() is None and rig.c.note == ""


def test_photo_in_progress_when_a_scan_starts_is_dropped(rig):
    rig.photo(SIDEWAYS[1])
    rig.clock.t += 10
    rig.c.on_headset()
    entered, release = slow_match(rig)
    threading.Timer(0.2, lambda: (rig.c.watch(None), release.set())).start()
    rig.photo(SIDEWAYS[5])  # would settle the fix, but the scan must keep one frame of reference
    assert entered.is_set() and rig.link.fix.yaw == 0


def test_bad_photo_is_refused(tmp_path):
    Room(tmp_path)
    c = Caretaker(tmp_path / "areas", tmp_path / "calib", Matcher, SimpleNamespace(fix=mod.Fix()), clock=Clock())
    c.watch("cam")
    c.on_headset()
    assert "bad frame" in c.submit(quest_meta()[0], b"")
    assert c.wants_photo()
    c.close()


def test_error_in_the_worker_is_shown_and_survived(rig):
    rig.m.fail = 1
    rig.look(still_for())
    assert "out of memory" in rig.c.note
    rig.clock.t += 60
    rig.look(still_for())
    assert rig.c.note == ""


def test_no_area(tmp_path, monkeypatch):
    r = Rig(tmp_path, monkeypatch, room=False)
    r.c.watch("cam")
    r.c.on_headset()
    assert not r.c.wants_photo()
    r.look(still_for())
    assert r.c.note == "" and r.c.take_placed() is None
    r.c.close()


def test_close_stops_quickly(rig, monkeypatch):
    seen = still_for(None, *MOVED)
    rig.look(seen)
    rig.clock.t += 5
    rig.m.now = seen
    real, hit = rig.m.match, threading.Event()

    def slow(a, b):
        hit.set()
        time.sleep(0.3)
        return real(a, b)
    rig.m.match = slow
    rig.c.on_frame(IMAGE)
    assert hit.wait(10)
    t = time.monotonic()
    rig.c.close()
    assert time.monotonic() - t < 2 and not rig.c._worker.is_alive()
    assert rig.room.bytes() == rig.room.before


def test_photos_start_from_the_fix_a_scan_left_on_the_link(rig):
    rig.c.watch(None)
    rig.link.fix = F
    rig.c.watch("cam")
    rig.photo(SIDEWAYS[0])
    assert rig.link.fix is F and rig.c._finder.settled


def test_floor_press_after_the_scan_places_the_camera(tmp_path, monkeypatch):
    r = Rig(tmp_path, monkeypatch)
    r.room.area.floor_y = None
    r.room.area._save_meta()
    r.c.watch("cam")
    r.look(still_for(None, *MOVED))
    r.clock.t += 10
    r.look(still_for(None, *MOVED))
    assert "press A on the floor" in r.c.note
    r.c.on_floor(1.2)  # in the air
    r.idle()
    assert "floor press ignored" in r.c.note and mod.Area.current(tmp_path / "areas").floor_y is None
    r.c.on_floor(0.01)
    r.idle()
    assert "press A" not in r.c.note and mod.Area.current(tmp_path / "areas").floor_y == 0.01
    r.look(still_for(None, *MOVED))  # at once, not after the 5 minute wait
    assert r.c.take_placed() == "cam" and at_moved_pose(tmp_path / "calib")
    r.c.on_floor(0.3)  # the area has a floor now
    r.idle()
    assert mod.Area.current(tmp_path / "areas").floor_y == 0.01
    r.c.close()
