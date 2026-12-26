from dataclasses import replace

import cv2
import numpy as np
import pytest
from scan_scene import RVEC, TVEC, still_for
from test_delay import wander
from test_steps import FakeBodies, FakeDetector, Factory, Link

from eagleeye.area import Area, Reference, placed_elsewhere
from eagleeye.config import load_calib, save_calib
from eagleeye.detector import Detection
from eagleeye.geometry import house_to_unity, project_house, unity_to_house
from eagleeye.headpose import EAR_MID_OFFSET
from eagleeye.link import HeadsetPose
from eagleeye.placement_sim import body_joints, sim_calib
from eagleeye.steps import FIND_DELAY, TrackStep

FACING = np.diag([1.0, -1.0, -1.0])  # looks along -z, at camera a
CALIBS = {"a": replace(sim_calib(), name="a"),
          "b": replace(sim_calib(), name="b", rvec=cv2.Rodrigues(FACING)[0].ravel(), tvec=-FACING @ [0.0, 0.93, 6.0])}
SIZE = (720, 1280, 3)
FRAMES = {"a": np.full(SIZE, 10, np.uint8), "b": np.full(SIZE, 20, np.uint8), "c": np.full(SIZE, 30, np.uint8)}


class Watcher(FakeDetector):
    """Finds everyone in the room in the picture of either camera."""
    def __init__(self, people):
        super().__init__()
        self.people = people

    def detect(self, frame):
        assert self.prompts == ["person"]
        calib, out = CALIBS["a" if frame[0, 0, 0] == 10 else "b"], []
        for j in self.people:
            px = project_house(j, calib)
            (x0, y0), (x1, y1) = (px.min(0) - 20).astype(int), (px.max(0) + 20).astype(int)
            mask = np.zeros(SIZE[:2], bool)
            mask[max(0, y0):y1, x0:x1] = True
            out.append(Detection("person", 0.9, mask, (x0, y0, x1, y1)))
        return out


class Clock:
    t = 0.0

    def __call__(self):
        return self.t


@pytest.fixture
def room(tmp_path):
    """make(shown, cameras, placed, people) -> a step in a room with a person at (0.3, 3)."""
    def make(shown="a", cameras=("a", "b"), placed=("a", "b"), people=(body_joints("stand", 1.75, 0.3, 3.0),)):
        for name in placed:
            save_calib(CALIBS[name], tmp_path / "calib")
        return TrackStep(shown, list(cameras), Link(), Factory(Watcher(people)), tmp_path / "calib",
                         bodies=FakeBodies(people), area_root=tmp_path / "areas", clock=Clock())
    make.root = tmp_path
    return make


def both(s, n=1, t0=0.0):
    for i in range(n):
        s.clock.t = t0 + 0.2 * i
        s.on_frame(FRAMES["a"], s.clock.t)
        s.on_other("b", FRAMES["b"], s.clock.t)


def test_one_box_from_two_cameras(room):
    s = room()
    both(s, 5)
    msg = s.link.sent[-1]
    assert s.cameras == ("a", "b") and [o["label"] for o in msg["objects"]] == ["person 1"]
    assert np.allclose(s.people.tracker.tracks[0].pos, [0.3, 0, 3.0], atol=0.15)
    assert np.allclose(msg["objects"][0]["pos"], house_to_unity(s.boxes[0][2]), atol=1e-6)


def test_two_people_get_a_number_each(room):
    s = room(people=[body_joints("stand", 1.75, 0.3, 3.0), body_joints("stand", 1.6, -0.9, 3.0)])
    both(s, 5)
    assert sorted(b[0] for b in s.boxes) == ["person 1", "person 2"]


def test_unplaced_camera_is_left_out(room):
    s = room(cameras=("a", "b", "c"))
    assert s.cameras == ("a", "b") and "c not placed" in s.status()


def test_camera_of_another_map_is_left_out(room):
    old = Area.create(room.root / "areas", "20260101-000000", 0.0)
    old.save_reference("b", Reference(still_for(), np.zeros((len(still_for().raw_kp), 3)), RVEC, TVEC))
    assert not placed_elsewhere(room.root / "areas", "b")
    Area.create(room.root / "areas", "20270101-000000", 0.0)
    assert placed_elsewhere(room.root / "areas", "b") and not placed_elsewhere(room.root / "areas", "a")
    s = room()
    assert s.cameras == ("a",) and "b not placed" in s.status()
    s.on_other("b", FRAMES["b"], 0.0)  # a picture that was still on its way
    assert s.link.sent == [] and not s.boxes


def test_no_placed_camera_blocks_the_step(room):
    s = room(placed=())
    assert s.status() == "no camera has a place yet: do a Room scan" and s.cameras == ()
    assert np.array_equal(s.on_frame(FRAMES["a"], 0.0), FRAMES["a"])


def test_damaged_calibration_is_left_out(room):
    (room.root / "calib").mkdir()
    (room.root / "calib" / "c.json").write_text("{")
    assert room(cameras=("a", "b", "c")).cameras == ("a", "b")


def test_shown_camera_without_a_place_shows_its_plain_picture(room):
    s = room("c", cameras=("a", "b", "c"))
    assert np.array_equal(s.on_frame(FRAMES["c"], 0.0), FRAMES["c"])
    s.on_other("a", FRAMES["a"], 0.1)
    assert len(s.boxes) == 1 and s.link.sent[-1]["view"] == []


def test_show_keeps_the_people(room):
    s = room()
    both(s, 5)
    view = s.link.sent[-1]["view"]
    assert s.show("b") is True
    s.on_frame(FRAMES["b"], 1.0)
    assert [b[0] for b in s.boxes] == ["person 1"] and len(s.people.tracker.tracks) == 1
    assert s.link.sent[-1]["view"] != view


def test_only_the_shown_picture_is_drawn_on(room):
    s = room()
    assert not np.array_equal(s.on_frame(FRAMES["a"], 0.0), FRAMES["a"])
    assert s.on_other("b", FRAMES["b"], 0.0) is None


def test_status_says_what_runs(room):
    s = room()
    assert s.status() == "a no picture | b no picture"  # nothing to find a delay with either
    both(s, 1)
    for i in range(1, 16):
        s.clock.t = 0.2 * i
        s.on_frame(FRAMES["a"], s.clock.t)
    s.clock.t = 3.1
    assert s.status() == f"a 5 fps | b no picture | {FIND_DELAY}"
    s.people.known = {"a": 0.62}
    assert s.status() == "a 5 fps, 0.6 s late | b no picture"


def test_disagreement_is_in_the_status(room):
    s = room()
    s.people.finder._fits["a", "b"] = 0.0, np.array([0.4, 0.0])
    assert s.status().endswith("a and b disagree by 40 cm: scan the room again")


def test_moved_camera_is_read_again(room):
    s = room()
    s._bodies = None  # by the outline: the fake bodies know where they are without the camera's place
    s.on_frame(FRAMES["a"], 0.0)
    before = s.boxes[0][2]
    R = cv2.Rodrigues(CALIBS["a"].rvec)[0]
    moved = replace(CALIBS["a"], tvec=CALIBS["a"].tvec - R @ [5.0, 0.0, 0.0])  # the camera now stands 5 m along x
    save_calib(moved, room.root / "calib")
    s.recalibrated()
    s.on_frame(FRAMES["a"], 0.2)
    assert any(np.allclose(b[2] - before, [5, 0, 0], atol=0.3) for b in s.boxes)


# --- how late the pictures are ---
def walk(s, late, seconds, t0=0.0, seed=3, headset=True):
    """Someone wearing the headset walks about in camera a's view, whose pictures arrive `late` s after they were taken."""
    path = wander(np.random.default_rng(seed), t0 + seconds, speed=1.0) * 0.7 + (0.0, 3.0)
    where = lambda t: path[int(max(t, 0.0) / 0.05)]
    for i in range(int(seconds * 10)):
        t = s.clock.t = t0 + 0.1 * i
        for k in range(3 if headset else 0):  # all handled between two pictures
            x, z = where(t - 0.03 * (2 - k))
            s.on_headset(HeadsetPose(t, np.array([x, 1.6, z]) - unity_to_house(EAR_MID_OFFSET), np.eye(3)))
        s.objects._factory.det.people = s._bodies.people = [body_joints("stand", 1.75, *where(t - late))]
        s.on_frame(FRAMES["a"], t)


def test_the_wearers_walk_gives_the_delay_and_saves_it(room):
    s = room(cameras=("a",))
    walk(s, 0.6, 25)
    assert load_calib("a", room.root / "calib").latency_s == pytest.approx(0.6, abs=0.15)
    assert s.status() == "a 10 fps, 0.6 s late" and s.link.sent[-1]["stats"]["latency_s"] == pytest.approx(0.6, abs=0.15)


def test_the_delay_outlives_the_headset(room):
    s = room(cameras=("a",))
    walk(s, 0.6, 25)
    walk(s, 0.6, 5, t0=25.0, headset=False)
    assert s.people.finder.total() == {} and s.status() == "a 10 fps, 0.6 s late"


def test_the_delay_is_not_written_with_every_picture(room, monkeypatch):
    saved = []
    monkeypatch.setattr("eagleeye.steps.save_latency", lambda *a: saved.append(a))
    walk(room(cameras=("a",)), 0.6, 25)
    assert 1 <= len(saved) <= 2


def test_a_saved_delay_is_used_at_the_start(room):
    s = room()
    assert s.people.known == {}
    save_calib(replace(CALIBS["a"], latency_s=0.6), room.root / "calib")
    s.recalibrated()
    assert s.people.known == {"a": 0.6}


def cross(s, seconds=3.0):
    """Someone walks 1 m/s along x in camera a's view, whose pictures are 0.5 s old; returns the tracks for the drawing."""
    for i in range(int(seconds * 10)):
        t = s.clock.t = 0.1 * i
        s.objects._factory.det.people = s._bodies.people = [body_joints("stand", 1.75, t - 0.5 - 1.0, 3.0)]
        _, tracks = s._track("a", FRAMES["a"], t)
    return t, tracks


def test_boxes_run_ahead_of_the_picture(room):
    save_calib(replace(CALIBS["a"], latency_s=0.5), room.root / "calib")
    s = room(cameras=("a",), placed=())
    t, [track] = cross(s)
    [sent] = s.link.sent[-1]["objects"]
    assert track.pos[0] == pytest.approx(t - 1.5, abs=0.1)
    assert 0.35 <= s.boxes[0][2][0] - track.pos[0] <= 0.55  # not all of it: the speed is a little in doubt
    assert sent["pos"][0] == pytest.approx(s.boxes[0][2][0])
    assert 0.7 <= sent["vel"][0] <= 1.1 and sent["vel"][1:] == pytest.approx([0.0, 0.0], abs=0.1)


def test_boxes_wait_with_an_unknown_delay(room):
    s = room(cameras=("a",))
    _, [track] = cross(s)
    assert s.boxes[0][2][0] == pytest.approx(track.pos[0], abs=0.05) and s.link.sent[-1]["objects"][0]["vel"] == [0, 0, 0]


# --- the models run once for all cameras ---
def together(s, t=0.0):
    s.together([(name, FRAMES[name], t) for name in "ab"])


def count(s, bodies):
    """Lists that grow with every run of the two models: how many pictures it was for."""
    det, runs = s.objects._factory.det, ([], [])
    for model, name, seen in ((det, "detect_many", runs[0]), (bodies, "estimate_many", runs[1])):
        run = getattr(model, name)
        setattr(model, name, lambda pictures, run=run, seen=seen: seen.append(len(pictures)) or run(pictures))
    return runs


def test_each_model_runs_once_for_a_round(room):
    s, alone = room(), room()
    runs = count(s, s._bodies)
    for i in range(5):
        together(s, 0.2 * i)
        both(s, 1, 0.2 * i)
        both(alone, 1, 0.2 * i)
    assert runs == ([2] * 5, [2] * 5)
    assert [b[0] for b in s.boxes] == ["person 1"] and np.array_equal(s.boxes[0][2], alone.boxes[0][2])


def test_a_picture_that_was_not_in_the_round_is_looked_at_itself(room):
    s = room()
    runs = count(s, s._bodies)
    together(s)
    s.on_frame(FRAMES["a"].copy(), 0.1)
    assert runs == ([2, 1], [2, 1])


def test_a_camera_placed_again_during_a_round_is_looked_at_again(room):
    s = room()
    runs = count(s, s._bodies)
    together(s)
    s.recalibrated()
    s.on_frame(FRAMES["a"], 0.0)
    assert runs == ([2, 1], [2, 1])


def test_a_round_leaves_out_cameras_without_a_place(room):
    s = room(cameras=("a", "b", "c"))
    runs = count(s, s._bodies)
    s.together([("c", FRAMES["c"], 0.0), ("a", FRAMES["a"], 0.0), ("b", FRAMES["b"], 0.0)])
    assert runs == ([2], [2])


def test_nobody_in_view_never_loads_the_body_model(room):
    s = room(people=())
    together(s)
    both(s)
    assert s._bodies.calls == 0 and not s.boxes
