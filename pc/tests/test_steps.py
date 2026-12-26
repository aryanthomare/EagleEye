from dataclasses import replace

import numpy as np

from eagleeye.detector import Detection
from eagleeye.steps import LiveStep


class FakeDetector:
    def __init__(self):
        self.prompts = None

    def set_prompts(self, prompts):
        self.prompts = list(prompts)

    def detect(self, frame):
        mask = np.zeros(frame.shape[:2], bool)
        mask[20:30, 40:50] = True
        return [Detection(self.prompts[0], 0.9, mask, (40, 20, 50, 30))]

    def detect_many(self, frames):
        return [self.detect(f) for f in frames]


class Factory:
    """Zero-arg detector factory that counts how often it is called (the real one loads YOLOE)."""
    def __init__(self, det=None):
        self.det, self.calls = det or FakeDetector(), 0

    def __call__(self):
        self.calls += 1
        return self.det


def frame(h=100, w=120):
    return np.full((h, w, 3), 80, np.uint8)


def test_live_off_by_default_and_never_loads_model():
    f = Factory()
    s = LiveStep(f)
    img = frame()
    assert np.array_equal(s.on_frame(img, 0.0), img)
    assert s.status() == "off"
    assert f.calls == 0


def test_live_object_preset_detects_and_draws():
    f = Factory()
    s = LiveStep(f)
    assert s.act("object:blue globe") is True
    assert f.det.prompts == ["blue globe"]
    img = frame()
    out = s.on_frame(img, 0.0)
    assert not np.array_equal(out, img)
    assert s.status() == "blue globe | found 1"
    assert s.act("object:chair") is True
    assert f.calls == 1
    assert ("object:off", "Off") in s.buttons()


def test_live_unknown_action_rejected():
    s = LiveStep(Factory())
    assert s.act("object:unicorn") is False
    assert s.act("nope") is False


# --- lens calibration ---
import cv2

from eagleeye.config import load_calib
from eagleeye.intrinsics import make_board
from eagleeye.steps import LensStep


def board_frame():
    g = make_board(0.03).generateImage((1400, 1000), marginSize=40)
    return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)


def hold_still(step, n=11):
    f = board_frame()
    for i in range(n):
        out = step.on_frame(f, float(i))
    return out


def test_lens_saves_view_when_board_held_still(tmp_path):
    s = LensStep("cam", calib_dir=tmp_path)
    out = hold_still(s)
    assert len(s.objs) == 1
    assert s.status().startswith("views 1/30")
    assert out.shape == board_frame().shape and not np.array_equal(out, board_frame())


def test_lens_undo_and_restart(tmp_path):
    s = LensStep("cam", calib_dir=tmp_path)
    hold_still(s)
    assert s.act("undo") is True and len(s.objs) == 0
    hold_still(s)
    assert len(s.objs) == 1  # the undone spot can be saved again
    assert s.act("restart") is True and len(s.objs) == 0


def test_lens_calibrate_now_needs_20_views(tmp_path):
    s = LensStep("cam", calib_dir=tmp_path)
    hold_still(s)
    s.objs, s.imgs = s.objs * 3, s.imgs * 3  # 3 views
    assert s.act("calibrate") is True
    assert "need 20" in s.status()
    assert list(tmp_path.iterdir()) == []


def test_lens_calibrate_now_saves(tmp_path):
    from test_intrinsics import synthetic_views
    s = LensStep("cam", calib_dir=tmp_path)
    s.on_frame(np.zeros((720, 1280, 3), np.uint8), 0.0)  # sets the image size
    s.objs, s.imgs = synthetic_views(0.0)
    assert s.act("calibrate") is True
    assert (tmp_path / "cam.json").exists()
    assert load_calib("cam", tmp_path).reproj_px < 0.5 and load_calib("cam", tmp_path).lens_from == "board"
    assert s.status().startswith("saved, rms")


def test_lens_unknown_action(tmp_path):
    assert LensStep("cam", calib_dir=tmp_path).act("object:blue globe") is False


# --- pose calibration ---
import pytest

from eagleeye.config import CameraCalib, save_calib
from eagleeye.link import HeadsetPose, Touch
from eagleeye.pairs import Pair
from eagleeye.steps import PoseStep, accept_floor


@pytest.mark.parametrize("current, touch_y, ok", [
    (None, 0.18, True),     # first press always accepted
    (-0.59, -0.61, True),   # lower
    (-0.59, -0.35, True),   # 0.24 above
    (-0.59, -0.33, False),  # 0.26 above
    (-0.59, 0.18, False),   # in the air
])
def test_accept_floor(current, touch_y, ok):
    assert accept_floor(current, touch_y) is ok


class Link:
    def __init__(self):
        self.sent = []

    def send(self, msg):
        self.sent.append(msg)


def lens_only(tmp_path, name="cam"):
    from test_geometry import D as GD, K as GK
    save_calib(CameraCalib(name=name, image_size=(1280, 720), K=GK, D=GD, reproj_px=0.3), tmp_path)


def touch(y, kind="floor"):
    return Touch(0.0, kind, np.array([0.0, y, 0.0]))


def test_pose_blocked_without_lens_calibration(tmp_path):
    kp = Factory()
    s = PoseStep("cam", Link(), kp, calib_dir=tmp_path)
    s.on_frame(frame(), 0.0)
    assert s.status() == "no lens yet: do a Room scan or Lens calibration"
    assert kp.calls == 0


def test_pose_floor_press_ignored_in_air(tmp_path):
    lens_only(tmp_path)
    s = PoseStep("cam", Link(), Factory(), calib_dir=tmp_path)
    s.on_headset(touch(-0.59))
    s.on_headset(touch(0.18))
    assert s.floor_y == -0.59
    assert "floor press ignored" in s.status()
    assert s.act("clear_floor") is True
    assert "press A" in s.status()


def test_pose_solve_now_needs_floor_and_pairs(tmp_path):
    lens_only(tmp_path)
    s = PoseStep("cam", Link(), Factory(), calib_dir=tmp_path)
    assert s.act("solve") is True
    assert "floor" in s.status()
    assert load_calib("cam", tmp_path).rvec is None


def test_pose_solves_from_synthetic_pairs(tmp_path):
    from test_geometry import RVEC, project, spread_points
    lens_only(tmp_path)
    s = PoseStep("cam", Link(), Factory(), calib_dir=tmp_path)
    world = np.vstack([spread_points(), [[0, 0, 3.0], [0, 1.6, 3.5]]])
    s.spots = [[Pair(px, pt, "head")] for px, pt in zip(project(world), world)]
    s.on_headset(touch(0.0))
    assert s.act("solve") is True
    c = load_calib("cam", tmp_path)
    dR = cv2.Rodrigues(c.rvec)[0].T @ cv2.Rodrigues(RVEC)[0]  # rvecs near pi can wrap, so compare rotations
    assert np.linalg.norm(cv2.Rodrigues(dR)[0]) < 0.01 and c.floor_y == 0.0
    assert s.status().startswith("solved")


def test_pose_saves_with_real_keypoint_noise(tmp_path):
    # head/ankle keypoints on a headset wearer land ~10 px off (first real session: 16 px rms)
    from test_geometry import project, spread_points
    lens_only(tmp_path)
    s = PoseStep("cam", Link(), Factory(), calib_dir=tmp_path)
    world = np.vstack([spread_points(), [[0, 0, 3.0], [0, 1.6, 3.5]]])
    px = project(world) + np.array([[10.0, -10.0], [-10.0, 10.0]] * len(world))[:len(world)]
    s.spots = [[Pair(p, w, "head")] for p, w in zip(px, world)]
    s.on_headset(touch(0.0))
    s.act("solve")
    assert s.status().startswith("solved"), s.status()


def test_pose_solve_saves_pairs_for_offline_check(tmp_path):
    import json
    lens_only(tmp_path)
    s = PoseStep("cam", Link(), Factory(), calib_dir=tmp_path)
    s.spots = [[Pair(np.array([1.0, 2.0]), np.array([0.1, 1.6, 3.0]), "head")]] * 8
    s.on_headset(touch(-0.7))
    s.act("solve")
    d = json.loads((tmp_path / "cam_pairs.json").read_text())
    assert d["floor_y"] == -0.7 and len(d["pairs"]) == 8
    assert d["pairs"][0] == {"kind": "head", "pixel": [1.0, 2.0], "point": [0.1, 1.6, 3.0]}


def test_pose_undo_drops_last_spot(tmp_path):
    lens_only(tmp_path)
    s = PoseStep("cam", Link(), Factory(), calib_dir=tmp_path)
    p = Pair(np.zeros(2), np.zeros(3), "head")
    s.spots = [[p], [p, Pair(np.zeros(2), np.zeros(3), "ankle")]]
    s.collector.last_spot = np.zeros(3)
    assert s.act("undo") is True
    assert len(s.spots) == 1 and s.collector.last_spot is None


# --- accuracy ---
from eagleeye.detector import base_pixel
from eagleeye.geometry import house_to_unity, pixel_to_ground
from eagleeye.steps import AccuracyStep


class BlockDetector(FakeDetector):
    """One detection whose mask is a block low in a 1280x720 frame (below the horizon of the test camera)."""
    def detect(self, frame):
        mask = np.zeros(frame.shape[:2], bool)
        mask[400:450, 600:650] = True
        return [Detection(self.prompts[0], 0.9, mask, (600, 400, 650, 450))]


def posed(tmp_path, name="cam"):
    from test_geometry import D as GD, K as GK, RVEC, TVEC
    save_calib(CameraCalib(name=name, image_size=(1280, 720), K=GK, D=GD, reproj_px=0.3,
                           rvec=RVEC, tvec=TVEC, floor_y=0.0, pose_reproj_px=1.0), tmp_path)
    mask = np.zeros((720, 1280), bool)
    mask[400:450, 600:650] = True
    return pixel_to_ground(base_pixel(mask), GK, GD, RVEC, TVEC, 0.0)


def test_accuracy_blocked_states(tmp_path):
    assert AccuracyStep("cam", Link(), Factory(), calib_dir=tmp_path).status() == "no lens yet: do a Room scan or Lens calibration"
    lens_only(tmp_path)
    assert AccuracyStep("cam", Link(), Factory(), calib_dir=tmp_path).status() == "needs pose calibration first"


def test_accuracy_sends_objects_at_ground_point(tmp_path):
    g = posed(tmp_path)
    link = Link()
    s = AccuracyStep("cam", link, Factory(BlockDetector()), calib_dir=tmp_path)
    assert s.status() == "pick an object"
    assert s.act("object:chair") is True
    s.on_frame(np.zeros((720, 1280, 3), np.uint8), 0.0)
    msg = link.sent[-1]
    assert msg["type"] == "objects" and msg["objects"][0]["label"] == "chair"
    assert np.allclose(msg["objects"][0]["pos"], house_to_unity(g), atol=1e-6)
    assert s.boxes[0][0] == "chair" and np.allclose(s.boxes[0][2], g, atol=1e-6)  # the page's 3D view, room frame


def test_accuracy_truth_gives_error(tmp_path):
    g = posed(tmp_path)
    s = AccuracyStep("cam", Link(), Factory(BlockDetector()), calib_dir=tmp_path)
    s.act("object:chair")
    for i in range(5):
        s.on_frame(np.zeros((720, 1280, 3), np.uint8), float(i))
    s.on_headset(Touch(0.0, "truth", g))
    assert s.status().startswith("err 0.00 m")
    assert s.act("clear_truth") is True and s.status().startswith("err - m")


def level_posed(tmp_path, name="cam"):
    from test_geometry import D as GD, K as GK
    from test_people import RV, TV
    save_calib(CameraCalib(name=name, image_size=(1280, 720), K=GK, D=GD, reproj_px=0.3,
                           rvec=RV, tvec=TV, floor_y=0.0, pose_reproj_px=1.0), tmp_path)


class PersonDetector(FakeDetector):
    """A person at (x, 0, z) (default: seen from the level camera), outlined only from above the head to the waist."""
    def __init__(self, x=0.3, z=3.0, proj=None):
        super().__init__(); self.x, self.z, self.proj = x, z, proj

    def detect(self, frame):
        from test_people import px
        proj = self.proj or px
        (u, top), (_, waist) = proj([self.x, 1.9, self.z]), proj([self.x, 0.9, self.z])
        mask = np.zeros(frame.shape[:2], bool)
        mask[int(top):int(waist), int(u) - 30:int(u) + 30] = True
        return [Detection(self.prompts[0], 0.9, mask, (u - 30, top, u + 30, waist))]


class FakePose:
    """Zero-arg keypoint-model factory that returns itself; counts calls (the real one loads a pose model)."""
    def __init__(self, feet, head_y=1.6, x=0.3, z=3.0, proj=None):
        self.feet, self.head_y, self.calls, self.where = feet, head_y, 0, dict(x=x, z=z)
        if proj is not None:
            self.where["proj"] = proj

    def __call__(self):
        self.calls += 1
        return self

    def detect(self, frame):
        from test_people import person_kpts
        return [person_kpts(self.feet, self.head_y, **self.where)]


def test_accuracy_places_person_with_hidden_feet_by_head(tmp_path):
    level_posed(tmp_path); link = Link(); pose = FakePose(feet=False)
    s = AccuracyStep("cam", link, Factory(PersonDetector()), calib_dir=tmp_path, keypoints=pose)
    s.act("object:person"); s.on_frame(np.zeros((720, 1280, 3), np.uint8), 0.0)
    o = link.sent[-1]["objects"][0]
    assert o["label"] == "person (approx)"
    assert np.allclose(o["pos"], house_to_unity([0.3, 0.0, 3.0]), atol=0.05)


def test_accuracy_learns_head_height_then_drops_approx(tmp_path):
    level_posed(tmp_path); link = Link(); pose = FakePose(feet=True, head_y=1.75)
    s = AccuracyStep("cam", link, Factory(PersonDetector()), calib_dir=tmp_path, keypoints=pose)
    s.act("object:person"); s.on_frame(np.zeros((720, 1280, 3), np.uint8), 0.0)
    pose.feet = False; s.on_frame(np.zeros((720, 1280, 3), np.uint8), 0.1)
    o = link.sent[-1]["objects"][0]
    assert o["label"] == "person" and np.allclose(o["pos"], house_to_unity([0.3, 0.0, 3.0]), atol=0.05)


def test_accuracy_holds_box_through_one_missed_frame(tmp_path):
    posed(tmp_path); link = Link(); det = BlockDetector()
    s = AccuracyStep("cam", link, Factory(det), calib_dir=tmp_path)
    s.act("object:chair"); s.on_frame(np.zeros((720, 1280, 3), np.uint8), 0.0)
    det.detect = lambda frame: []
    s.on_frame(np.zeros((720, 1280, 3), np.uint8), 0.2)
    assert len(link.sent[-1]["objects"]) == 1


def test_accuracy_pose_model_not_loaded_without_people(tmp_path):
    posed(tmp_path); pose = FakePose(feet=True)
    s = AccuracyStep("cam", Link(), Factory(BlockDetector()), calib_dir=tmp_path, keypoints=pose)
    s.act("object:chair"); s.on_frame(np.zeros((720, 1280, 3), np.uint8), 0.0)
    assert pose.calls == 0


def test_accuracy_short_person_far_from_low_camera_keeps_one_box(tmp_path):
    # a camera 0.91 m high; a person of 1.55 m (ear 1.45) at 4.5 m lands >1 m off when placed at the 1.60 default
    import cv2
    from test_geometry import D as GD, K as GK, look_pose
    rv, tv = look_pose(np.array([0.0, 0.91, 0.0]), 8)
    proj = lambda p: cv2.fisheye.projectPoints(np.asarray(p, float).reshape(1, 1, 3), rv, tv, GK, GD)[0].ravel()
    save_calib(CameraCalib(name="cam", image_size=(1280, 720), K=GK, D=GD, reproj_px=0.3,
                           rvec=rv, tvec=tv, floor_y=0.0, pose_reproj_px=1.0), tmp_path)
    link = Link(); pose = FakePose(feet=True, head_y=1.45, x=0.3, z=4.5, proj=proj)
    s = AccuracyStep("cam", link, Factory(PersonDetector(0.3, 4.5, proj)), calib_dir=tmp_path, keypoints=pose)
    s.act("object:person")
    for i in range(5):
        s.on_frame(np.zeros((720, 1280, 3), np.uint8), i * 0.1)
    pose.feet = False
    for i in range(5, 10):
        s.on_frame(np.zeros((720, 1280, 3), np.uint8), i * 0.1)
    objs = link.sent[-1]["objects"]
    assert [o["label"] for o in objs] == ["person"]
    assert np.allclose(objs[0]["pos"], house_to_unity([0.3, 0.0, 4.5]), atol=0.05)


def test_accuracy_remembers_a_chairs_size_across_object_changes(tmp_path):
    from eagleeye.placement_sim import _line_of_sight, chair_parts, outline, sim_calib
    save_calib(sim_calib(), tmp_path)
    det = FakeDetector()
    mask = outline(chair_parts("office", _line_of_sight(3.0)), sim_calib())
    det.detect = lambda frame: [Detection("chair", 0.9, mask, (0, 0, 9, 9))]
    s = AccuracyStep("sim", Link(), Factory(det), calib_dir=tmp_path)
    s.act("object:chair")
    s.on_frame(np.zeros((720, 1280, 3), np.uint8), 0.0)
    s.act("object:person")
    s.act("object:chair")
    assert s.tracker.tracks == [] and s.tracker.learned("chair", None) is not None



def test_accuracy_recalibrated_uses_the_new_pose_and_keeps_the_object_choice(tmp_path):
    g, link = posed(tmp_path), Link()
    s = AccuracyStep("cam", link, Factory(BlockDetector()), calib_dir=tmp_path)
    s.act("object:chair")
    frame = np.zeros((720, 1280, 3), np.uint8)
    s.on_frame(frame, 0.0)
    memory, c = s.tracker.memory, load_calib("cam", tmp_path)
    R = cv2.Rodrigues(c.rvec)[0]
    save_calib(replace(c, tvec=c.tvec - R @ [1.0, 0, 0]), tmp_path)  # the camera now sits 1 m further along x
    s.recalibrated()
    assert not s.window and s.tracker.memory is memory
    s.on_frame(frame, 0.1)
    assert np.allclose(link.sent[-1]["objects"][0]["pos"], house_to_unity(g + [1.0, 0, 0]), atol=1e-6)


def test_accuracy_starts_once_the_camera_is_placed(tmp_path):
    lens_only(tmp_path)
    s = AccuracyStep("cam", Link(), Factory(BlockDetector()), calib_dir=tmp_path)
    posed(tmp_path)
    s.recalibrated()
    assert s.status() == "pick an object"


# --- accuracy with the 3D body model ---
class FakeBodies:
    """Zero-arg body-model factory that returns itself: one body per box, for the person whose pixels the box holds."""
    def __init__(self, people=(), nan=False):
        self.people, self.nan, self.calls = list(people), nan, 0  # people: joints in the house frame

    def __call__(self):
        self.calls += 1
        return self

    def estimate(self, frame, boxes, calib):
        import cv2
        from eagleeye.body import Body
        from eagleeye.geometry import project_house
        out = []
        for x0, y0, x1, y1 in boxes:
            j = min(self.people, key=lambda j: abs(project_house(j, calib)[0, 0] - (x0 + x1) / 2))
            cam = j @ cv2.Rodrigues(calib.rvec)[0].T + calib.tvec
            out.append(Body(cam * (np.nan if self.nan else 1.0), project_house(j, calib), np.full(24, 0.06), cam))
        return out

    def estimate_many(self, pictures):
        return [self.estimate(*p) for p in pictures]


def person_det(j, below=None, score=0.9):
    """Detection boxed around the person's joints, without what lies below height `below`."""
    from eagleeye.geometry import project_house
    from eagleeye.placement_sim import sim_calib
    px = project_house(j, sim_calib())
    x0, y0, x1, y1 = (int(v) for v in (*(px.min(0) - 20), *(px.max(0) + 20)))
    if below is not None:
        y1 = int(project_house(np.array([[j[0, 0], below, j[0, 2]]]), sim_calib())[0, 1])
    mask = np.zeros((720, 1280), bool)
    mask[max(0, y0):y1, x0:x1] = True
    return Detection("person", score, mask, (x0, y0, x1, y1))


def body_step(tmp_path, bodies, keypoints=None):
    from eagleeye.placement_sim import sim_calib
    save_calib(sim_calib(), tmp_path)
    det, link = FakeDetector(), Link()
    return AccuracyStep("sim", link, Factory(det), calib_dir=tmp_path, keypoints=keypoints, bodies=bodies), det, link


BLANK = np.zeros((720, 1280, 3), np.uint8)


def test_accuracy_places_a_sitting_person_with_the_body_model(tmp_path):
    from eagleeye.placement_sim import body_joints
    stand, sit = (body_joints(p, 1.75, 0.3, 3.0) for p in ("stand", "sit"))
    pose, bodies = FakePose(feet=False), FakeBodies([stand])
    s, det, link = body_step(tmp_path, bodies, pose)
    s.act("object:person")
    det.detect = lambda frame: [person_det(stand)]
    for i in range(5):
        s.on_frame(BLANK, i / 15)
    bodies.people = [sit]
    det.detect = lambda frame: [person_det(sit, below=0.45)]
    for i in range(5, 20):
        s.on_frame(BLANK, i / 15)
    objs = link.sent[-1]["objects"]
    assert [o["label"] for o in objs] == ["person"]
    assert np.allclose(s.tracker.tracks[0].pos, [0.3, 0.0, 3.0], atol=0.15)  # the box's own centre is nearer the knees
    assert pose.calls == 0 and bodies.calls >= 1


def test_accuracy_two_people_each_get_their_own_body(tmp_path):
    from eagleeye.placement_sim import body_joints
    people = [body_joints("stand", 1.75, x, 3.0) for x in (-0.4, 0.4)]
    s, det, link = body_step(tmp_path, FakeBodies(people))
    s.act("object:person")
    det.detect = lambda frame: [person_det(people[1], score=0.8), person_det(people[0], score=0.9)]
    for i in range(5):
        s.on_frame(BLANK, i / 15)
    assert sorted(round(o["pos"][0], 1) for o in link.sent[-1]["objects"]) == [-0.4, 0.4]


def test_accuracy_one_person_found_twice_gets_one_box(tmp_path):
    from eagleeye.placement_sim import body_joints
    j = body_joints("sit", 1.75, 0.3, 3.0)
    s, det, link = body_step(tmp_path, FakeBodies([j]))
    s.act("object:person")
    det.detect = lambda frame: [person_det(j), person_det(j, below=0.45, score=0.5)]
    for i in range(5):
        s.on_frame(BLANK, i / 15)
    assert len(link.sent[-1]["objects"]) == 1


def test_accuracy_sends_a_box_shaped_like_the_body(tmp_path):
    from eagleeye.placement_sim import body_joints
    j = body_joints("sit", 1.75, 0.3, 3.0)
    s, det, link = body_step(tmp_path, FakeBodies([j]))
    s.act("object:person")
    det.detect = lambda frame: [person_det(j)]
    for i in range(5):
        s.on_frame(BLANK, i / 15)
    [o] = link.sent[-1]["objects"]
    lo, hi = j.min(0), j.max(0)
    assert np.allclose(o["size"], [hi[0] - lo[0], hi[1], hi[2] - lo[2]], atol=0.05)
    assert np.allclose(o["pos"], house_to_unity([(lo[0] + hi[0]) / 2, 0, (lo[2] + hi[2]) / 2]), atol=0.05)


def test_accuracy_sends_what_the_camera_sees(tmp_path):
    from eagleeye.geometry import camera_center
    from eagleeye.placement_sim import sim_calib
    s, _, link = body_step(tmp_path, FakeBodies())
    s.on_frame(BLANK, 0.0)  # before an object is picked
    view = link.sent[-1]["view"]
    assert np.allclose(view[0], house_to_unity(camera_center(sim_calib())), atol=0.001) and len(view) == 33


def test_accuracy_picture_shows_joints_and_box(tmp_path):
    from eagleeye.geometry import project_house
    from eagleeye.placement_sim import body_joints, sim_calib
    from eagleeye.steps import BOX_BGR, GUESS_BGR, SURE_BGR
    j = body_joints("stand", 1.75, 0.3, 3.0)
    bodies = FakeBodies([j])
    s, det, link = body_step(tmp_path, bodies)
    s.act("object:person")
    det.detect = lambda frame: [person_det(j)]
    real = bodies.estimate

    def legs_hidden(*a):
        out = real(*a)
        out[0].sigma[[4, 5, 7, 8, 10, 11]] = 0.4
        return out
    bodies.estimate = legs_hidden
    out = s.on_frame(BLANK, 0.0)
    near = lambda p, bgr: (out[int(p[1]) - 6:int(p[1]) + 7, int(p[0]) - 6:int(p[0]) + 7] == bgr).all(-1).any()
    px = project_house(j, sim_calib())
    assert near((px[16] + px[18]) / 2, SURE_BGR) and near((px[4] + px[7]) / 2, GUESS_BGR)
    top = project_house(np.array([[(j[:, 0].min() + j[:, 0].max()) / 2, j[:, 1].max(), j[:, 2].min()]]), sim_calib())[0]
    assert near(top, BOX_BGR)


def headset_step(tmp_path, off=(0.0, 0.0, 0.0), people=1):
    """An accuracy step seeing the wearer stand still; the headset reports itself `off` metres from their head."""
    from eagleeye.geometry import unity_to_house
    from eagleeye.headpose import EAR_MID_OFFSET
    from eagleeye.placement_sim import body_joints
    js = [body_joints("stand", 1.75, 0.3 + i, 3.0) for i in range(people)]
    s, det, link = body_step(tmp_path, FakeBodies(js))
    s.act("object:person")
    det.detect = lambda frame: [person_det(j) for j in js]
    head = js[0][15] - unity_to_house(EAR_MID_OFFSET) + off
    return s, lambda t, moved=0.0: (s.on_headset(HeadsetPose(t, head + [moved, 0, 0], np.eye(3))), s.on_frame(BLANK, t))


def test_accuracy_shows_how_far_the_head_is_from_the_headset(tmp_path):
    s, see = headset_step(tmp_path, off=(-0.3, 0.0, 0.1))
    for i in range(40):
        see(i / 10)
    assert "head 0.32 m from headset (x +0.30, z -0.10)" in s.status()


def test_accuracy_ignores_the_headset_while_it_moves(tmp_path):
    s, see = headset_step(tmp_path)
    for i in range(40):
        see(i / 10, moved=i * 0.05)  # the camera's picture is about a second old
    assert "headset" not in s.status()


def test_accuracy_ignores_a_headset_that_stopped_sending(tmp_path):
    s, see = headset_step(tmp_path)
    for i in range(30):
        s.on_headset(HeadsetPose(i / 10, np.zeros(3), np.eye(3)))
    for i in range(5):
        s.on_frame(BLANK, 10 + i / 10)
    assert "headset" not in s.status()


def test_accuracy_cannot_tell_who_wears_the_headset_among_two(tmp_path):
    s, see = headset_step(tmp_path, people=2)
    for i in range(40):
        see(i / 10)
    assert "headset" not in s.status()


def test_box_reaching_behind_the_camera_is_drawn_without_stray_lines():
    from eagleeye.placement_sim import sim_calib
    from eagleeye.steps import draw_box
    out = BLANK.copy()
    draw_box(out, np.array([0.0, 0.0, -3.0]), (0.5, 1.8, 0.5), sim_calib())
    assert not out.any()
    draw_box(out, np.array([0.0, 0.0, 0.1]), (0.6, 1.8, 0.6), sim_calib())  # around the camera: must not fail


def test_accuracy_body_model_not_loaded_without_people(tmp_path):
    bodies = FakeBodies()
    s, _, _ = body_step(tmp_path, bodies)
    s.act("object:chair")
    s.on_frame(BLANK, 0.0)
    assert bodies.calls == 0


def test_accuracy_nan_body_sends_finite_positions(tmp_path):
    from eagleeye.placement_sim import body_joints
    j = body_joints("stand", 1.75, 0.3, 3.0)
    s, det, link = body_step(tmp_path, FakeBodies([j], nan=True))
    s.act("object:person")
    det.detect = lambda frame: [person_det(j)]
    for i in range(3):
        s.on_frame(BLANK, i / 15)
    objs = link.sent[-1]["objects"]
    assert len(objs) == 1 and np.isfinite(objs[0]["pos"]).all() and np.isfinite(objs[0]["size"]).all()
