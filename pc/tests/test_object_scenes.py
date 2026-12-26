"""Chairs over time through the real Accuracy step: what changed, the width or the floor contact?"""
import numpy as np
import pytest

from eagleeye.config import save_calib
from eagleeye.detector import Detection
from eagleeye.geometry import unity_to_house
from eagleeye.placement_sim import CHAIR_H, _box, _line_of_sight, chair_parts, outline, sim_calib
from eagleeye.steps import AccuracyStep

CAL = sim_calib()
BLANK = np.zeros((720, 1280, 3), np.uint8)


class Scene:
    def __init__(self, tmp_path):
        save_calib(CAL, tmp_path)
        self.masks, self.n = [], 0
        self.step = AccuracyStep("sim", self, lambda: self, calib_dir=tmp_path)
        self.step.act("object:chair")

    def set_prompts(self, prompts):
        pass

    def detect(self, frame):
        return [Detection("chair", 0.9 - 0.01 * i, m, (0, 0, 9, 9)) for i, m in enumerate(self.masks)]

    def detect_many(self, frames):
        return [self.detect(f) for f in frames]

    def send(self, msg):
        self.boxes = sorted(float(np.hypot(*unity_to_house(o["pos"])[[0, 2]])) for o in msg["objects"])

    def show(self, *masks, frames=1):
        """Floor distances of the boxes after these outlines were seen for some frames."""
        for _ in range(frames):
            self.masks = masks
            self.step.on_frame(BLANK, self.n / 15)
            self.n += 1
        return self.boxes


@pytest.fixture
def scene(tmp_path):
    return Scene(tmp_path)


def box_chair(d, width=0.62, depth=None, turn=0.0, x=0.3):
    """Box-shaped chair whose front was at floor distance d before it turned about its centre."""
    depth = width if depth is None else depth
    u = np.array([x, 0, 3.0]) / np.hypot(x, 3.0)
    return outline([_box(u * (d + depth / 2), u, width, 0.0, CHAIR_H, turn, depth)], CAL)


def office(d, hidden_below=None):
    edge = _line_of_sight(d)
    return outline(chair_parts("office", edge), CAL, None if hidden_below is None else edge + [0, hidden_below, 0])


def right_half(mask):
    cols = np.flatnonzero(mask.any(0))
    out = mask.copy()
    out[:, :(cols[0] + cols[-1]) // 2] = False
    return out


@pytest.mark.parametrize("covered_frames", [1, 30])
def test_a_chair_uncovered_from_the_side_is_placed_by_its_floor_contact(scene, covered_frames):
    scene.show(right_half(office(3.0)), frames=covered_frames)
    for _ in range(30):
        assert scene.show(office(3.0)) == pytest.approx([3.0], abs=0.15)


@pytest.mark.parametrize("width", [0.61, 0.80])
def test_two_chairs_of_different_size_keep_their_own_place(scene, width):
    small, large = box_chair(2.5, 0.45), box_chair(3.5, width, x=-0.9)
    scene.show(small)
    assert scene.show(small, large, frames=30) == pytest.approx([2.5, 3.5], abs=0.2)


def test_a_remembered_width_never_overrides_a_different_visible_chair(scene):
    scene.show(box_chair(2.5, 0.45), frames=20)
    scene.step.act("object:person")
    scene.step.act("object:chair")
    assert scene.show(box_chair(3.5, 0.80), frames=5) == pytest.approx([3.5], abs=0.2)


@pytest.mark.parametrize("depth, degrees", [(0.52, 45), (0.60, 90)])
@pytest.mark.parametrize("frames", [1, 8, 15])
def test_a_turned_chair_stays_put(scene, depth, degrees, frames):
    scene.show(box_chair(3.0, 0.45, depth), frames=20)
    for i in range(1, frames + 1):
        scene.show(box_chair(3.0, 0.45, depth, np.radians(degrees) * i / frames))
    assert scene.show(box_chair(3.0, 0.45, depth, np.radians(degrees)), frames=45) == pytest.approx([3.0], abs=0.25)


@pytest.mark.parametrize("d", [2.5, 3.0, 4.0])
@pytest.mark.parametrize("seconds", [2, 4, 10])
def test_a_slowly_hidden_chair_stays_put(scene, d, seconds):
    scene.show(office(d), frames=20)
    for h in np.linspace(0, 0.40, seconds * 15):
        scene.show(office(d, h))
    assert scene.show(office(d, 0.40), frames=30) == pytest.approx([d], abs=0.30)
    assert scene.show(office(d), frames=20) == pytest.approx([d], abs=0.15)


def test_a_hidden_chair_that_is_pushed_is_followed(scene):
    scene.show(office(3.0), frames=20)
    scene.show(office(3.0, 0.40), frames=15)
    for d in np.linspace(3.0, 3.6, 15):
        scene.show(office(d, 0.40))
    assert scene.show(office(3.6, 0.40), frames=30) == pytest.approx([3.6], abs=0.25)


def test_a_chair_hidden_in_two_steps_stays_put(scene):
    scene.show(office(3.0), frames=20)
    scene.show(office(3.0, 0.20), frames=45)
    assert scene.show(office(3.0, 0.40), frames=30) == pytest.approx([3.0], abs=0.30)


def test_a_chair_pushed_away_in_full_view_is_followed(scene):
    scene.show(office(2.0), frames=20)
    for d in np.linspace(2.0, 4.0, 30):
        assert len(scene.show(office(d))) == 1
    assert scene.show(office(4.0), frames=15) == pytest.approx([4.0], abs=0.15)


def test_one_outline_reaching_too_low_does_no_lasting_harm(scene):
    scene.show(office(3.0), frames=20)
    scene.show(office(3.0) | office(2.3))
    assert scene.show(office(3.0), frames=30) == pytest.approx([3.0], abs=0.15)


def test_a_first_outline_reaching_too_low_does_no_lasting_harm(scene):
    scene.show(office(3.0) | office(2.3))
    assert scene.show(office(3.0), frames=30) == pytest.approx([3.0], abs=0.15)


def test_a_thin_lamp_whose_wide_foot_gets_hidden_stays_put(scene):
    edge = _line_of_sight(3.0)
    u = edge / 3.0
    parts = [_box(edge + u * 0.15, u, 0.30, 0.0, 0.05), _box(edge + u * 0.15, u, 0.12, 0.05, 1.5)]
    scene.show(outline(parts, CAL), frames=20)
    assert scene.show(outline(parts, CAL, edge + [0, 0.4, 0]), frames=30) == pytest.approx([3.0], abs=0.40)


def test_a_chair_known_only_by_direction_holds_its_distance(scene):
    # slides sideways out of the picture's corner: cut off at the bottom and the side, then stands there for 15 s
    corner = lambda d, x: outline(chair_parts("office", np.array([x, 0, np.sqrt(d * d - x * x)])), CAL)
    scene.show(corner(2.0, 0.3), frames=20)
    for k in np.linspace(0, 1, 20):
        scene.show(corner(2.0 - 0.5 * k, 0.3 + 0.85 * k))
    m = corner(1.5, 1.15)
    rows, cols = np.flatnonzero(m.any(1)), np.flatnonzero(m.any(0))
    assert rows[-1] == 719 and (cols[0] == 0 or cols[-1] == 1279)
    before = scene.show(m)
    after = scene.show(m, frames=225)
    assert after == pytest.approx(before, abs=0.15) and after == pytest.approx([1.5], abs=0.35)
