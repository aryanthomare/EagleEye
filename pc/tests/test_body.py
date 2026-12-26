import time

import cv2
import numpy as np
import pytest

from eagleeye.body import NLF_WEIGHTS, SEEN_SIGMA_M, Body, BodyModel, _inside, place_body, real_people
from eagleeye.config import CameraCalib
from eagleeye.geometry import project_house
from eagleeye.placement_sim import body_joints, sim_calib

CAL = sim_calib()


def body(pose, height, z, error=1.0, sigma=0.06):
    """What the model reports for a person at (0.3, z) when its distance is off by the factor `error`."""
    j = body_joints(pose, height, 0.3, z)
    cam = j @ cv2.Rodrigues(CAL.rvec)[0].T + CAL.tvec
    return Body(cam * error, project_house(j, CAL), np.full(24, sigma)), j


def outline(b, below=None):
    b, j = b
    x0, y0 = b.px.min(0) - 25
    x1, y1 = b.px.max(0) + 25
    if below is not None:
        y1 = project_house(np.array([[j[0, 0], below, j[0, 2]]]), CAL)[0, 1]
    m = np.zeros((720, 1280), bool)
    m[max(0, int(y0)):int(y1), max(0, int(x0)):int(x1)] = True
    return m


def test_seen_feet_lock_to_the_floor_and_give_the_size_correction():
    b = body("stand", 1.75, 3.0, error=0.90)
    p = place_body(b[0], outline(b), CAL)
    assert np.allclose(p.pos, [0.3, 0.0, 3.0], atol=0.03)
    assert p.sample == pytest.approx(1 / 0.90, abs=0.01) and p.approx is False


@pytest.mark.parametrize("pose", ["stand", "sit"])
def test_hidden_feet_use_the_remembered_correction(pose):
    b = body(pose, 1.75, 3.0, error=0.90)
    p = place_body(b[0], outline(b, below=0.45), CAL, scale=1 / 0.90)
    assert np.allclose(p.pos, [0.3, 0.0, 3.0], atol=0.03) and p.sample is None and p.approx is False


def test_hidden_feet_never_seen_is_approx_with_a_wider_range():
    b = body("sit", 1.75, 3.0)
    known, unknown = (place_body(b[0], outline(b, below=0.45), CAL, scale=s) for s in (1.0, None))
    assert unknown.approx is True
    assert np.linalg.eigvalsh(unknown.cov)[-1] > np.linalg.eigvalsh(known.cov)[-1]


def test_feet_up_are_not_pulled_to_the_floor():
    b = body("feet_up", 1.75, 3.0)
    p = place_body(b[0], outline(b), CAL, scale=1.0)
    assert p.sample is None and np.allclose(p.pos, [0.3, 0.0, 3.0], atol=0.03)


def test_feet_up_are_not_pulled_to_the_floor_by_a_high_camera():
    high = sim_calib()
    R = cv2.Rodrigues(np.array([np.radians(30), 0, 0]))[0] @ cv2.Rodrigues(high.rvec)[0]  # looks down into the room
    high.rvec, high.tvec = cv2.Rodrigues(R)[0].ravel(), -R @ np.array([0.0, 2.6, 0.0])
    j = body_joints("feet_up", 1.75, 0.3, 3.0)
    b = Body(j @ R.T + high.tvec, project_house(j, high), np.full(24, 0.06))
    assert (b.px[[7, 8]] > 0).all() and (b.px[[7, 8]] < [1280, 720]).all()
    p = place_body(b, np.ones((720, 1280), bool), high, scale=1.0)
    assert p.sample is None and np.allclose(p.pos, [0.3, 0.0, 3.0], atol=0.03)


def test_an_ankle_outside_the_persons_own_outline_is_not_seen():
    b = body("stand", 1.75, 3.0)
    assert place_body(b[0], outline(b, below=0.60), CAL, scale=1.0).sample is None


def test_nan_joints_give_none():
    b = body("stand", 1.75, 3.0)
    b[0].joints[3] = np.nan
    assert place_body(b[0], outline(b), CAL) is None


def surface(b, by=0.0):
    """The body with its joints as its surface, lifted by `by` metres."""
    b, j = b
    b.verts = (j + [0, by, 0]) @ cv2.Rodrigues(CAL.rvec)[0].T + CAL.tvec
    return b


@pytest.mark.parametrize("pose", ["stand", "sit"])
def test_the_box_holds_the_whole_body_and_starts_at_the_floor(pose):
    b = body(pose, 1.75, 3.0)
    p = place_body(surface(b), outline(b), CAL, scale=1.0)
    lo, hi = p.box + p.pos
    assert lo[1] == 0 and hi[1] == pytest.approx(b[1][:, 1].max(), abs=0.03)
    assert np.allclose([lo[[0, 2]], hi[[0, 2]]], [b[1].min(0)[[0, 2]], b[1].max(0)[[0, 2]]], atol=0.03)


def test_the_box_gets_the_size_correction():
    b = body("stand", 1.75, 3.0, error=0.90)
    surface(b).verts *= 0.90
    p = place_body(b[0], outline(b), CAL)
    assert p.box[1, 1] == pytest.approx(b[1][:, 1].max(), abs=0.03)


def test_the_box_of_a_body_on_a_bed_starts_above_the_floor():
    b = body("feet_up", 1.75, 3.0)
    p = place_body(surface(b, by=0.3), outline(b), CAL, scale=1.0)
    assert p.box[0, 1] == pytest.approx(b[1][:, 1].min() + 0.3, abs=0.03)


def test_no_surface_no_box():
    b = body("stand", 1.75, 3.0)
    assert place_body(b[0], outline(b), CAL).box is None


def test_a_hand_taken_for_a_person_is_dropped():
    person, hand = body("stand", 1.75, 3.0)[0], body("stand", 1.75, 4.8, sigma=2.2)[0]
    assert real_people([person, hand]) == [0]


def test_a_mostly_hidden_person_is_kept():
    b = body("sit", 1.75, 1.6, sigma=0.75)[0]
    b.sigma[12] = 0.19  # the least sure real one so far: seen over the back of a chair
    assert real_people([b]) == [0]


def test_one_person_found_twice_is_kept_once_by_the_surer_body():
    unsure, sure = body("sit", 1.75, 3.0, error=1.03, sigma=0.4)[0], body("sit", 1.75, 3.0, sigma=0.1)[0]
    assert real_people([unsure, sure]) == [1] and real_people([sure, unsure]) == [0]


def test_people_side_by_side_are_both_kept():
    a, b = body("stand", 1.75, 3.0)[0], body("stand", 1.75, 3.0)[0]
    b.joints = b.joints + [0.45, 0, 0]  # shoulder to shoulder
    assert real_people([a, b]) == [0, 1]


@pytest.mark.slow
@pytest.mark.skipif(not NLF_WEIGHTS.exists(), reason="NLF weights not downloaded")
def test_real_model_keeps_its_distance_when_the_legs_are_hidden():
    from ultralytics.utils import ASSETS
    img = cv2.imread(str(ASSETS / "bus.jpg"))
    h, w = img.shape[:2]
    cal = CameraCalib("bus", (w, h), np.array([[w, 0, w / 2], [0, w, h / 2], [0, 0, 1.0]]), np.zeros(4), 0.0)
    m, boxes = BodyModel(), [(51, 398, 248, 904), (223, 406, 344, 860)]
    assert m.estimate(img, [], cal) == []
    for box, whole in zip(boxes, m.estimate(img, boxes, cal)):
        cut = int(whole.px[[1, 2], 1].max()) + 10
        hid = img.copy()
        hid[cut:] = 110
        part = m.estimate(hid, [(box[0], box[1], box[2], cut)], cal)[0]
        a, b = (np.linalg.norm(x.joints[15]) for x in (whole, part))
        assert 1.0 < a < 10.0 and abs(b / a - 1) < 0.10 and part.sigma[7] > whole.sigma[7]


@pytest.mark.slow
@pytest.mark.skipif(not NLF_WEIGHTS.exists(), reason="NLF weights not downloaded")
def test_real_model_sees_the_same_in_several_pictures_at_once():
    from ultralytics.utils import ASSETS
    pictures = []
    for name, boxes in (("bus", [(51, 398, 248, 904), (223, 406, 344, 860)]), ("bus", []), ("zidane", [(745, 40, 1140, 715)])):
        img = cv2.imread(str(ASSETS / f"{name}.jpg"))
        h, w = img.shape[:2]
        f = w if name == "bus" else 0.7 * w  # each picture has its own lens
        pictures.append((img, boxes, CameraCalib(name, (w, h), np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]]), np.zeros(4), 0.0)))
    m = BodyModel()
    many = m.estimate_many(pictures)
    assert [len(x) for x in many] == [2, 0, 1] and m.estimate_many(pictures[1:2]) == [[]]
    for picture, together in zip(pictures, many):
        for a, b in zip(m.estimate(*picture), together, strict=True):
            sure = a.sigma < SEEN_SIGMA_M  # guesses about legs below the picture change with the black edge
            assert sure.sum() >= 12 and np.linalg.norm(a.joints - b.joints, axis=1)[sure].max() < 0.02
            assert np.abs(a.px - b.px)[sure].max() < 2


def test_near_the_outline_is_the_grown_outline():
    rng = np.random.default_rng(0)
    mask = cv2.resize(rng.integers(0, 2, (9, 16), np.uint8), (160, 90), interpolation=cv2.INTER_NEAREST) & rng.integers(0, 2, (90, 160), np.uint8)
    mask[:, 60:110] = 0
    for near in (0, 1, 7):
        grown = cv2.dilate(mask, np.ones((2 * near + 1,) * 2, np.uint8)).astype(bool)
        for u, v in rng.uniform(-5, [165, 95], (300, 2)):
            i, j = round(v), round(u)
            assert _inside((u, v), mask.astype(bool), near) == (0 <= i < 90 and 0 <= j < 160 and grown[i, j])


@pytest.mark.slow
@pytest.mark.skipif(not NLF_WEIGHTS.exists(), reason="NLF weights not downloaded")
def test_real_model_does_not_freeze_when_the_number_of_people_changes():
    m, img, took = BodyModel(), np.full((720, 1280, 3), 90, np.uint8), []
    for people in ((1,), (1,), (1, 1), (1, 1), (2, 1), (2, 1), (3, 1, 1), (3, 1, 1)):
        t = time.perf_counter()
        m.estimate_many([(img, [(300 + 90 * i, 100, 500 + 90 * i, 700) for i in range(n)], CAL) for n in people])
        took.append(time.perf_counter() - t)
    assert max(took[1:]) < 0.6  # the first run ever is slower; with the optimizer on a new number took 1-5 s, twice
