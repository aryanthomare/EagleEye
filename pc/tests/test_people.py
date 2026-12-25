import cv2
import numpy as np
import pytest

from eagleeye.config import CameraCalib
from eagleeye.headpose import ANKLE_H, L_ANKLE, L_EAR, R_ANKLE, R_EAR
from eagleeye.people import match_pose, place_person
from test_geometry import CAM_C, D, K, look_pose

RV, TV = look_pose(CAM_C, 10)  # level-ish, so a standing person's head and feet are both in frame
CAL = CameraCalib(name="t", image_size=(1280, 720), K=K, D=D, reproj_px=0.3, rvec=RV, tvec=TV, floor_y=0.0)


def px(p):
    out, _ = cv2.fisheye.projectPoints(np.asarray(p, float).reshape(1, 1, 3), RV, TV, K, D)
    return out.ravel()


def person_kpts(feet, head_y=1.6, x=0.3, z=3.0, proj=px):
    k = np.zeros((17, 3)); k[:, 2] = 0.01
    k[[L_EAR, R_EAR], :2], k[[L_EAR, R_EAR], 2] = proj([x, head_y, z]), 0.9
    if feet:
        k[[L_ANKLE, R_ANKLE], :2], k[[L_ANKLE, R_ANKLE], 2] = proj([x, ANKLE_H, z]), 0.9
    return k


def test_feet_visible_places_at_ankles_and_measures_head():
    p = place_person(person_kpts(feet=True), CAL, head_h=None)
    assert np.allclose(p.pos, [0.3, 0.0, 3.0], atol=0.01)
    assert p.sample == pytest.approx(1.6, abs=0.01) and p.approx is False


def test_hidden_feet_uses_given_head_height():
    p = place_person(person_kpts(feet=False, head_y=1.75), CAL, head_h=1.75)
    assert np.allclose(p.pos, [0.3, 0.0, 3.0], atol=0.01) and p.approx is False and p.sample is None


def test_hidden_feet_without_height_uses_default_and_is_approx():
    p = place_person(person_kpts(feet=False, head_y=1.60), CAL, head_h=None)
    assert np.allclose(p.pos, [0.3, 0.0, 3.0], atol=0.01) and p.approx is True


def test_no_head_no_feet_is_none():
    assert place_person(np.zeros((17, 3)), CAL, head_h=None) is None


def test_head_ray_missing_head_plane_is_none():
    # head pixel below the camera's horizon never reaches a 1.6 m plane in front of the camera
    assert place_person(person_kpts(feet=False, head_y=0.5), CAL, head_h=1.6) is None


def test_match_pose_picks_pose_with_head_inside_mask():
    a, b = person_kpts(feet=True), person_kpts(feet=True, x=-1.0)
    mask = np.zeros((720, 1280), bool); u, v = a[L_EAR, :2].astype(int); mask[v-5:v+5, u-5:u+5] = True
    assert match_pose(mask, [b, a]) is a
    assert match_pose(np.zeros((720, 1280), bool), [a, b]) is None
