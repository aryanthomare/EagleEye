import numpy as np

from eagleeye.geometry import unity_to_house
from eagleeye.headpose import ANKLE_H, EAR_MID_OFFSET, NOSE_OFFSET, ankle_pair, head_pair, head_pixel, single_person
from eagleeye.link import HeadsetPose

R90 = np.array([[0.0, 0, 1], [0, 1, 0], [-1, 0, 0]])  # some head rotation
POSE = HeadsetPose(t=0.0, pos=np.array([1.0, 1.6, -3.0]), R=R90)


def kpts(**conf):
    """17x3 COCO keypoints at distinct pixels; conf defaults to 0.9 unless overridden by name."""
    k = np.zeros((17, 3))
    k[:, 0] = np.arange(17) * 10 + 100
    k[:, 1] = np.arange(17) * 5 + 50
    k[:, 2] = 0.9
    idx = {"nose": 0, "lear": 3, "rear": 4, "lankle": 15, "rankle": 16}
    for name, c in conf.items():
        k[idx[name], 2] = c
    return k


def test_head_pair_prefers_ears():
    k = kpts()
    px, p3 = head_pair(k, POSE)
    assert np.allclose(px, (k[3, :2] + k[4, :2]) / 2)
    assert np.allclose(p3, POSE.pos + R90 @ unity_to_house(EAR_MID_OFFSET))


def test_head_pair_falls_back_to_nose():
    k = kpts(lear=0.2)
    px, p3 = head_pair(k, POSE)
    assert np.allclose(px, k[0, :2])
    assert np.allclose(p3, POSE.pos + R90 @ unity_to_house(NOSE_OFFSET))


def test_head_pair_none_when_nothing_confident():
    assert head_pair(kpts(nose=0.1, lear=0.1, rear=0.1), POSE) is None
    assert head_pixel(kpts(nose=0.1, lear=0.1, rear=0.1)) is None


def test_ankle_pair_requires_both_ankles():
    assert ankle_pair(kpts(rankle=0.3), POSE, floor_y=-0.2) is None
    k = kpts()
    px, p3 = ankle_pair(k, POSE, floor_y=-0.2)
    assert np.allclose(px, (k[15, :2] + k[16, :2]) / 2)
    assert ANKLE_H == 0.08 and np.allclose(p3, [1.0, -0.12, -3.0])


def test_single_person_rejects_two():
    assert single_person([kpts(), kpts()]) is None
    assert single_person([]) is None
    k = kpts()
    assert single_person([k]) is k
