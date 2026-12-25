import cv2
import numpy as np
import pytest

from eagleeye.geometry import unity_to_house
from eagleeye.headcam import parse_frame, quest_K, quest_pose


def quest_meta(size=(640, 480), floor=None):
    """Valid wire meta plus the JPEG bytes of a `size` image."""
    img = np.random.default_rng(0).integers(0, 255, (size[1], size[0], 3), dtype=np.uint8)
    jpeg = cv2.imencode(".jpg", img)[1].tobytes()
    meta = {"seq": 7, "t": 1.5, "focal": [500.0, 500.0], "principal": [640.0, 480.0],
            "sensor": [1280, 960], "size": list(size), "pos": [0.1, 1.5, -0.3],
            "rot": [0.0, 0.0, 0.0, 1.0], "floor": floor}
    return meta, jpeg


def proj(rvec, tvec, K, pts):
    return cv2.projectPoints(np.asarray(pts, float), rvec, tvec, K, None)[0].reshape(-1, 2)


def test_quest_K_full_sensor():
    K = quest_K((500, 500), (640, 480), (1280, 960), (1280, 960))
    assert np.allclose(K, [[500, 0, 640], [0, 500, 480], [0, 0, 1]])


def test_quest_K_cropped_and_scaled():
    # sensor 1280x1280 delivered as 640x480: centred crop 1280x960 (y offset 160), then scale 0.5
    K = quest_K((800, 800), (640, 640), (1280, 1280), (640, 480))
    assert np.allclose(K, [[400, 0, 320], [0, 400, 240], [0, 0, 1]])


def test_identity_pose_looks_down_house_minus_z():
    K = quest_K((500, 500), (640, 480), (1280, 960), (1280, 960))
    rvec, tvec = quest_pose((0, 1.5, 0), (0, 0, 0, 1))
    c, up, right = proj(rvec, tvec, K, [(0, 1.5, -2), (0, 2.0, -2), (0.5, 1.5, -2)])
    assert np.allclose(c, (640, 480), atol=1e-6)
    assert up[1] < 480 and right[0] > 640


def test_yaw_90_looks_down_house_plus_x():
    s = np.sin(np.pi / 4)
    rvec, tvec = quest_pose((0, 1.5, 0), (0, s, 0, s))  # +90 deg about Unity y turns +z to +x
    K = quest_K((500, 500), (640, 480), (1280, 960), (1280, 960))
    assert np.allclose(proj(rvec, tvec, K, [(2, 1.5, 0)]), (640, 480), atol=1e-6)


def test_parse_frame_roundtrip():
    meta, jpeg = quest_meta(size=(640, 480), floor=-0.02)
    f = parse_frame(meta, jpeg)
    assert f.image.shape == (480, 640, 3) and f.floor_y == -0.02 and f.seq == meta["seq"]
    assert np.allclose(f.center, unity_to_house(meta["pos"]))
    assert np.allclose(f.forward, (0, 0, -1))


@pytest.mark.parametrize("bad", ["size_mismatch", "nan_pos", "missing_rot", "zero_quat", "not_jpeg",
                                 "seq_inf", "seq_nan", "meta_not_dict"])
def test_parse_frame_rejects(bad):
    meta, jpeg = quest_meta(size=(640, 480), floor=None)
    if bad == "size_mismatch":
        meta["size"] = [320, 240]
    elif bad == "nan_pos":
        meta["pos"][0] = float("nan")
    elif bad == "missing_rot":
        del meta["rot"]
    elif bad == "zero_quat":
        meta["rot"] = [0, 0, 0, 0]
    elif bad == "seq_inf":
        meta["seq"] = float("inf")
    elif bad == "seq_nan":
        meta["seq"] = float("nan")
    elif bad == "meta_not_dict":
        meta = [1, 2, 3]
    else:
        jpeg = b"not a jpeg"
    with pytest.raises(ValueError):
        parse_frame(meta, jpeg)


def test_parse_frame_rejects_empty_body():
    meta, _ = quest_meta()
    with pytest.raises(ValueError):  # cv2.imdecode raises cv2.error on an empty buffer
        parse_frame(meta, b"")


def test_parse_frame_center_and_forward_with_rotation():
    s = np.sin(np.pi / 4)
    meta, jpeg = quest_meta()
    meta["rot"] = [0, s, 0, s]  # yaw +90 deg: looks down house +x
    f = parse_frame(meta, jpeg)
    assert np.allclose(f.center, unity_to_house(meta["pos"]))
    assert np.allclose(f.forward, (1, 0, 0))
    meta["rot"] = [s, 0, 0, s]  # pitch: Unity +x rotation of +90 deg tips +z toward -y (down)
    f = parse_frame(meta, jpeg)
    assert np.allclose(f.center, unity_to_house(meta["pos"]))
    assert np.allclose(f.forward, (0, -1, 0))
