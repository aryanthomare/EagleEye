import json
import threading

import numpy as np
import pytest

from eagleeye.config import CameraCalib, load_calib, save_calib, save_latency
from eagleeye.placement import Result, save_placement


def test_calib_roundtrip(tmp_path):
    c = CameraCalib(
        name="doorbell", image_size=(1280, 960), K=np.eye(3) * 500, D=np.zeros(4),
        reproj_px=0.3, rvec=np.array([0.1, 0.2, 0.3]), tvec=np.array([1.0, 2.0, 3.0]),
        floor_y=-0.2, pose_reproj_px=2.5, latency_s=0.8,
    )
    save_calib(c, tmp_path)
    got = load_calib("doorbell", tmp_path)
    assert got.name == "doorbell" and got.image_size == (1280, 960)
    for a in ("K", "D", "rvec", "tvec"):
        assert np.allclose(getattr(got, a), getattr(c, a))
    assert (got.reproj_px, got.floor_y, got.pose_reproj_px, got.latency_s) == (0.3, -0.2, 2.5, 0.8)


def test_calib_roundtrip_without_pose(tmp_path):
    c = CameraCalib(name="cam", image_size=(640, 480), K=np.eye(3), D=np.zeros(4), reproj_px=0.4)
    save_calib(c, tmp_path)
    got = load_calib("cam", tmp_path)
    assert got.rvec is None and got.tvec is None and got.floor_y is None


def test_load_calib_missing(tmp_path):
    with pytest.raises(FileNotFoundError, match="doorbell"):
        load_calib("doorbell", tmp_path)


def test_load_cameras_url_or_object(tmp_path):
    from eagleeye.config import CameraSource, load_cameras
    p = tmp_path / "cameras.json"
    p.write_text('{"a": "rtsp://x/a", "doorbell": {"url": "rtsp://127.0.0.1:8554/m", "rotate": "cw"}}')
    cams = load_cameras(p)
    assert cams["a"] == CameraSource("rtsp://x/a", None)
    assert cams["doorbell"] == CameraSource("rtsp://127.0.0.1:8554/m", "cw")


def test_load_cameras_rejects_bad_rotate(tmp_path):
    from eagleeye.config import load_cameras
    p = tmp_path / "cameras.json"
    p.write_text('{"doorbell": {"url": "rtsp://x", "rotate": "sideways"}}')
    with pytest.raises(ValueError, match="doorbell"):
        load_cameras(p)


def placed(tmp_path):
    save_calib(CameraCalib(name="cam", image_size=(640, 480), K=np.eye(3), D=np.zeros(4), reproj_px=0.4,
                           rvec=np.zeros(3), tvec=np.arange(3.0), floor_y=0.1, scan_id="old"), tmp_path)


def test_saving_a_delay_keeps_the_rest(tmp_path):
    placed(tmp_path)
    before = json.loads((tmp_path / "cam.json").read_text())
    save_latency("cam", 0.6, tmp_path)
    assert json.loads((tmp_path / "cam.json").read_text()) == before | {"latency_s": 0.6}


def test_a_place_and_a_delay_saved_at_once_are_both_kept(tmp_path):
    placed(tmp_path)
    errors = []

    def many(save):
        try:
            for i in range(50):
                save(i)
        except Exception as e:
            errors.append(e)
    place = lambda i: save_placement(tmp_path, "cam", Result(np.zeros(3), np.full(3, float(i)), 1.0, None, None, 0.0, True, ""), 0.1, str(i))
    threads = [threading.Thread(target=many, args=(f,)) for f in (place, lambda i: save_latency("cam", i / 100, tmp_path))]
    [t.start() for t in threads]
    [t.join() for t in threads]
    c = load_calib("cam", tmp_path)
    assert not errors and (c.scan_id, c.tvec[0], c.latency_s) == ("49", 49.0, 0.49)
