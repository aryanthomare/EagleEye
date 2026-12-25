import numpy as np
import pytest

from eagleeye.config import CameraCalib, load_calib, save_calib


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
