import json

import numpy as np

from eagleeye.headcam import FramePose, HeadFrame, quest_pose
from eagleeye.scanstore import ScanStore, keep_frame, load_map, scan_root


def pose(x=0.0, yaw_deg=0.0, seq=1):
    h = np.radians(yaw_deg) / 2
    rvec, tvec = quest_pose((x, 1.5, 0.0), (0.0, np.sin(h), 0.0, np.cos(h)))
    return FramePose(seq, np.eye(3), rvec, tvec)


def test_keep_frame_prunes_small_moves():
    last = pose()
    assert keep_frame(None, last)
    assert not keep_frame(last, pose(x=0.05, yaw_deg=5))
    assert keep_frame(last, pose(x=0.12))
    assert keep_frame(last, pose(yaw_deg=12))


def test_store_writes_and_deletes_images(tmp_path):
    store = ScanStore(tmp_path, "s1")
    p = pose()
    f = HeadFrame(p.seq, p.K, p.rvec, p.tvec, 0.0, np.zeros((4, 4, 3), np.uint8), None)
    store.add_frame(f, b"jpeg")
    store.add_still("cam", np.zeros((4, 4, 3), np.uint8))
    store.save_meta([p], -0.02)
    assert (store.dir / "frames" / "1.jpg").exists() and (store.dir / "stills" / "cam.jpg").exists()
    store.delete_images()
    assert not (store.dir / "frames").exists() and not (store.dir / "stills").exists()
    meta = json.loads((store.dir / "frames.json").read_text())
    assert meta["floor_y"] == -0.02 and meta["frames"][0]["seq"] == 1 and len(meta["frames"][0]["tvec"]) == 3


def test_map_roundtrip_has_no_pickle(tmp_path):
    store = ScanStore(tmp_path, "s1")
    a, b = np.arange(6.0).reshape(2, 3), np.arange(4, dtype=np.int32)
    store.save_map({"a": a, "cam.x.kp": b})
    got = load_map(store.dir)
    assert np.array_equal(got["a"], a) and np.array_equal(got["cam.x.kp"], b)
    with np.load(store.dir / "map.npz", allow_pickle=False) as z:
        assert set(z.files) == {"a", "cam.x.kp"}


def test_scan_root_is_outside_onedrive():
    assert "OneDrive" not in str(scan_root())
