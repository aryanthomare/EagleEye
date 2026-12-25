import json
import re
import threading
from dataclasses import replace
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from scan_scene import CALIB, POINTS, RVEC, FakeMatch, headset_frame, still_for
from test_geometry import CAM_C, camera_center
from test_headcam import quest_meta
from test_placement import SIDEWAYS, TARGET

from eagleeye import steps as steps_mod
from eagleeye.area import Area
from eagleeye.config import load_calib, save_calib
from eagleeye.features import N_STILL
from eagleeye.fix import Fix
from eagleeye.geometry import house_to_unity
from eagleeye.headcam import HeadFrame
from eagleeye.link import ScanToggle, Touch
from eagleeye.scanstore import ScanStore, load_map
from eagleeye.steps import ScanStep


@pytest.fixture
def make_step(tmp_path):
    steps = []

    def make(cameras=("cam",), **kw):
        s = ScanStep("cam", None, cameras, scan_root=tmp_path / "scans", calib_dir=tmp_path / "calib", **kw)
        steps.append(s)
        return s
    yield make
    for s in steps:
        s.close()


def frame(seq, x=0.0, floor=None):
    meta, jpeg = quest_meta(size=(64, 48), floor=floor)
    meta["seq"], meta["pos"] = seq, [x, 1.5, -0.3]
    return meta, jpeg


def scan_dirs(tmp_path):
    root = tmp_path / "scans"
    return sorted(root.iterdir()) if root.exists() else []


def test_rejects_frames_when_not_scanning(make_step):
    assert make_step().submit(*frame(1)) == "not scanning"


def test_toggle_starts_and_finishes(make_step):
    s = make_step()
    s.on_headset(ScanToggle(0.0))
    assert s.scanning is True
    s.on_headset(ScanToggle(0.0))
    assert s.scanning is False
    assert s.join() is True


def test_pruned_frames_not_stored(make_step, tmp_path):
    s = make_step(keep_images=True)
    s.act("scan:start")
    for seq, x in enumerate([0.0, 0.02, 0.04, 0.24]):
        assert s.submit(*frame(seq, x)) is None
    assert s.join()
    s.act("scan:finish")
    assert s.join() and s.status() == "scan finished: 2 frames"
    [d] = scan_dirs(tmp_path)
    assert sorted(p.name for p in (d / "frames").glob("*.jpg")) == ["0.jpg", "3.jpg"]
    assert len(json.loads((d / "frames.json").read_text())["frames"]) == 2


def test_images_deleted_unless_kept(make_step, tmp_path):
    s = make_step()
    s.act("scan:start")
    assert s.submit(*frame(1)) is None
    s.act("scan:finish")
    assert s.join()
    [d] = scan_dirs(tmp_path)
    assert (d / "frames.json").exists() and not (d / "frames").exists()


def test_queue_full_is_busy(make_step, monkeypatch):
    release = threading.Event()
    monkeypatch.setattr(ScanStep, "_process", lambda self, item: release.wait(5))
    s = make_step()
    s.act("scan:start")
    results = [s.submit(*frame(i, i)) for i in range(ScanStep.QUEUE_MAX + 1)]
    assert results[:-1] == [None] * ScanStep.QUEUE_MAX and results[-1] == "busy"
    release.set()


def test_submit_after_close_is_refused(make_step, tmp_path):
    s = make_step()
    s.act("scan:start")
    s.close()
    before = list(tmp_path.rglob("*"))
    assert "closed" in s.submit(*frame(1))
    assert list(tmp_path.rglob("*")) == before


def test_bad_frame_is_refused(make_step):
    s = make_step()
    s.act("scan:start")
    meta, jpeg = frame(1)
    assert s.submit(meta, b"not a jpeg").startswith("bad frame")
    assert s.submit([1], jpeg).startswith("bad frame")


def test_finish_with_no_frames_saves_nothing(make_step, tmp_path):
    s = make_step()
    s.act("scan:start")
    s.act("scan:finish")
    assert s.join()
    assert "no frames" in s.status()
    assert not (tmp_path / "calib").exists() and scan_dirs(tmp_path) == []


def test_double_toggle_is_harmless(make_step, tmp_path):
    s = make_step()
    s.on_headset(ScanToggle(0.0))
    assert s.submit(*frame(1)) is None
    for _ in range(2):
        s.on_headset(ScanToggle(0.0))
    assert s.join()
    s.close()
    assert len([d for d in scan_dirs(tmp_path) if (d / "frames.json").exists()]) == 1


def test_scan_ids_do_not_collide(make_step, tmp_path):
    s = make_step()
    for _ in range(2):
        s.act("scan:start")
        assert s.submit(*frame(1)) is None
        s.act("scan:finish")
        assert s.join()
    assert len([d for d in scan_dirs(tmp_path) if (d / "frames.json").exists()]) == 2


def test_floor_press_overrides_headset_floor(make_step, tmp_path):
    s = make_step()
    s.act("scan:start")
    assert s.submit(*frame(1, floor=-0.02)) is None
    assert s.join()
    assert "floor -0.02" in s.status()
    s.on_headset(Touch(0.0, "floor", np.array([0.0, 0.01, 0.0])))
    assert "floor 0.01" in s.status()
    s.act("scan:finish")
    assert s.join()
    [d] = scan_dirs(tmp_path)
    assert json.loads((d / "frames.json").read_text())["floor_y"] == 0.01


def test_close_mid_scan_removes_photos(make_step, tmp_path):
    s = make_step()
    s.act("scan:start")
    assert s.submit(*frame(1)) is None
    assert s.join()
    [d] = scan_dirs(tmp_path)
    assert (d / "frames" / "1.jpg").exists()
    s.close()
    assert not (d / "frames").exists()


def test_close_mid_scan_keeps_photos_when_asked(make_step, tmp_path):
    s = make_step(keep_images=True)
    s.act("scan:start")
    assert s.submit(*frame(1)) is None
    assert s.join()
    s.close()
    [d] = scan_dirs(tmp_path)
    assert (d / "frames" / "1.jpg").exists()


def test_images_deleted_even_if_meta_fails(make_step, tmp_path, monkeypatch):
    def boom(self, frames, floor_y):
        raise OSError("disk full")
    monkeypatch.setattr(ScanStore, "save_meta", boom)
    s = make_step()
    s.act("scan:start")
    assert s.submit(*frame(1)) is None
    s.act("scan:finish")
    assert s.join() and "failed" in s.status()
    [d] = scan_dirs(tmp_path)
    assert not (d / "frames").exists()


def test_floor_press_in_the_air_is_ignored(make_step):
    s = make_step()
    s.act("scan:start")
    assert s.submit(*frame(1, floor=-0.02)) is None
    assert s.join()
    s.on_headset(Touch(0.0, "floor", np.array([0.0, 0.5, 0.0])))
    assert "floor -0.02" in s.status() and "floor press ignored" in s.status()


# --- full pipeline on the synthetic room (scan_scene) ---

WYZE_IMAGE = np.zeros((720, 1280, 3), np.uint8)
AWAY = CAM_C - [0, 0, 2.0]  # behind the Wyze camera: these frames match nothing


class SceneMatcher:
    """extract() hands out the synthetic features: the Wyze still for N_STILL, else the frame's (by image)."""

    def __init__(self):
        self.frames, self.match = {}, FakeMatch()

    def extract(self, image, n, mask=None):
        return still_for().feats if n == N_STILL else self.frames[id(image)]


@pytest.fixture
def scene(monkeypatch):
    """Frames go through submit() as {"seq": n}; parse_frame is swapped for the prepared synthetic HeadFrame."""
    m, frames, rng = SceneMatcher(), {}, np.random.default_rng(1)

    def add(centres, look_at, floor=-0.01, anchor=Fix()):  # anchor: takes true poses to what the headset reports
        for c in centres:
            pose, feats = headset_frame(len(frames), c, look_at, 0.5, rng)
            pose = anchor.frame(pose)
            image = np.zeros((960, 1280, 3), np.uint8)
            frames[pose.seq] = HeadFrame(pose.seq, pose.K, pose.rvec, pose.tvec, float(pose.seq), image, floor)
            m.frames[id(image)] = feats
        return list(frames)

    monkeypatch.setattr(steps_mod, "parse_frame", lambda meta, jpeg: frames[meta["seq"]])
    add.matcher = m
    return add


def run_scan(s, seqs, still=WYZE_IMAGE):
    s.act("scan:start")
    s.on_frame(still, 0.0)
    for seq in seqs:
        assert s.submit({"seq": seq}, b"jpeg") is None and s.join()
    s.act("scan:finish")
    assert s.join(30)


def write_calib(tmp_path, name="cam"):
    return save_calib(replace(CALIB, name=name), tmp_path / "calib").read_text()


def test_scan_places_camera_and_backs_up_calib(make_step, scene, tmp_path):
    old = write_calib(tmp_path)
    s = make_step(matcher=lambda: scene.matcher)
    run_scan(s, scene(SIDEWAYS, TARGET))
    assert "cam placed (" in s.status()
    c = load_calib("cam", tmp_path / "calib")
    [d] = scan_dirs(tmp_path)
    assert np.linalg.norm(camera_center(c.rvec, c.tvec) - CAM_C) < 0.03
    assert c.floor_y == -0.01 and c.scan_id == d.name and c.pose_reproj_px < 2
    assert np.allclose(c.K, CALIB.K) and np.allclose(c.D, CALIB.D)
    [bak] = (tmp_path / "calib").glob("cam.*.bak.json")
    assert bak.read_text() == old


def test_failed_gate_keeps_calib(make_step, scene, tmp_path):
    old = write_calib(tmp_path)
    s = make_step(matcher=lambda: scene.matcher)
    run_scan(s, scene(SIDEWAYS, AWAY))
    assert "cam: not placed: no headset frame looks" in s.status()
    assert (tmp_path / "calib" / "cam.json").read_text() == old
    assert not list((tmp_path / "calib").glob("*.bak.json"))


def test_images_deleted_and_map_has_no_pixels(make_step, scene, tmp_path):
    write_calib(tmp_path)
    s = make_step(matcher=lambda: scene.matcher)
    run_scan(s, scene(SIDEWAYS, TARGET))
    [d] = scan_dirs(tmp_path)
    assert not (d / "frames").exists() and not (d / "stills").exists()
    m = load_map(d)
    fixed = {"scan_id", "floor_y", "frame_seq", "frame_K", "frame_size", "frame_rvec", "frame_tvec",
             "points_xyz", "points_rgb", "points_desc", "points_nobs"}
    pattern = re.compile(r"cam\.cam\.(kp_u|kp_raw|desc|size|Knew|frames)|match\.cam\.\d+\.(kp|desc)")
    assert fixed <= set(m) and all(pattern.fullmatch(k) for k in set(m) - fixed)
    assert str(m["scan_id"]) == d.name and len(m["frame_seq"]) == 8 and len(m["points_xyz"]) > 0
    assert m["cam.cam.desc"].dtype == np.float16 and list(m["cam.cam.frames"]) == list(range(8))
    assert len(m["match.cam.3.kp"]) == len(m["match.cam.3.desc"]) > 0
    assert not any(v.dtype == np.uint8 and v.ndim == 3 for v in m.values())  # no images


def test_keep_images_keeps_every_kept_frame(make_step, scene, tmp_path):
    write_calib(tmp_path)
    s = make_step(matcher=lambda: scene.matcher, keep_images=True)
    scene(SIDEWAYS, TARGET)
    run_scan(s, scene([CAM_C + [x, 0.5, 0.5] for x in (-0.3, 0.3)], AWAY))  # the last two match no camera
    [d] = scan_dirs(tmp_path)
    assert sorted(int(p.stem) for p in (d / "frames").glob("*.jpg")) == list(range(10))
    assert (d / "stills" / "cam.jpg").exists()


def test_close_during_finish_waits_for_the_saved_placement(make_step, scene, tmp_path, monkeypatch):
    write_calib(tmp_path)
    s = make_step(matcher=lambda: scene.matcher)
    entered, release, order = threading.Event(), threading.Event(), []
    real_save = steps_mod.save_placement

    def slow_save(*a, **k):
        entered.set()
        release.wait(10)
        real_save(*a, **k)
        order.append("saved")
    monkeypatch.setattr(steps_mod, "save_placement", slow_save)
    s.act("scan:start")
    s.on_frame(WYZE_IMAGE, 0.0)
    for seq in scene(SIDEWAYS, TARGET):
        assert s.submit({"seq": seq}, b"jpeg") is None and s.join()
    s.act("scan:finish")
    assert entered.wait(10)
    closer = threading.Thread(target=lambda: (s.close(), order.append("closed")))
    closer.start()
    closer.join(0.3)
    assert closer.is_alive() and order == []  # close() is waiting for the finish
    release.set()
    closer.join(10)
    assert order == ["saved", "closed"]
    assert load_calib("cam", tmp_path / "calib").scan_id == scan_dirs(tmp_path)[0].name


def test_close_while_last_frame_is_processed_still_finishes(make_step, scene, tmp_path):
    write_calib(tmp_path)
    entered, release, m = threading.Event(), threading.Event(), scene.matcher
    extract = m.extract

    def slow_extract(image, n, mask=None):
        if n != N_STILL:
            entered.set()
            release.wait(10)
        return extract(image, n, mask)
    m.extract = slow_extract
    s = make_step(matcher=lambda: m)
    seqs = scene(SIDEWAYS, TARGET)
    s.act("scan:start")
    s.on_frame(WYZE_IMAGE, 0.0)
    assert s.submit({"seq": seqs[0]}, b"jpeg") is None and entered.wait(10)
    s.act("scan:finish")  # the worker is still busy with the frame
    closer = threading.Thread(target=s.close)
    closer.start()
    closer.join(0.3)
    assert closer.is_alive()
    release.set()
    closer.join(10)
    assert not closer.is_alive() and s.status().startswith("scan finished: 1 frames")
    assert (scan_dirs(tmp_path)[0] / "frames.json").exists()


def test_new_camera_without_a_still_is_listed(make_step, scene, tmp_path):
    write_calib(tmp_path)
    s = make_step(cameras=["cam", "other"], matcher=lambda: scene.matcher, grab_still=lambda name: None)
    run_scan(s, scene(SIDEWAYS, TARGET))
    assert "other: no still from the camera" in s.status() and "cam placed (" in s.status()
    assert not (tmp_path / "calib" / "other.json").exists()


def test_selected_camera_never_grabbed(make_step, scene, tmp_path):
    write_calib(tmp_path)
    write_calib(tmp_path, "other")
    grabbed = []
    s = make_step(cameras=["cam", "other"], matcher=lambda: scene.matcher,
                  grab_still=lambda name: grabbed.append(name) or WYZE_IMAGE)
    run_scan(s, scene(SIDEWAYS, TARGET))
    assert grabbed == ["other"]
    assert "cam placed (" in s.status() and "other placed (" in s.status()


def test_still_size_mismatch_refused(make_step, scene, tmp_path):
    old = write_calib(tmp_path)
    s = make_step(matcher=lambda: scene.matcher)
    run_scan(s, scene(SIDEWAYS, TARGET), still=np.zeros((360, 640, 3), np.uint8))
    assert "cam: still is 640x360, lens calibration is for 1280x720" in s.status()
    assert (tmp_path / "calib" / "cam.json").read_text() == old


def test_no_floor_not_saved(make_step, scene, tmp_path):
    old = write_calib(tmp_path)
    s = make_step(matcher=lambda: scene.matcher)
    run_scan(s, scene(SIDEWAYS, TARGET, floor=None))
    assert "cam: not placed: press A on the floor" in s.status()
    assert (tmp_path / "calib" / "cam.json").read_text() == old


def test_setup_error_shown_after_finish(make_step):
    def boom():
        raise ImportError("no kornia")
    s = make_step(matcher=boom)
    s.act("scan:start")
    assert s.submit(*frame(1)) is None
    s.act("scan:finish")
    assert s.join()
    assert s.status().startswith("scan finished: 1 frames") and "no kornia" in s.status()


def test_close_during_grab_still_never_uses_the_still(make_step, scene, tmp_path):
    write_calib(tmp_path, "other")
    entered, release, calls = threading.Event(), threading.Event(), []

    def slow_grab(name):
        entered.set()
        release.wait(5)
        return WYZE_IMAGE

    m = scene.matcher
    m.extract = lambda *a, **k: calls.append(a) or SceneMatcher.extract(m, *a, **k)
    s = make_step(cameras=["other"], matcher=lambda: m, grab_still=slow_grab)
    s.act("scan:start")
    assert entered.wait(5)
    s.close()
    release.set()
    s._worker.join(5)
    assert not s._worker.is_alive() and calls == []


def test_corrupt_calib_reported_per_camera(make_step, scene, tmp_path):
    write_calib(tmp_path)
    (tmp_path / "calib" / "other.json").write_text("{not json")
    s = make_step(cameras=["cam", "other"], matcher=lambda: scene.matcher, grab_still=lambda name: None)
    run_scan(s, scene(SIDEWAYS, TARGET))
    assert "other: lens calibration unreadable: " in s.status() and "cam placed (" in s.status()


def test_still_feature_failure_is_setup_failed(make_step, scene, tmp_path):
    write_calib(tmp_path)
    m = scene.matcher

    def extract(image, n, mask=None):
        if n == N_STILL:
            raise RuntimeError("CUDA out of memory")
        return SceneMatcher.extract(m, image, n, mask)
    m.extract = extract
    s = make_step(matcher=lambda: m)
    run_scan(s, scene(SIDEWAYS, TARGET))
    assert "cam: setup failed: RuntimeError('CUDA out of memory')" in s.status()


def test_best_frames_exist_before_any_scan(make_step):
    assert make_step()._best == {}


# --- scan view data (read from HTTP threads) ---
def scanned(make_step, scene, tmp_path, finish=True):
    write_calib(tmp_path)
    s = make_step(matcher=lambda: scene.matcher)
    seqs = scene(SIDEWAYS, TARGET)
    if finish:
        run_scan(s, seqs)
    else:
        s.act("scan:start")
        s.on_frame(WYZE_IMAGE, 0.0)
        for seq in seqs:
            assert s.submit({"seq": seq}, b"jpeg") is None and s.join()
    return s


def test_scan_state_shape(make_step, scene, tmp_path):
    s = scanned(make_step, scene, tmp_path)
    st = s.scan_state()
    assert {"scanning", "scan_id", "frames", "floor_y", "path", "arrows", "points", "cameras"} <= set(st)
    assert st["scanning"] is False and st["frames"] == 8 and len(st["path"]) == 8 and len(st["arrows"][0]) == 6
    assert st["floor_y"] == -0.01 and st["points"] > 0
    [cam] = st["cameras"]
    assert cam["name"] == "cam" and cam["state"] == "placed" and cam["frames_matched"] == 8
    assert len(cam["cells"]) == 16 and cam["inliers"] >= 30 and cam["reproj_px"] < 2 and cam["color"].startswith("#")
    assert len(cam["cone"]) == 5 and np.linalg.norm(np.array(cam["cone"][0]) - CAM_C) < 0.03
    assert len(cam["solve_points"]) == 3 * cam["inliers"]
    json.dumps(st)  # the panel sends it as is


def test_scan_state_midscan_and_unplaced_cameras(make_step, scene, tmp_path):
    write_calib(tmp_path)
    s = make_step(cameras=["cam", "other"], matcher=lambda: scene.matcher, grab_still=lambda name: None)
    assert [c["state"] for c in s.scan_state()["cameras"]] == ["waiting for still"] * 2  # nothing started yet
    seqs = scene(SIDEWAYS, TARGET)
    s.act("scan:start")
    s.on_frame(WYZE_IMAGE, 0.0)
    for seq in seqs[:4]:
        assert s.submit({"seq": seq}, b"jpeg") is None and s.join()
    st = s.scan_state()
    cam, other = st["cameras"]
    assert st["scanning"] is True and cam["state"] in ("matching", "ready") and cam["frames_matched"] == 4
    assert other["state"] == "not placed" and "no still" in other["hint"] and other["cone"] is None and other["color"] != cam["color"]


def test_points_since_pages(make_step, scene, tmp_path, monkeypatch):
    monkeypatch.setattr(steps_mod, "POINTS_PER_CALL", 100)
    s = scanned(make_step, scene, tmp_path)
    total, n, got = s.scan_state()["points"], 0, []
    while True:
        page = s.points_since(n)
        assert page["start"] == n and len(page["xyz"]) == len(page["rgb"])
        if not page["xyz"]:
            break
        got.append(page)
        n += len(page["xyz"]) // 3
    assert n == total > 100 and all(len(p["xyz"]) == 300 for p in got[:-1])
    assert s.points_since(total) == {"start": total, "xyz": [], "rgb": []}


def test_still_and_best_images(make_step, scene, tmp_path):
    s = scanned(make_step, scene, tmp_path)
    assert s.best_jpeg("cam") == b"jpeg" and s.best_jpeg("nope") is None and s.still_jpeg("nope") is None
    img = cv2.imdecode(np.frombuffer(s.still_jpeg("cam"), np.uint8), cv2.IMREAD_COLOR)
    assert img.shape[1] <= 960 and img.shape[1] * 720 == img.shape[0] * 1280
    b, g, r = (img[..., i].astype(int) for i in range(3))
    assert ((g > 150) & (r < 90) & (b < 90)).any()  # solve inliers are green
    assert (img.sum(2) > 0).mean() > 0.05  # covered cells are tinted


def test_scan_data_before_any_scan(make_step):
    s = make_step()
    assert s.still_jpeg("cam") is None and s.points_since(0)["xyz"] == [] and s.scan_state()["points"] == 0


def test_publish_skips_inliers_that_are_no_longer_located(make_step, scene, tmp_path):
    s = scanned(make_step, scene, tmp_path, finish=False)  # last solve done, scan still running
    p = s._places["cam"]
    before = s.scan_state()["cameras"][0]["inliers"]
    assert p.result is not None and before > 0
    del p.located[int(p.result.inliers[0])]  # a later frame failed to re-triangulate this point
    s._publish()
    cam = s.scan_state()["cameras"][0]
    assert cam["inliers"] == before - 1 and len(cam["solve_points"]) == 3 * (before - 1)
    assert s.still_jpeg("cam") is not None


# --- the walkthrough goes into the area, with a floor that makes sense ---
OFF = Fix(np.radians(-5), np.array([-0.25, 0.0, 0.165]))  # what a shifted anchor does to the poses the headset reports


@pytest.fixture
def area_step(make_step, scene, tmp_path):
    write_calib(tmp_path)
    return lambda **kw: make_step(matcher=lambda: scene.matcher, area_root=tmp_path / "areas", **kw)


def saved_pose(tmp_path):
    c = load_calib("cam", tmp_path / "calib")
    return camera_center(c.rvec, c.tvec), cv2.Rodrigues(c.rvec)[0], c.floor_y


def test_scan_is_stored_in_the_area(area_step, scene, tmp_path):
    s = area_step()
    run_scan(s, scene(SIDEWAYS, TARGET))
    assert "cam placed (" in s.status()
    a, c = Area.current(tmp_path / "areas"), load_calib("cam", tmp_path / "calib")
    assert len(a.frames()) == 8 and a.floor_y == c.floor_y == -0.01
    ref = a.reference("cam")
    np.testing.assert_allclose(np.r_[ref.rvec, ref.tvec], np.r_[c.rvec.ravel(), c.tvec.ravel()])
    has = np.isfinite(ref.xyz).all(1)
    ids = ref.still.feats.desc[has, 0].astype(int)
    assert has.sum() >= 30 and np.median(np.linalg.norm(ref.xyz[has] - POINTS[ids], axis=1)) < 0.03


def test_second_scan_with_shifted_anchor_saves_the_same_camera_pose(area_step, scene, tmp_path):
    s, n = area_step(), len(SIDEWAYS)
    run_scan(s, scene(SIDEWAYS, TARGET))
    first = saved_pose(tmp_path)
    run_scan(s, scene([c + [0, 0.02, 0.05] for c in SIDEWAYS], TARGET, anchor=OFF)[n:])
    assert "cam placed (" in s.status()
    c, R, floor = saved_pose(tmp_path)
    assert np.linalg.norm(c - first[0]) < 0.02 and floor == first[2]
    assert np.degrees(np.linalg.norm(cv2.Rodrigues(R @ first[1].T)[0])) < 0.3
    assert len(Area.current(tmp_path / "areas").frames()) == 2 * n


def test_short_scan_elsewhere_does_not_replace_the_area(area_step, scene, tmp_path):
    s, n = area_step(), len(SIDEWAYS)
    run_scan(s, scene(SIDEWAYS, TARGET))
    before = (tmp_path / "calib" / "cam.json").read_text()
    run_scan(s, scene(SIDEWAYS, AWAY)[n:])
    assert "not added to the map" in s.status()
    assert len(Area.current(tmp_path / "areas").frames()) == n
    assert (tmp_path / "calib" / "cam.json").read_text() == before


def test_scan_frames_use_the_links_fix(area_step, scene, tmp_path):
    s = area_step()
    s.link = SimpleNamespace(fix=Fix(np.radians(5), np.array([0.25, 0.02, 0.165])))
    seqs = scene(SIDEWAYS, TARGET)
    run_scan(s, seqs)
    a = Area.current(tmp_path / "areas")
    np.testing.assert_allclose(a.frames()[0][0].center, s.link.fix.point(SIDEWAYS[0]), atol=1e-6)
    assert abs(a.floor_y - 0.01) < 1e-9


def test_wrong_headset_floor_asks_for_a(area_step, scene, tmp_path):
    old = (tmp_path / "calib" / "cam.json").read_text()
    s = area_step()
    run_scan(s, scene(SIDEWAYS, TARGET, floor=-0.8))
    assert "cam: not placed: open Live and press A on the floor" in s.status()
    assert (tmp_path / "calib" / "cam.json").read_text() == old


def test_a_press_wins_over_a_wrong_headset_floor(area_step, scene, tmp_path):
    s = area_step()
    s.act("scan:start")
    s.on_frame(WYZE_IMAGE, 0.0)
    for seq in scene(SIDEWAYS, TARGET, floor=-0.8):
        assert s.submit({"seq": seq}, b"jpeg") is None and s.join()
    assert "floor ? (press A on the floor)" in s.status()
    s.on_headset(Touch(0.0, "floor", np.array([0.0, 1.2, 0.0])))
    assert "floor press ignored (0.5 m below your head)" in s.status()
    s.on_headset(Touch(0.0, "floor", np.array([0.0, 0.01, 0.0])))
    s.act("scan:finish")
    assert s.join(30) and "cam placed (" in s.status()
    assert load_calib("cam", tmp_path / "calib").floor_y == Area.current(tmp_path / "areas").floor_y == 0.01


def test_area_that_cannot_be_written_still_places_the_camera(area_step, scene, tmp_path):
    (tmp_path / "areas").write_text("a file is in the way")
    s = area_step()
    run_scan(s, scene(SIDEWAYS, TARGET))
    assert "cam placed (" in s.status() and "map not saved" in s.status()


def test_second_scan_corrects_the_headset_too(area_step, scene, tmp_path):
    s, n = area_step(), len(SIDEWAYS)
    s.link = SimpleNamespace(fix=Fix())
    run_scan(s, scene(SIDEWAYS, TARGET))
    assert s.link.fix.gap(Fix(), np.zeros(3)) == (0, 0)
    first = Fix(0.02, np.array([0.05, 0.0, 0.03]))  # the fix in use during the second scan
    s.link.fix = first
    run_scan(s, scene([c + [0, 0.02, 0.05] for c in SIDEWAYS], TARGET, anchor=OFF)[n:])
    box = np.array([0.5, 0.0, 2.0])  # where a box belongs in the room, and where the headset would draw it
    assert np.linalg.norm(s.link.fix.back(box) - OFF.point(box)) < 0.03


def test_scan_elsewhere_says_the_old_map_is_not_used(area_step, scene, tmp_path, monkeypatch):
    s, n = area_step(), len(SIDEWAYS)
    run_scan(s, scene(SIDEWAYS, TARGET))
    monkeypatch.setattr("eagleeye.area.NEW_AREA_PHOTOS", 1)
    run_scan(s, scene(SIDEWAYS, AWAY)[n:])
    assert "new map started" in s.status()


class Sent(SimpleNamespace):
    """A link that remembers what was sent."""

    def send(self, msg):
        self.sent.append(msg)


@pytest.fixture
def new_camera(make_step, scene, tmp_path, monkeypatch):
    """A scan step for a camera that has no calibration file. Its still shows the true fisheye pixels, whatever lens
    is assumed when it is prepared."""
    monkeypatch.setattr(steps_mod, "prepare_still", lambda cam, image, calib, m: replace(still_for(), camera=cam))

    def make(**kw):
        s = make_step(matcher=lambda: scene.matcher, area_root=tmp_path / "areas", **kw)
        s.link = Sent(fix=Fix(), sent=[])
        return s
    return make


def scan_with_touch(s, seqs, *touches, still=WYZE_IMAGE):
    s.act("scan:start")
    s.on_frame(still, 0.0)
    for seq in seqs:
        assert s.submit({"seq": seq}, b"jpeg") is None and s.join()
    for t in touches:
        s.on_headset(Touch(0.0, "truth", np.asarray(t, float)))
    s.act("scan:finish")
    assert s.join(30)


def test_new_camera_is_calibrated_by_the_scan(new_camera, scene, tmp_path):
    s, touch = new_camera(), CAM_C + [0.006, 0, 0.008]
    scan_with_touch(s, scene(SIDEWAYS, TARGET), touch)
    assert "cam placed (" in s.status() and "lens from this walk" in s.status()
    c = load_calib("cam", tmp_path / "calib")
    assert abs(c.K[0, 0] / 600 - 1) < 0.015 and c.lens_from == "walk" and c.floor_y == -0.01
    np.testing.assert_allclose(camera_center(c.rvec, c.tvec), touch, atol=1e-6)
    assert not list((tmp_path / "calib").glob("*.bak.json"))
    ref = Area.current(tmp_path / "areas").reference("cam")
    np.testing.assert_allclose(ref.rvec, c.rvec.ravel())
    assert np.isfinite(ref.xyz).all(1).sum() >= 30 and [m["type"] for m in s.link.sent] == ["captured"]
    assert s.scan_state()["cameras"][0]["cone"] is not None


def test_status_asks_for_a_touch_until_there_is_one(new_camera, scene):
    s, seqs = new_camera(), scene(SIDEWAYS, TARGET)
    s.act("scan:start")
    s.on_frame(WYZE_IMAGE, 0.0)
    for seq in seqs[:-1]:
        assert s.submit({"seq": seq}, b"jpeg") is None and s.join()
    assert "cam: touch its lens and press B" in s.status()
    s.on_headset(Touch(0.0, "truth", CAM_C))
    assert "lens touched: 1" in s.status()
    assert s.submit({"seq": seqs[-1]}, b"jpeg") is None and s.join()
    assert "touch its lens" not in s.status()


def test_new_camera_without_a_touch_is_placed_when_steady(new_camera, scene, tmp_path):
    s = new_camera()
    scan_with_touch(s, scene(SIDEWAYS, TARGET))
    c = load_calib("cam", tmp_path / "calib")
    assert "lens from this walk" in s.status() and abs(c.K[0, 0] / 600 - 1) < 0.015
    assert np.linalg.norm(camera_center(c.rvec, c.tvec) - CAM_C) < 0.03


def test_unsteady_new_camera_asks_for_a_touch(new_camera, scene, tmp_path, monkeypatch):
    monkeypatch.setattr("eagleeye.lensfit.STEADY_F", -1.0)
    s = new_camera()
    scan_with_touch(s, scene(SIDEWAYS, TARGET))
    assert "cam: not placed: touch its lens and press B" in s.status()
    assert not (tmp_path / "calib" / "cam.json").exists()


def test_touch_solves_a_camera_that_seemed_to_be_elsewhere(new_camera, scene, tmp_path, monkeypatch):
    real = steps_mod.fit_placement

    def weak(p):
        calib, r = real(p)
        return calib, replace(r, tvec=r.tvec + [0, 0, 2.0], ok=False)
    monkeypatch.setattr(steps_mod, "fit_placement", weak)
    s = new_camera()
    scan_with_touch(s, scene(SIDEWAYS, TARGET), CAM_C)
    assert "lens from this walk" in s.status() and "B press" not in s.status()
    c = load_calib("cam", tmp_path / "calib")
    assert np.linalg.norm(camera_center(c.rvec, c.tvec) - CAM_C) < 0.02


def test_unused_touch_asks_for_more_than_another_touch(new_camera, scene, tmp_path, monkeypatch):
    monkeypatch.setattr("eagleeye.lensfit.STEADY_F", -1.0)
    s = new_camera()
    scan_with_touch(s, scene(SIDEWAYS, TARGET), CAM_C)
    assert "cam: not placed: look from more places at what it sees and touch its lens again" in s.status()
    assert not (tmp_path / "calib" / "cam.json").exists()


def test_prompt_counts_cameras_not_presses(new_camera, scene):
    s = new_camera(cameras=["cam", "other", "off"], grab_still=lambda name: WYZE_IMAGE if name == "other" else None)
    s.act("scan:start")
    s.on_frame(WYZE_IMAGE, 0.0)
    seqs = scene(SIDEWAYS, TARGET)

    def frame(seq):
        assert s.submit({"seq": seq}, b"jpeg") is None and s.join()
        return s._msgs["cam"]
    for seq in seqs[:-3]:
        frame(seq)
    assert frame(seqs[-3]) == "touch its lens and press B (0 of 2 done)"
    s.on_headset(Touch(0.0, "truth", CAM_C))
    s.on_headset(Touch(0.0, "truth", CAM_C + [0.02, 0, 0]))  # the same camera again
    assert frame(seqs[-2]) == "touch its lens and press B (1 of 2 done)"
    s.on_headset(Touch(0.0, "truth", CAM_C + [2.0, 0, 0]))
    assert frame(seqs[-1]) == "seen well: finish the scan"  # the third camera gave no picture, so it can't be solved


def test_picture_that_came_too_late_says_what_to_do(new_camera, scene, monkeypatch):
    monkeypatch.setattr(ScanStep, "LATE_WAIT_S", 0.05)
    go = threading.Event()
    s = new_camera(cameras=["cam", "other"], grab_still=lambda name: go.wait(20) and None)
    scan_with_touch(s, scene(SIDEWAYS, TARGET), CAM_C)
    go.set()
    assert "other: its picture came too late: scan again" in s.status()


def test_weak_walk_and_a_touch_beside_it_keep_the_working_lens(new_camera, scene, tmp_path, long_lens, monkeypatch):
    monkeypatch.setattr("eagleeye.placement.STABLE_M", 1e-9)  # only a position held by a touch is this steady
    s = new_camera()
    scan_with_touch(s, scene(SIDEWAYS, TARGET), CAM_C + [0.3, 0, 0])
    assert "a B press was near no camera" in s.status()
    assert (tmp_path / "calib" / "cam.json").read_text() == long_lens


def test_new_camera_seen_too_little_gets_no_file(new_camera, scene, tmp_path):
    s = new_camera()
    scan_with_touch(s, scene(SIDEWAYS, AWAY), CAM_C)
    assert "cam: not placed: no headset frame looks the way" in s.status()
    assert not (tmp_path / "calib" / "cam.json").exists()


def test_second_start_is_tried_when_few_points_match(new_camera, scene, tmp_path, monkeypatch):
    def prepare(cam, image, calib, m):
        st = replace(still_for(), camera=cam)
        if calib.K[0, 0] < 0.6 * 1280:  # the first generic lens: nothing recognisable
            st.feats.desc[:] += 9000
        return st
    monkeypatch.setattr(steps_mod, "prepare_still", prepare)
    s = new_camera()
    scan_with_touch(s, scene(SIDEWAYS, TARGET), CAM_C)
    assert "lens from this walk" in s.status()
    assert abs(load_calib("cam", tmp_path / "calib").K[0, 0] / 600 - 1) < 0.015


def test_new_camera_without_a_floor_keeps_its_lens(new_camera, scene, tmp_path):
    s = new_camera()
    scan_with_touch(s, scene(SIDEWAYS, TARGET, floor=-0.8), CAM_C)
    assert "cam: not placed: open Live and press A on the floor" in s.status()
    c = load_calib("cam", tmp_path / "calib")
    assert c.rvec is None and c.lens_from == "walk" and abs(c.K[0, 0] / 600 - 1) < 0.015


def test_touch_and_walk_share_the_scans_frame(new_camera, scene, tmp_path):
    s, n = new_camera(), len(SIDEWAYS)
    scan_with_touch(s, scene(SIDEWAYS, TARGET), CAM_C)
    (tmp_path / "calib" / "cam.json").unlink()
    s.link.fix = Fix()
    scan_with_touch(s, scene([c + [0, 0.02, 0.05] for c in SIDEWAYS], TARGET, anchor=OFF)[n:], OFF.point(CAM_C))
    c = load_calib("cam", tmp_path / "calib")
    assert "lens from this walk" in s.status() and np.linalg.norm(camera_center(c.rvec, c.tvec) - CAM_C) < 0.02


def test_slow_camera_does_not_hold_up_the_scan(new_camera, scene, tmp_path):
    write_calib(tmp_path)
    go = threading.Event()

    def grab(name):
        go.wait(20)
        return WYZE_IMAGE
    s, seqs = new_camera(cameras=["cam", "other"], grab_still=grab), scene(SIDEWAYS, TARGET)
    s.act("scan:start")
    s.on_frame(WYZE_IMAGE, 0.0)
    for seq in seqs[:-1]:
        assert s.submit({"seq": seq}, b"jpeg") is None and s.join()
    assert "other: waiting for still" in s.status() and "cam: ready" in s.status()
    go.set()
    s.act("scan:finish")
    assert s.join(30) and "other placed (" in s.status()  # from the frames that came before its still
    assert load_calib("other", tmp_path / "calib").lens_from == "walk"


def test_failure_in_the_lens_solve_still_places_the_others(new_camera, scene, tmp_path, monkeypatch):
    write_calib(tmp_path)

    def broken(*a, **k):
        raise RuntimeError("CUDA out of memory")
    monkeypatch.setattr(steps_mod, "fit_placement", broken)
    s = new_camera(cameras=["cam", "other"], grab_still=lambda name: WYZE_IMAGE)
    scan_with_touch(s, scene(SIDEWAYS, TARGET))
    assert "lenses not solved" in s.status() and "cam placed (" in s.status() and "other: not placed" in s.status()
    assert not (tmp_path / "calib" / "other.json").exists()


LONG_K = CALIB.K * [[1.03, 1, 1], [1, 1.03, 1], [1, 1, 1]]  # 3 % too long, as the real board calibration is


@pytest.fixture
def long_lens(tmp_path):
    """The camera's saved calibration has a slightly wrong lens; returns the file's text."""
    return save_calib(replace(CALIB, K=LONG_K, latency_s=0.4), tmp_path / "calib").read_text()


def test_touch_replaces_a_wrong_lens(new_camera, scene, tmp_path, long_lens):
    s = new_camera()
    scan_with_touch(s, scene(SIDEWAYS, TARGET), CAM_C)
    assert "cam placed (" in s.status() and "lens from this walk" in s.status()
    c = load_calib("cam", tmp_path / "calib")
    assert abs(c.K[0, 0] / 600 - 1) < 0.01 and c.lens_from == "walk" and c.latency_s == 0.4
    assert np.linalg.norm(camera_center(c.rvec, c.tvec) - CAM_C) < 0.02
    [bak] = (tmp_path / "calib").glob("cam.*.bak.json")
    assert bak.read_text() == long_lens


@pytest.mark.parametrize("touches, says", [([], None), ([CAM_C + [1.0, 0, 0]], "a B press was near no camera"),
                                           ([CAM_C + [0.3, 0, 0]], "a B press was near no camera")])
def test_lens_stays_without_a_touch_on_it(new_camera, scene, tmp_path, long_lens, touches, says):
    s = new_camera()
    scan_with_touch(s, scene(SIDEWAYS, TARGET), *touches)
    c, r = load_calib("cam", tmp_path / "calib"), s._places["cam"].finish()
    assert "cam placed (" in s.status() and "lens from this walk" not in s.status()
    assert (says in s.status()) if says else "B press" not in s.status()
    np.testing.assert_array_equal(c.K, LONG_K)
    np.testing.assert_array_equal(c.D, CALIB.D)
    np.testing.assert_allclose(np.r_[c.rvec.ravel(), c.tvec.ravel()], np.r_[r.rvec.ravel(), r.tvec.ravel()])
    assert c.lens_from is None


def test_refused_touch_solve_places_with_the_old_lens(new_camera, scene, tmp_path, long_lens, monkeypatch):
    monkeypatch.setattr("eagleeye.lensfit.STEADY_F", -1.0)
    s = new_camera()
    scan_with_touch(s, scene(SIDEWAYS, TARGET), CAM_C)
    assert "cam placed (" in s.status() and "kept its lens" in s.status() and "lens from this walk" not in s.status()
    np.testing.assert_array_equal(load_calib("cam", tmp_path / "calib").K, LONG_K)


def test_only_the_touched_camera_changes(new_camera, scene, tmp_path, long_lens, monkeypatch):
    save_calib(replace(CALIB, name="other", K=LONG_K), tmp_path / "calib")
    R = cv2.Rodrigues(RVEC)[0]
    there = CAM_C + [0.8, 0.1, 0.0]
    stills = {"cam": still_for(), "other": still_for(rvec=RVEC, tvec=-R @ there)}
    monkeypatch.setattr(steps_mod, "prepare_still", lambda cam, *a: replace(stills[cam], camera=cam))
    s = new_camera(cameras=["cam", "other"], grab_still=lambda name: WYZE_IMAGE)
    scan_with_touch(s, scene(SIDEWAYS, TARGET), there)
    cam, other = (load_calib(c, tmp_path / "calib") for c in ("cam", "other"))
    np.testing.assert_array_equal(cam.K, LONG_K)
    assert cam.lens_from is None and other.lens_from == "walk" and abs(other.K[0, 0] / 600 - 1) < 0.015
    assert np.linalg.norm(camera_center(other.rvec, other.tvec) - there) < 0.02


def test_touched_camera_without_a_floor_keeps_its_file(new_camera, scene, tmp_path, long_lens):
    s = new_camera()
    scan_with_touch(s, scene(SIDEWAYS, TARGET, floor=-0.8), CAM_C)
    assert "press A on the floor" in s.status() and (tmp_path / "calib" / "cam.json").read_text() == long_lens


# --- setup guide in the headset ---
def test_guide_follows_a_scan_from_start_to_result(new_camera, scene):
    s, seqs = new_camera(), scene(SIDEWAYS, TARGET)
    assert s.guide()["step"] == 3 and "Press Y" in s.guide()["say"]
    s.act("scan:start")
    s.on_frame(WYZE_IMAGE, 0.0)
    progress = []
    for seq in seqs:
        assert s.submit({"seq": seq}, b"jpeg") is None and s.join()
        progress.append(s.guide()["rows"][0]["p"])
    assert progress[0] < 1 and progress[-1] >= max(progress[:-1]) and s.guide()["step"] == 4
    s.on_headset(Touch(0.0, "truth", CAM_C))
    g = s.guide()
    assert g["step"] == 5 and np.allclose(g["balls"], [house_to_unity(CAM_C)], atol=0.01) and g["cams"] == []
    s.act("scan:finish")
    assert s.join(30)
    g = s.guide()
    assert g["title"] == "DONE" and g["rows"][0]["state"] == "ok" and s.dots() is None
    tip, *corners = np.array(g["cams"][0])
    assert np.allclose(tip, house_to_unity(CAM_C), atol=0.03)
    assert np.allclose(np.linalg.norm(corners - tip, axis=1), 0.3, atol=0.02)


def test_marks_are_where_the_headset_sees_them(new_camera, scene):
    s, shifted = new_camera(), Fix(np.radians(20), np.array([0.5, 0.0, -0.3]))
    s.link.fix = shifted
    s.act("scan:start")
    s.on_frame(WYZE_IMAGE, 0.0)
    s.on_headset(Touch(0.0, "truth", CAM_C))
    s.link.fix = Fix()  # storing the walk changes it; the marks stay where they were
    assert np.allclose(s.guide()["balls"], [house_to_unity(shifted.back(CAM_C))], atol=0.01)


def test_unplaced_camera_says_what_to_fix(new_camera, scene, monkeypatch):
    monkeypatch.setattr("eagleeye.lensfit.STEADY_F", -1.0)
    s = new_camera()
    scan_with_touch(s, scene(SIDEWAYS, TARGET))
    g = s.guide()
    assert g["title"] == "0 OF 1 PLACED" and g["say"].startswith("Scan again: hold the yellow ball")
    monkeypatch.undo()


def test_dots_repeat_until_the_scan_ends(make_step):
    s = make_step()
    assert s.dots() is None
    s.scanning, s._scan_id = True, "x"
    room = np.random.default_rng(0).uniform(-2, 2, (400, 3)) // 0.1 * 0.1 + 0.05
    s._add_dots(np.repeat(room, 2, 0), np.zeros(3))
    n, got = len(s._dots), {}
    assert n == len(np.unique(room.round(2), axis=0))
    for _ in range(-(-n // 100)):
        d = s.dots()
        assert d["type"] == "dots" and d["id"] == "x" and d["n"] == n and len(d["p"]) <= 300
        got |= {d["at"] + i: d["p"][3 * i:3 * i + 3] for i in range(len(d["p"]) // 3)}
    assert sorted(got) == list(range(n)) and s.dots()["at"] == 0
    assert np.abs(np.array(got[0]) / 100 - house_to_unity(room[0])).max() < 0.011
    s._add_dots(np.array([[3.0, 0, 0]] * 2), np.zeros(3))
    assert s.dots()["at"] == n  # new ones first


def test_dots_leave_out_single_and_far_points(make_step):
    s = make_step()
    s._add_dots(np.array([[1.0, 0, 0], [9.0, 0, 0], [9.0, 0, 0]]), np.zeros(3))
    assert len(s._dots) == 0
    s._add_dots(np.array([[1.0, 0, 0]]), np.zeros(3))
    assert len(s._dots) == 1
