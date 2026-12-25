import cv2
import numpy as np
from scan_scene import FakeMatch, headset_frame, still_for
from test_geometry import CAM_C, camera_center
from test_placement import SIDEWAYS, TARGET
from test_scan_step import make_step, run_scan, scan_dirs, scene, write_calib  # noqa: F401  (fixtures)

from eagleeye.config import load_calib
from eagleeye.features import N_FRAME, N_STILL
from eagleeye.scan_offline import run
from eagleeye.scanstore import ScanStore


def live_scan(make_step, scene, tmp_path, **kw):
    old = write_calib(tmp_path)
    s = make_step(matcher=lambda: scene.matcher, **kw)
    run_scan(s, scene(SIDEWAYS, TARGET))
    [d] = scan_dirs(tmp_path)
    return d, old, load_calib("cam", tmp_path / "calib")


def test_offline_from_map_matches_live(make_step, scene, tmp_path):
    d, _, live = live_scan(make_step, scene, tmp_path)
    assert not (d / "frames").exists()
    before = sorted((tmp_path / "calib").iterdir()), (tmp_path / "calib" / "cam.json").read_text()
    r = run(d, tmp_path / "calib", matcher=scene.matcher)["cam"]
    assert r.ok, r.hint
    assert (sorted((tmp_path / "calib").iterdir()), (tmp_path / "calib" / "cam.json").read_text()) == before  # save=False
    assert np.linalg.norm(camera_center(r.rvec, r.tvec) - camera_center(live.rvec, live.tvec)) < 0.01


def test_offline_save_writes_calib(make_step, scene, tmp_path):
    d, _, _ = live_scan(make_step, scene, tmp_path)
    for bak in (tmp_path / "calib").glob("*.bak.json"):
        bak.unlink()
    old = write_calib(tmp_path)
    run(d, tmp_path / "calib", matcher=scene.matcher)
    assert (tmp_path / "calib" / "cam.json").read_text() == old
    assert run(d, tmp_path / "calib", save=True, matcher=scene.matcher)["cam"].ok
    c = load_calib("cam", tmp_path / "calib")
    assert np.linalg.norm(camera_center(c.rvec, c.tvec) - CAM_C) < 0.03 and c.scan_id == d.name and c.floor_y == -0.01
    [bak] = (tmp_path / "calib").glob("cam.*.bak.json")
    assert bak.read_text() == old


class ImageMatcher:
    """extract() reads which synthetic frame an image is from its grey level (10 per seq); counts the calls."""

    def __init__(self, feats):
        self.feats, self.match, self.calls = feats, FakeMatch(), []

    def extract(self, image, n, mask=None):
        self.calls.append(n)
        return still_for().feats if n == N_STILL else self.feats[round(float(image.mean()) / 10)]


def test_offline_from_images_used_when_kept(tmp_path):
    rng, store, feats, poses = np.random.default_rng(1), ScanStore(tmp_path / "scans", "20261219-120000"), {}, []
    (store.dir / "frames").mkdir()
    for seq, c in enumerate(SIDEWAYS):
        pose, feats[seq] = headset_frame(seq, c, TARGET, 0.5, rng)
        cv2.imwrite(str(store.dir / "frames" / f"{seq}.jpg"), np.full((48, 64, 3), 10 * seq, np.uint8))
        poses.append(pose)
    store.add_still("cam", np.zeros((720, 1280, 3), np.uint8))
    store.save_meta(poses, -0.01)
    write_calib(tmp_path)
    m = ImageMatcher(feats)
    r = run(store.dir, tmp_path / "calib", matcher=m)["cam"]
    assert m.calls == [N_STILL] + [N_FRAME] * len(SIDEWAYS)
    assert r.ok, r.hint
    assert np.linalg.norm(camera_center(r.rvec, r.tvec) - CAM_C) < 0.03


def test_cli_prints_one_line_per_camera(make_step, scene, tmp_path, monkeypatch, capsys):
    from eagleeye import features, scan_offline
    d, _, _ = live_scan(make_step, scene, tmp_path)
    monkeypatch.setattr(features, "Matcher", lambda: scene.matcher)
    monkeypatch.setattr("sys.argv", ["scan_offline", str(d), "--calib-dir", str(tmp_path / "calib")])
    capsys.readouterr()  # the live scan printed its frame timings
    scan_offline.main()
    [line] = capsys.readouterr().out.splitlines()
    assert line.startswith("cam: placed | ") and "inliers" in line and "cells" in line and "stable" in line and "ready" in line
