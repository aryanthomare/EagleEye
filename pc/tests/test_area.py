import cv2
import numpy as np
import pytest
from scan_scene import CALIB, RVEC, TVEC, FakeMatch, headset_frame, still_for
from test_placement import SIDEWAYS, TARGET

from eagleeye.area import Area, Reference, Walk, import_scans, store_walk
from eagleeye.fix import Fix
from eagleeye.scanstore import ScanStore, floor_ok, nearest


def walk(id="20270101-120000", n=6):
    return Walk(id, [headset_frame(i, c, TARGET) for i, c in enumerate(SIDEWAYS[:n])])


def test_walk_round_trip(tmp_path):
    Area.create(tmp_path, "a", -0.8).add_walk(walk())
    a = Area.current(tmp_path)
    assert a.id == "a" and a.floor_y == -0.8 and len(a.frames()) == 6
    for (p, f), (q, g) in zip(walk().frames, a.frames()):
        assert q.seq == p.seq and g.size == f.size
        np.testing.assert_allclose(q.K, p.K)
        np.testing.assert_allclose(q.center, p.center)
        np.testing.assert_allclose(q.forward, p.forward)
        np.testing.assert_allclose(g.kp, f.kp)
        np.testing.assert_array_equal(g.desc[:, 0], f.desc[:, 0])


def test_second_walk_is_added(tmp_path):
    a = Area.create(tmp_path, "a", None)
    a.add_walk(walk("w1"))
    assert len(a.frames()) == 6
    Area.current(tmp_path).add_walk(walk("w2", 4), floor_y=0.1)
    assert len(a.frames()) == 10 and Area.current(tmp_path).floor_y == 0.1
    assert sorted(p.name for p in (tmp_path / "a" / "walks").iterdir()) == ["w1.npz", "w2.npz"]


def test_reference_round_trip(tmp_path):
    a, still = Area.create(tmp_path, "a", 0.0), still_for()
    xyz = np.random.default_rng(0).normal(size=(len(still.raw_kp), 3))
    xyz[::3] = np.nan
    assert a.reference("cam") is None
    a.save_reference("cam", Reference(still, xyz, RVEC, TVEC))
    r = Area.current(tmp_path).reference("cam")
    np.testing.assert_array_equal(r.xyz, xyz)
    np.testing.assert_allclose(np.r_[r.rvec, r.tvec], np.r_[RVEC, TVEC])
    np.testing.assert_allclose(r.still.raw_kp, still.raw_kp)
    np.testing.assert_allclose(r.still.Knew, still.Knew)
    np.testing.assert_allclose(r.still.feats.kp, still.feats.kp)
    np.testing.assert_array_equal(r.still.feats.desc[:, 0], still.feats.desc[:, 0])
    assert r.still.feats.size == CALIB.image_size and r.still.camera == "cam"


def test_current_is_the_newest_area(tmp_path):
    for id in ("20270101-120000", "20261201-120000"):
        Area.create(tmp_path, id, 0.0)
    assert Area.current(tmp_path).id == "20270101-120000"


def test_no_area_or_damaged_area_is_none(tmp_path):
    assert Area.current(tmp_path / "missing") is None and Area.current(tmp_path) is None
    Area.create(tmp_path, "a", 0.0)
    (tmp_path / "a" / "area.json").write_text("{")
    assert Area.current(tmp_path) is None


def test_nearest_prefers_same_place_and_direction():
    here = np.array([0, 1.6, 0.0])
    away = headset_frame(0, here, [0, 1.6, 3])
    beside = headset_frame(1, here + [0.5, 0, 0], [0.5, 1.6, -3])
    far = headset_frame(2, here + [2.0, 0, 0], [2.0, 1.6, -3])
    got = nearest([away, far, beside], here, np.array([0, 0, -1.0]))
    assert [p.seq for p, _ in got] == [1, 2, 0]


OFF = Fix(np.radians(-5), np.array([-0.25, -0.02, 0.165]))


def shifted(w, fix, id="w2"):
    return Walk(id, [(fix.frame(p), f) for p, f in w.frames])


def test_floor_ok():
    frames = [headset_frame(i, [x, 1.5, 0], [x, 1.5, -2])[0] for i, x in enumerate((0, 1, 2))]
    assert floor_ok(frames, 0.0) and not floor_ok(frames, -0.8) and not floor_ok(frames, 0.7)
    assert not floor_ok([], 0.0)


def test_join_finds_the_shift_between_walks(tmp_path):
    a = Area.create(tmp_path, "a", 0.0)
    a.add_walk(walk(n=8))
    fix = a.join(shifted(walk(n=8), OFF), FakeMatch(outliers=0.2))
    true = Fix(-OFF.yaw, -(OFF.R.T @ OFF.shift))
    m, deg = fix.gap(true, OFF.point([0, 1.6, 0]))
    assert m < 0.01 and deg < 0.2


def test_unknown_room_starts_a_new_area(tmp_path):
    store_walk(tmp_path, walk("20270101-1", 8), 0.0, FakeMatch())
    other = walk("20270102-1", 8)
    for _, f in other.frames:
        f.desc[:, 0] += 5000
    long = Walk(other.id, other.frames * 4)
    a, fix = store_walk(tmp_path, long, -0.5, FakeMatch())
    assert a.id == "20270102-1" == Area.current(tmp_path).id and fix.yaw == 0 and a.floor_y == -0.5
    assert len(a.frames()) == 32 and len(list((tmp_path / "20270101-1" / "walks").iterdir())) == 1
    third = walk("20270103-1", 8)
    for _, f in third.frames:
        f.desc[:, 0] += 9000
    assert store_walk(tmp_path, third, 0.0, FakeMatch())[0] is None  # too short for an area of its own


def test_store_walk_keeps_the_floor_unless_pressed(tmp_path):
    store_walk(tmp_path, walk("w1", 8), None, FakeMatch())
    assert Area.current(tmp_path).floor_y is None
    for id, floor, pressed, want in (("w2", 0.1, False, 0.1), ("w3", 0.3, False, 0.1), ("w4", 0.3, True, 0.3), ("w5", None, False, 0.3)):
        store_walk(tmp_path, walk(id, 8), floor, FakeMatch(), pressed=pressed)
        assert abs(Area.current(tmp_path).floor_y - want) < 1e-6


def test_import_adds_kept_photos_once(tmp_path):
    class Photos:  # extract() knows the photo by its grey level
        match = FakeMatch()

        def extract(self, image, n, mask=None):
            return walk(n=8).frames[round(float(image.mean()) / 10)][1]

    store = ScanStore(tmp_path / "scans", "20270101-1")
    (store.dir / "frames").mkdir()
    for p, _ in walk(n=8).frames:
        cv2.imwrite(str(store.dir / "frames" / f"{p.seq}.jpg"), np.full((960, 1280, 3), p.seq * 10, np.uint8))
    store.save_meta([p for p, _ in walk(n=8).frames], -0.8)  # 0.8 m too low: not used
    ScanStore(tmp_path / "scans", "20270102-1").save_meta([], None)  # its photos were deleted
    for _ in range(2):
        import_scans(sorted((tmp_path / "scans").iterdir()), tmp_path / "areas", Photos())
        a = Area.current(tmp_path / "areas")
        assert a.id == "20270101-1" and len(a.frames()) == 8 and a.floor_y is None


def elsewhere(id, n=32):
    w = walk(id, 8)
    for _, f in w.frames:
        f.desc[:, 0] += 5000
    return Walk(id, w.frames * (n // 8))


def test_walk_joins_an_older_area_and_brings_it_back(tmp_path):
    store_walk(tmp_path, walk("20270101-1", 8), 0.0, FakeMatch())
    store_walk(tmp_path, elsewhere("20270102-1"), 0.0, FakeMatch())
    a, _ = store_walk(tmp_path, walk("20270103-1", 8), 0.0, FakeMatch())
    assert a.id == "20270101-1" == Area.current(tmp_path).id and len(a.frames()) == 16


def test_failed_write_leaves_the_old_area_in_use(tmp_path, monkeypatch):
    store_walk(tmp_path, walk("20270101-1", 8), 0.0, FakeMatch())

    def full(*a, **k):
        raise OSError("disk full")
    monkeypatch.setattr(np, "savez", full)
    with pytest.raises(OSError):
        store_walk(tmp_path, elsewhere("20270102-1"), 0.0, FakeMatch())
    assert Area.current(tmp_path).id == "20270101-1"
