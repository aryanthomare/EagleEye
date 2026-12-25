import numpy as np

from eagleeye.link import HeadsetPose
from eagleeye.pairs import PairCollector, estimate_latency

FPS = 30


def kp(u=400.0, v=300.0, conf=0.9, ankles=True):
    k = np.zeros((17, 3))
    k[3] = [u - 10, v, conf]   # left ear
    k[4] = [u + 10, v, conf]   # right ear
    k[0] = [u, v + 8, conf]    # nose
    if ankles:
        k[15] = [u - 8, v + 400, 0.9]
        k[16] = [u + 8, v + 400, 0.9]
    return k


def run(c, t0, t1, pos_fn, kp_fn, floor_y=None):
    """Feed 30 Hz poses + frames over [t0, t1); poll every frame; return all pairs."""
    pairs = []
    for t in np.arange(t0, t1, 1 / FPS):
        c.add_pose(HeadsetPose(t, np.asarray(pos_fn(t), float), np.eye(3)))
        c.add_frame(t, kp_fn(t))
        pairs += c.poll(t, floor_y)
    return pairs


def test_captures_after_still_window():
    c = PairCollector(max_latency_s=0.0)  # zero-lag camera
    pairs = run(c, 0, 2.5, lambda t: [1, 1.6, 3], lambda t: kp())
    assert len(pairs) == 1 and pairs[0].kind == "head"
    assert np.allclose(pairs[0].pixel, [400, 300])
    assert np.allclose(pairs[0].point, np.array([1, 1.6, 3]) + [0, -0.02, 0.08])


def test_ankle_pair_added_when_floor_known():
    c = PairCollector(max_latency_s=0.0)  # zero-lag camera
    pairs = run(c, 0, 2.5, lambda t: [1, 1.6, 3], lambda t: kp(), floor_y=-0.1)
    kinds = sorted(p.kind for p in pairs)
    assert kinds == ["ankle", "head"]
    ankle = next(p for p in pairs if p.kind == "ankle")
    assert np.allclose(ankle.pixel, [400, 700]) and np.allclose(ankle.point, [1, -0.02, 3])  # the joint, 8 cm above the floor


def test_no_capture_while_moving():
    c = PairCollector()
    assert run(c, 0, 5, lambda t: [1 + 0.1 * t, 1.6, 3], lambda t: kp(u=400 + 20 * t)) == []


def test_no_duplicate_at_same_spot():
    c = PairCollector(max_latency_s=0.0)  # zero-lag camera
    pairs = run(c, 0, 6, lambda t: [1, 1.6, 3], lambda t: kp())
    assert len(pairs) == 1
    pairs += run(c, 6, 6.5, lambda t: [1 + 1.2 * (t - 6), 1.6, 3], lambda t: kp(u=400 + 200 * (t - 6)))
    pairs += run(c, 6.5, 9.5, lambda t: [1.6, 1.6, 3], lambda t: kp(u=500))
    assert len(pairs) == 2
    assert np.allclose(pairs[1].pixel, [500, 300])


def test_no_capture_when_camera_misses():
    c = PairCollector()
    assert run(c, 0, 4, lambda t: [1, 1.6, 3], lambda t: kp() if int(t * FPS) % 2 else None) == []


def test_no_capture_when_head_pixel_jitters():
    rng = np.random.default_rng(0)
    c = PairCollector()
    assert run(c, 0, 4, lambda t: [1, 1.6, 3], lambda t: kp(u=400 + rng.normal(scale=10))) == []


def test_estimate_latency():
    rng = np.random.default_rng(3)
    t = np.arange(0, 60, 1 / 30)
    knots = rng.uniform(0, 1.5, 61)
    speed = lambda tt: np.interp(tt, np.arange(61), knots)  # smooth-ish walking speed
    tb = np.arange(0.013, 60, 1 / 15)                        # camera: different rate and phase
    lag = estimate_latency(t, speed(t), tb, speed(tb - 0.7) + rng.normal(scale=0.05, size=tb.size))
    assert abs(lag - 0.7) < 0.05


def test_lagged_camera_never_pairs_old_spot_with_new_position():
    # Camera frames show the wearer 2.5 s late. Spot A (x=1), quick 0.4 s step to spot B (x=1.6).
    lag = 2.5
    pos = lambda t: [1.0 if t < 10 else min(1.6, 1.0 + 1.5 * (t - 10)), 1.6, 3]
    px_at = lambda t: 400.0 if t < 10 else min(500.0, 400.0 + 250 * (t - 10))
    c = PairCollector(max_latency_s=3.0)
    pairs = run(c, 0, 20, pos, lambda t: kp(u=px_at(t - lag)))
    assert len(pairs) == 2
    for p in pairs:
        expect_px = 400.0 if np.isclose(p.point[0], 1.0) else 500.0
        assert np.isclose(p.pixel[0], expect_px), (p.point, p.pixel)
