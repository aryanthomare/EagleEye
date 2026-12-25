import numpy as np

from eagleeye.run import DEFAULT_SIZE, SIZES, size_for, track_stats


def scatter(center, n=30, seed=0, s=0.05):
    rng = np.random.default_rng(seed)
    pts = np.tile(np.asarray(center, float), (n, 1))
    pts[:, [0, 2]] += rng.uniform(-s, s, size=(n, 2))
    pts[:, 1] += rng.normal(scale=0.5, size=n)  # vertical noise must not count
    return list(pts)


def test_track_stats():
    est = scatter([1, 0, 3])
    err, jit = track_stats(est, np.array([1.2, 0.0, 3.0]))
    med = np.median(np.array(est), axis=0)
    expect_jit = np.sqrt(np.mean(np.sum((np.array(est)[:, [0, 2]] - med[[0, 2]]) ** 2, axis=1)))
    assert abs(err - 0.2) < 0.02
    assert np.isclose(jit, expect_jit) and 0 < jit < 0.06


def test_track_stats_insufficient():
    assert track_stats(scatter([1, 0, 3], n=3), np.zeros(3)) == (None, None)


def test_track_stats_no_truth():
    err, jit = track_stats(scatter([1, 0, 3]), None)
    assert err is None and jit is not None


def test_sizes():
    assert size_for("person") == SIZES["person"] == (0.5, 1.8, 0.5)
    assert size_for("potted plant") == DEFAULT_SIZE == (0.4, 0.6, 0.4)
