import threading
import time

import numpy as np

from eagleeye.stream import LatestFrameReader


class FakeCapture:
    """Yields frames whose pixel value counts up; can fail after N frames or go silent."""
    counter = 0
    lock = threading.Lock()

    def __init__(self, url, fail_after=None, silent_after=None, fps=200):
        self.fail_after, self.silent_after, self.n, self.dt = fail_after, silent_after, 0, 1 / fps

    def isOpened(self):
        return True

    def read(self):
        time.sleep(self.dt)
        self.n += 1
        if self.fail_after is not None and self.n > self.fail_after:
            return False, None
        if self.silent_after is not None and self.n > self.silent_after:
            time.sleep(10)  # stalled stream: read blocks
        with FakeCapture.lock:
            FakeCapture.counter += 1
            v = FakeCapture.counter
        return True, np.full((2, 2), v, dtype=np.int64)

    def release(self):
        pass


def wait_for(cond, timeout=2.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.01)
    return False


def test_returns_latest_frame():
    r = LatestFrameReader("x", open_fn=lambda u: FakeCapture(u))
    r.start()
    try:
        assert wait_for(lambda: r.read() is not None)
        first = r.read()[0][0, 0]
        assert wait_for(lambda: r.read()[0][0, 0] > first)
        frame, t = r.read()
        assert abs(time.monotonic() - t) < 1.0
    finally:
        r.stop()


def test_reconnects_after_failure():
    r = LatestFrameReader("x", open_fn=lambda u: FakeCapture(u, fail_after=3), reconnect_s=0.01)
    r.start()
    try:
        assert wait_for(lambda: r.reconnects >= 2)
        assert r.read() is not None
    finally:
        r.stop()


def test_stale_frame_not_returned():
    r = LatestFrameReader("x", open_fn=lambda u: FakeCapture(u, silent_after=2), max_age_s=0.05)
    r.start()
    try:
        assert wait_for(lambda: r.read() is not None)
        assert wait_for(lambda: r.read() is None)
    finally:
        r.stop()


def test_survives_exceptions_from_open_and_read():
    calls = {"n": 0}

    def flaky_open(url):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("bridge not up yet")
        cap = FakeCapture(url)
        if calls["n"] == 2:
            cap.read = lambda: (_ for _ in ()).throw(OSError("socket reset"))
        return cap

    r = LatestFrameReader("x", open_fn=flaky_open, reconnect_s=0.01)
    r.start()
    try:
        assert wait_for(lambda: r.read() is not None)
        assert calls["n"] >= 3
    finally:
        r.stop()


def test_rotates_frames_clockwise():
    class Sideways(FakeCapture):
        def read(self):
            time.sleep(self.dt)
            return True, np.array([[1, 2, 3], [4, 5, 6]])

    r = LatestFrameReader("x", open_fn=Sideways, rotate="cw")
    r.start()
    try:
        assert wait_for(lambda: r.read() is not None)
        assert (r.read()[0] == np.array([[4, 1], [5, 2], [6, 3]])).all()
    finally:
        r.stop()


def test_open_camera_uses_config(tmp_path, monkeypatch):
    import eagleeye.stream as stream
    p = tmp_path / "cameras.json"
    p.write_text('{"doorbell": {"url": "rtsp://127.0.0.1:8554/m", "rotate": "cw"}}')
    seen = []
    monkeypatch.setattr(stream, "open_capture", lambda url: seen.append(url) or FakeCapture(url))
    r = stream.open_camera("doorbell", p)
    try:
        assert wait_for(lambda: r.read() is not None)
        assert seen[0] == "rtsp://127.0.0.1:8554/m" and r.rotate == "cw"
    finally:
        r.stop()


def test_wyze_webrtc_url_opens_wyze_stream(monkeypatch):
    import eagleeye.stream as stream
    seen = []
    monkeypatch.setattr(stream, "_wyze_stream", lambda name: seen.append(name) or FakeCapture(name))
    cap = stream.open_capture("wyze-webrtc:Home Living Room Cam")
    assert seen == ["Home Living Room Cam"] and cap.read()[0]


def test_reader_frame_times():
    r = LatestFrameReader("x", open_fn=lambda u: FakeCapture(u, silent_after=2), max_age_s=0.05)
    assert r.last_t is None
    r.start()
    try:
        assert wait_for(lambda: r.read() is not None)
        assert r.started_t <= r.last_t <= time.monotonic()
        assert wait_for(lambda: r.read() is None)
        assert r.last_t is not None  # stale frame still has an arrival time
    finally:
        r.stop()
