"""Background reader that keeps only the latest frame of a camera stream."""
import threading
import time

import cv2

_ROTATE = {"cw": cv2.ROTATE_90_CLOCKWISE, "ccw": cv2.ROTATE_90_COUNTERCLOCKWISE, "180": cv2.ROTATE_180}


WYZE_WEBRTC = "wyze-webrtc:"  # cameras.json url "wyze-webrtc:<Wyze nickname>" for cloud-WebRTC-only cameras


def _wyze_stream(name: str):
    """wyze-cv's WyzeStream (same read/isOpened/release as cv2.VideoCapture), using wyze-cv's own login."""
    import sys
    from pathlib import Path
    wyze_cv = str(Path(__file__).resolve().parents[3] / "wyze-cv")  # sibling project folder
    if wyze_cv not in sys.path:
        sys.path.append(wyze_cv)
    from wyze_stream import WyzeStream  # needs `pip install -e pc[wyze]`
    import functools
    s = WyzeStream(name)
    # Cold WebRTC connects take ~5-20 s; the default 5 s read would hang up before the first frame and loop forever.
    s.read = functools.partial(s.read, timeout=30.0)
    return s


def open_capture(url: str):
    if url.startswith(WYZE_WEBRTC):
        return _wyze_stream(url[len(WYZE_WEBRTC):])
    # 15 s open: go2rtc starts the doorbell's TUTK session on the first client (~6 s cold).
    # 5 s read: a stalled stream reconnects instead of blocking ~30 s in FFMPEG.
    return cv2.VideoCapture(url, cv2.CAP_FFMPEG, [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 15000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000])


class LatestFrameReader:
    def __init__(self, url: str, open_fn=open_capture, max_age_s=2.0, reconnect_s=2.0, rotate: str | None = None):
        self.url, self.open_fn, self.max_age_s, self.reconnect_s = url, open_fn, max_age_s, reconnect_s
        self.rotate = rotate
        self.reconnects = 0
        self._latest = None  # (frame, arrival time.monotonic())
        self.started_t = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self.started_t = time.monotonic()
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=1.0)  # a stalled read can block; the daemon thread dies with the process

    @property
    def last_t(self) -> float | None:
        """Arrival time of the newest frame, even when it is too old for read()."""
        latest = self._latest
        return None if latest is None else latest[1]

    def read(self):
        latest = self._latest
        if latest is None or time.monotonic() - latest[1] > self.max_age_s:
            return None
        return latest

    def _run(self):
        first = True
        while not self._stop.is_set():
            if not first:
                self.reconnects += 1
                self._stop.wait(self.reconnect_s)
            first = False
            cap = None
            try:
                cap = self.open_fn(self.url)
                while not self._stop.is_set() and cap.isOpened():
                    ok, frame = cap.read()
                    if not ok:
                        break
                    if self.rotate:
                        frame = cv2.rotate(frame, _ROTATE[self.rotate])
                    self._latest = (frame, time.monotonic())
            except Exception as e:  # any stream/driver error: reconnect rather than die silently
                print(f"stream error ({self.url.split('@')[-1]}): {e!r}; reconnecting")
            finally:
                if cap is not None:
                    cap.release()


def open_camera(name: str, path="cameras.json") -> LatestFrameReader:
    from eagleeye.config import load_cameras
    src = load_cameras(path)[name]
    # look up open_capture at call time so tests can substitute it
    return LatestFrameReader(src.url, open_fn=lambda u: open_capture(u), rotate=src.rotate).start()


if __name__ == "__main__":
    import sys

    r = open_camera(sys.argv[1])
    n, t0, last = 0, time.monotonic(), None
    while True:
        got = r.read()
        if got is not None and got[1] != last:
            last, n = got[1], n + 1
            cv2.imshow(sys.argv[1], got[0])
        if time.monotonic() - t0 >= 2.0:
            shape = got[0].shape if got else None
            print(f"resolution {shape[1]}x{shape[0]}" if shape else "no frame", f"| {n / (time.monotonic() - t0):.1f} fps | reconnects {r.reconnects}")
            n, t0 = 0, time.monotonic()
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    r.stop()
