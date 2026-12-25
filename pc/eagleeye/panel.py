"""Control panel: the shown camera and those the step uses, one headset link and the active step, driven from a web page.

    cd pc
    python -m eagleeye.panel          # prints the address to open on the phone / desktop / Quest browser
"""
import argparse
import functools
import ipaddress
import json
import re
import socket
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable
from urllib.parse import parse_qs, unquote, urlsplit

import cv2
import numpy as np

from eagleeye.guide import pick_camera
from eagleeye.link import HeadsetPose, ScanToggle, Touch
from eagleeye.steps import ScanStep, Step

JPEG_MAX_W, JPEG_QUALITY = 960, 70
CONNECT_GRACE_S, LIVE_MAX_AGE_S, RATE_WINDOW_S = 30.0, 2.0, 2.0
VIDEO_MIN_DT_S = 0.1  # ~10 fps to the browser
HUD_DT_S = 0.5  # status and guide to the headset twice a second; it shows "connect to the PC" after 3 s of silence
DOTS_DT_S = 0.1
TRAIL_M, TRAIL_N = 0.05, 100  # the 3D view's headset trail: a point per 5 cm, the last 5 m
SCAN_FRAME_MAX = 4_000_000  # a headset photo is ~100-300 KB; refuse bigger uploads before reading them
PAGE = Path(__file__).with_name("panel.html")


class Panel:
    def __init__(self, cameras: list[str], open_reader: Callable, link, steps: dict[str, Callable[[str], Step]],
                 clock=time.monotonic, caretaker=None, scene=None):
        self.caretaker, self.scene = caretaker, scene
        self.cameras, self.open_reader, self.link, self.factories, self.clock = list(cameras), open_reader, link, steps, clock
        self.lock = threading.Lock()
        self.camera = self.step = None  # camera: the shown one
        self.readers = {}  # camera -> its reader: the shown one and those the step uses
        self._frame_t, self._frames, self._last = {}, {}, None  # per camera; whose picture was handled last
        self.step_name = next(iter(steps))
        self._poses = deque()
        self._head, self._trail = None, deque(maxlen=TRAIL_N)  # last headset pose with its time; where it was
        self._hud_t = self._dots_t = None
        self.error = None  # last step/model failure, shown on the page and in the headset
        self._error_of = None  # the camera it is about, if one
        self._jpeg, self._seq = None, 0

    @property
    def reader(self):
        return self.readers.get(self.camera)

    def _open_needed(self):
        """Opens the shown camera and those the step uses. Wyze allows one live view per camera: the rest close first."""
        want = [] if self.camera is None else list(dict.fromkeys([self.camera, *(self.step.cameras if self.step else ())]))
        for name in [n for n in self.readers if n not in want]:
            self.readers.pop(name).stop()
            self._frame_t.pop(name, None)
        for name in want:
            if name in self.readers:
                continue
            try:
                self.readers[name], self._frames[name] = self.open_reader(name), deque()
            except Exception as e:
                if name == self.camera:
                    raise
                self.error = f"error: {name}: {e!r}"  # the others go on

    def act(self, action: str) -> str | None:
        with self.lock:
            return self._try(action)

    def _try(self, action: str) -> str | None:
        try:
            return self._act(action)
        except Exception as e:  # model load, bad calib file, stream open: report it on the page, keep serving
            self.error, self._error_of = f"error: {e!r}", None
            return self.error
        finally:
            if self.caretaker is not None:
                self.caretaker.watch(self.camera if self._watched() else None)

    def _watched(self) -> bool:
        return self.caretaker is not None and self.step is not None and self.step.watched

    def _act(self, action: str) -> str | None:
        kind, _, arg = action.partition(":")
        if kind == "camera":
            if arg not in self.cameras:
                return f"unknown camera '{arg}'"
            if arg == self.camera:
                return None  # a double tap must not drop a stream that takes ~9 s to reconnect
            self.error = self._error_of = self._jpeg = None
            self._seq = 0
            if self.step is None or not self.step.show(arg):
                self._close_step()
            self.camera = arg
            try:
                self._open_needed()
            except Exception:
                self.camera = None
                self._close_step()
                self._open_needed()  # nothing is shown: closes them all
                raise
            if self.step is None:
                self.step = self.factories[self.step_name](arg)
                self._open_needed()
            return None
        if kind == "step":
            if arg not in self.factories:
                return f"unknown step '{arg}'"
            if arg == self.step_name and self.step is not None and not self.step.blocked:
                return None  # a stray tap must not wipe a calibration in progress; Restart is the deliberate reset
            step = self.factories[arg](self.camera) if self.camera else None
            self._close_step()
            self.step_name, self.step, self.error, self._error_of = arg, step, None, None
            self._open_needed()
            return None
        if self.step is None or not self.step.act(action):
            return f"unknown action '{action}'"
        return None

    def _close_step(self):
        step, self.step = self.step, None
        if step is not None:
            step.close()

    def scan_frame(self, meta, jpeg: bytes) -> str | None:
        """One headset photo for the scan step or the caretaker; returns an error text, or None when accepted."""
        with self.lock:
            step = self.caretaker if self._watched() else self.step
        submit = getattr(step, "submit", None)  # outside the lock: a slow or busy scan must not stall the panel
        return "scan step not active" if submit is None else submit(meta, jpeg)

    def _text(self, now) -> str:
        """Step status as the page and the headset show it."""
        if self.error:
            return self.error
        if self.step is None:
            return "pick a camera"
        note = self.caretaker.note if self._watched() else ""
        return self.step.status() + (f" | {note}" if note else "")

    def tick(self) -> bool:
        with self.lock:
            now = self.clock()
            for m in self.link.poll():
                if isinstance(m, HeadsetPose):
                    self._poses.append(now)
                    self._head = now, m
                    if not self._trail or np.linalg.norm(m.pos - self._trail[-1]) >= TRAIL_M:
                        self._trail.append(m.pos)
                    if self.caretaker is not None:
                        self.caretaker.on_headset()
                elif self.caretaker is not None and isinstance(m, Touch) and m.kind == "floor":
                    self.caretaker.on_floor(m.pos[1])
                if isinstance(m, ScanToggle) and self.step is not None and self.step.watched and "scan" in self.factories:
                    self._try("step:scan")  # from Live or Accuracy, Y only opens the scan; the next one starts it
                elif self.step is not None:
                    self.step.on_headset(m)
            if self._hud_t is None or now - self._hud_t >= HUD_DT_S:
                self._hud_t = now
                cam, text = self._camera_health(now), self._text(now)
                if cam["state"] not in ("live", "none"):  # the wearer can't see the page: say why nothing is happening
                    text = f"camera {cam['text']} | {text}"
                self.link.send({"type": "status", "text": text, "scan": self.step is not None and self.step.scanning,
                                "photo": self._watched() and self.caretaker.wants_photo(),
                                "note": self.caretaker.note if self._watched() else "",
                                "guide": pick_camera() if self.camera is None else self.step and self.step.guide()})
            if self.step is not None and (self._dots_t is None or now - self._dots_t >= DOTS_DT_S):
                self._dots_t = now
                if (dots := self.step.dots()) is not None:
                    self.link.send(dots)
            name, got = self._next()
            if got is None:
                return False
            frame, self._frame_t[name] = got
            self._frames[name].append(now)
            shown, out = name == self.camera, frame
            try:
                if shown and self.caretaker is not None:
                    self.caretaker.on_frame(frame)
                    if self.caretaker.take_placed() == self.camera and self.step is not None:
                        self.step.recalibrated()
                        self._open_needed()
                if self.step is not None:  # None only after its constructor failed (error is shown)
                    if shown:
                        out = self.step.on_frame(frame, got[1])
                    else:
                        self.step.on_other(name, frame, got[1])
                    if self._error_of in (None, name):
                        self.error = self._error_of = None
            except Exception as e:
                self.error, self._error_of, out = f"step error: {'' if shown else name + ': '}{e!r}", name, frame
            if not shown:
                return True
            h, w = out.shape[:2]
            if w > JPEG_MAX_W:
                out = cv2.resize(out, (JPEG_MAX_W, round(h * JPEG_MAX_W / w)), interpolation=cv2.INTER_AREA)
            ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            if ok:
                self._seq += 1
                self._jpeg = (self._seq, buf.tobytes())
            return True

    def _next(self):
        """(camera, its new picture), the cameras taking turns; a frozen one is passed over. (None, None): nothing new."""
        names = list(self.readers)
        first = names.index(self._last) + 1 if self._last in names else 0
        for name in names[first:] + names[:first]:
            got = self.readers[name].read()
            if got is not None and got[1] != self._frame_t.get(name):
                self._last = name
                return name, got
        return None, None

    def jpeg(self) -> tuple[int, bytes] | None:
        return self._jpeg

    @staticmethod
    def _rate(times: deque, now: float) -> float:
        while times and now - times[0] > RATE_WINDOW_S:
            times.popleft()
        return len(times) / RATE_WINDOW_S

    def _camera_health(self, now, name=None) -> dict:
        """Of the shown camera, or the named one."""
        name = name or self.camera
        reader = self.readers.get(name)
        if reader is None:
            return {"state": "none", "text": "no camera", "fps": 0.0}
        fps = self._rate(self._frames[name], now)
        last = reader.last_t
        if last is None:
            started = reader.started_t
            age = 0.0 if started is None else now - started
            if age < CONNECT_GRACE_S:
                return {"state": "connecting", "text": "connecting", "fps": 0.0}
            return {"state": "offline", "text": f"offline (no frame for {age:.0f} s)", "fps": 0.0}
        age = now - last
        if age < LIVE_MAX_AGE_S:
            return {"state": "live", "text": f"live {fps:.0f} fps", "fps": fps}
        return {"state": "offline", "text": f"offline (no frame for {age:.0f} s)", "fps": fps}

    def status(self) -> dict:
        with self.lock:
            now = self.clock()
            cam = self._camera_health(now)
            poses = self._rate(self._poses, now)
            step = self.step
            labels = {c.name: c.label for c in Step.__subclasses__()}
            return {
                "cameras": [{"name": c, "selected": c == self.camera, 
                             "state": self._camera_health(now, c)["state"] if c in self.readers else None}
                            for c in self.cameras],
                "camera": cam,
                "headset": f"anchored, {poses:.0f} poses/s" if poses else "no data",
                "steps": [{"name": n, "label": labels.get(n, n), "selected": n == self.step_name}
                          for n in self.factories],
                "step": self.step_name,
                "text": self._text(now),
                "note": self.caretaker.note if self._watched() else "",
                "buttons": [] if step is None else [{"id": i, "label": l} for i, l in step.buttons()],
            }

    def scene_live(self) -> dict:
        """What moves in the 3D view, in the room map's frame."""
        with self.lock:
            now, head = self.clock(), self._head
            live = self.step is not None and any(self._camera_health(now, c)["state"] == "live"
                                                 for c in self.step.cameras or (self.camera,))
            fix, trail, boxes = self.link.fix, list(self._trail), list(self.step.boxes) if live else []
            selected = self.camera
        axes = [fix.point(p) for p in ([0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, -1])]  # as the headset draws it: blue is forward
        rounded = lambda v: (np.round(np.asarray(v, float), 3) + 0.0).tolist()
        return {"selected": selected, "anchor": rounded(axes),
                "headset": head and {"age": round(now - head[0], 1), "pos": rounded(head[1].pos),
                                     "forward": rounded(-head[1].R[:, 2]), "trail": rounded(trail)},
                "boxes": [{"label": l, "pos": rounded(p), "size": rounded(size)} for l, _, p, size in boxes]}

    def close(self):
        with self.lock:
            self.camera = None
            self._open_needed()  # nothing is shown: closes them all
            self._close_step()
            if self.caretaker is not None:
                self.caretaker.close()


def grab_still(open_reader: Callable, name: str, timeout=ScanStep.STILL_WAIT_S):
    """One frame from a camera the panel does not have open, or None if none arrives in time."""
    r = open_reader(name)
    try:
        end = time.monotonic() + timeout
        while (got := r.read()) is None and time.monotonic() < end:
            time.sleep(0.2)
        return None if got is None else got[0]
    finally:
        r.stop()  # Wyze allows one live view per camera


def allowed(ip: str) -> bool:
    """Home network only: no login, so anything outside private/loopback ranges is refused."""
    try:
        a = ipaddress.ip_address(ip)
    except ValueError:
        return False
    if isinstance(a, ipaddress.IPv6Address) and a.ipv4_mapped:
        a = a.ipv4_mapped
    return a.is_private or a.is_loopback


def same_site(host: str, origin: str | None) -> bool:
    """Blocks other websites: Host must be an IP or localhost (no DNS rebinding) and a POST's Origin must match it."""
    name = urlsplit("//" + host).hostname or ""
    try:
        ipaddress.ip_address(name)
    except ValueError:
        if name != "localhost":
            return False
    return origin is None or urlsplit(origin).netloc == host


def _handler(panel: Panel, stop: threading.Event):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass  # one line per /status poll would bury everything else

        def _send(self, code, body: bytes, ctype="application/json"):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code, obj):
            self._send(code, json.dumps(obj).encode())

        def _ok_client(self):
            if allowed(self.client_address[0]) and same_site(self.headers.get("Host", ""), self.headers.get("Origin")):
                return True
            self._json(403, {"error": "home network only"})
            return False

        def do_GET(self):
            if not self._ok_client():
                return
            path = self.path.split("?")[0]  # the page adds ?<time> to reconnect the video
            if path == "/":
                self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            elif path == "/status":
                self._json(200, panel.status())
            elif path == "/video":
                self._video()
            elif path.startswith("/scan/"):
                self._scan_get(path)
            elif path == "/scene" and panel.scene is not None:
                self._json(200, panel.scene.state() | panel.scene_live())
            elif path == "/scene/points" and panel.scene is not None:
                self._points(panel.scene)
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self):
            if not self._ok_client():
                return
            if self.path == "/scan/frame":
                return self._scan_frame()
            if self.path != "/action":
                return self._json(404, {"error": "not found"})
            try:
                n = int(self.headers.get("Content-Length", 0))
                action = json.loads(self.rfile.read(n))["action"]
                if not isinstance(action, str):
                    raise TypeError
            except (ValueError, KeyError, TypeError):
                return self._json(400, {"error": 'body must be JSON {"action": "<id>"}'})
            err = panel.act(action)
            self._json(400, {"error": err}) if err else self._json(200, {"ok": True})

        def _points(self, source):
            try:
                since = int(parse_qs(urlsplit(self.path).query)["since"][0])
                if since < 0:
                    raise ValueError
            except (KeyError, ValueError):
                return self._json(400, {"error": "since must be a non-negative integer"})
            self._json(200, source.points_since(since))

        def _scan_get(self, path):
            with panel.lock:
                step = panel.step
            if not hasattr(step, "scan_state"):  # outside the lock: a busy scan must not stall the panel
                return self._json(404, {"error": "scan step not active"})
            if path == "/scan/state":
                return self._json(200, step.scan_state())
            if path == "/scan/points":
                return self._points(step)
            m = re.fullmatch(r"/scan/(still|best)/([^/]+)\.jpg", path)
            if m is None:
                return self._json(404, {"error": "not found"})
            camera = unquote(m[2])
            if camera not in panel.cameras:
                return self._json(404, {"error": f"unknown camera '{camera}'"})
            data = (step.still_jpeg if m[1] == "still" else step.best_jpeg)(camera)
            if data is None:
                return self._json(404, {"error": "no image yet"})
            self._send(200, data, "image/jpeg")

        def _scan_frame(self):
            try:
                n = int(self.headers.get("Content-Length", 0))
            except ValueError:
                n = -1
            if not 0 <= n <= SCAN_FRAME_MAX:
                self.close_connection = True  # the body is never read
                return self._json(413 if n > SCAN_FRAME_MAX else 400, {"error": "bad Content-Length or frame too large"})
            try:
                meta = json.loads(self.headers["X-Frame"])
                if not isinstance(meta, dict):
                    raise TypeError
            except (ValueError, TypeError):
                self.close_connection = True  # refused before the body is read
                return self._json(400, {"error": "X-Frame must be a JSON object"})
            jpeg = self.rfile.read(n)  # bounded by the cap above
            err = panel.scan_frame(meta, jpeg)
            self._json(400, {"error": err}) if err else self._json(200, {"ok": True})

        def _video(self):
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            last = None
            try:
                while not stop.is_set():
                    got = panel.jpeg()
                    if got is None or got[0] == last:
                        time.sleep(0.02)
                        continue
                    last, data = got
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(data))
                    self.wfile.write(data + b"\r\n")
                    self.wfile.flush()
                    time.sleep(VIDEO_MIN_DT_S)
            except (ConnectionError, OSError):
                pass  # browser tab closed
            self.close_connection = True

    return Handler


def serve(panel: Panel, port: int = 8080, host: str = "0.0.0.0") -> ThreadingHTTPServer:
    """Starts the HTTP server and the worker that feeds frames to the step; server.shutdown() stops both."""
    stop = threading.Event()
    srv = ThreadingHTTPServer((host, port), _handler(panel, stop))
    srv.daemon_threads = True
    shutdown = srv.shutdown

    def stop_all():
        stop.set()
        shutdown()
    srv.shutdown = stop_all

    def work():
        while not stop.is_set():
            try:
                if not panel.tick():
                    time.sleep(0.005)
            except Exception as e:  # a step bug must not kill the panel; show it and keep serving
                print(f"step error: {e!r}")
                time.sleep(0.5)
    threading.Thread(target=work, daemon=True).start()
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def lan_ip() -> str:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))  # picks the LAN interface; UDP connect sends nothing
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


def main():
    from eagleeye.body import NLF_WEIGHTS
    from eagleeye.caretaker import Caretaker
    from eagleeye.config import load_cameras
    from eagleeye.link import HeadsetLink
    from eagleeye.scanstore import area_root, scan_root
    from eagleeye.scene import Scene
    from eagleeye.steps import AccuracyStep, LensStep, LiveStep, PoseStep, TrackStep
    from eagleeye.stream import open_camera

    ap = argparse.ArgumentParser(description="EagleEye control panel")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--cameras", default="cameras.json")
    ap.add_argument("--detector", choices=["yoloe", "sam3"], default="yoloe",
                    help="sam3: better detection, ~6 fps; needs sam3.pt at the repo root")
    ap.add_argument("--keep-scan-images", action="store_true", help="keep scan photos for debugging; off by default")
    a = ap.parse_args()

    @functools.cache  # models load on first use and stay loaded
    def detector():
        from eagleeye.detector import Sam3Detector, YoloeDetector
        return Sam3Detector() if a.detector == "sam3" else YoloeDetector()

    @functools.cache
    def matcher():
        from eagleeye.features import Matcher
        return Matcher()

    @functools.cache
    def keypoints():
        from eagleeye.headpose import KeypointModel
        return KeypointModel()

    @functools.cache
    def bodies():
        from eagleeye.body import BodyModel
        return BodyModel()

    if not NLF_WEIGHTS.exists():
        print("NLF weights not found: people are placed by ankles and head only (see README)")
    link = HeadsetLink()
    cameras = list(load_cameras(a.cameras))
    open_reader = functools.partial(open_camera, path=a.cameras)
    steps = {
        "live": lambda cam: LiveStep(detector),
        "lens": lambda cam: LensStep(cam),
        "pose": lambda cam: PoseStep(cam, link, keypoints),
        "accuracy": lambda cam: AccuracyStep(cam, link, detector, keypoints=keypoints,
                                             bodies=bodies if NLF_WEIGHTS.exists() else None),
        "track": lambda cam: TrackStep(cam, cameras, link, detector, keypoints=keypoints,
                                       bodies=bodies if NLF_WEIGHTS.exists() else None, area_root=area_root()),
        "scan": lambda cam: ScanStep(cam, link, cameras, scan_root=scan_root(), keep_images=a.keep_scan_images,
                                     grab_still=functools.partial(grab_still, open_reader), matcher=matcher,
                                     area_root=area_root()),
    }
    panel = Panel(cameras, open_reader, link, steps, caretaker=Caretaker(area_root(), "calib", matcher, link),
                  scene=Scene(area_root(), scan_root(), "calib", cameras))
    srv = serve(panel, a.port)
    print(f"open http://{lan_ip()}:{a.port}   (Ctrl+C to stop)")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    srv.shutdown()
    panel.close()
    link.close()


if __name__ == "__main__":
    main()
