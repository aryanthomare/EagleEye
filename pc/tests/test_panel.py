import numpy as np
import cv2

from eagleeye.fix import Fix
from eagleeye.link import HeadsetPose, ScanToggle, Touch
from eagleeye.panel import Panel, grab_still
from eagleeye.steps import Step


class Clock:
    def __init__(self, t=0.0):
        self.t = t

    def __call__(self):
        return self.t


class FakeReader:
    def __init__(self, name, started_t, log):
        self.name, self.started_t, self.last_t, self.log, self.latest = name, started_t, None, log, None

    def push(self, frame, t):
        self.latest, self.last_t = (frame, t), t

    def read(self):
        return self.latest

    def stop(self):
        self.log.append(("stop", self.name))


class Opener:
    def __init__(self, clock):
        self.clock, self.log, self.readers = clock, [], {}

    def __call__(self, name):
        self.log.append(("open", name))
        self.readers[name] = FakeReader(name, self.clock(), self.log)
        return self.readers[name]


class FakeLink:
    def __init__(self):
        self.inbox, self.sent, self.fix = [], [], Fix()

    def poll(self):
        out, self.inbox = self.inbox, []
        return out

    def send(self, msg):
        self.sent.append(msg)


class FakeStep(Step):
    name, label = "fake", "Fake"

    def __init__(self, camera):
        self.camera, self.seen = camera, []

    def on_headset(self, msg):
        self.seen.append(msg)

    def status(self):
        return f"fake on {self.camera}"

    def buttons(self):
        return [("poke", "Poke")]

    def act(self, action):
        return action == "poke"


class StepFactory:
    def __init__(self):
        self.calls = []

    def __call__(self, camera):
        self.calls.append(camera)
        return FakeStep(camera)


def make(clock=None):
    clock = clock or Clock()
    opener, link, factory = Opener(clock), FakeLink(), StepFactory()
    p = Panel(["a", "b"], opener, link, {"fake": factory, "other": StepFactory()}, clock=clock)
    return p, opener, link, factory, clock


def img(w=1920, h=1080):
    return np.full((h, w, 3), 100, np.uint8)


def test_starts_with_no_camera():
    p, opener, *_ = make()
    s = p.status()
    assert s["text"] == "pick a camera" and s["camera"]["state"] == "none"
    assert p.tick() is False and p.jpeg() is None
    assert opener.log == []
    assert [c["selected"] for c in s["cameras"]] == [False, False]


def test_select_camera_and_get_jpeg():
    p, opener, *_ = make()
    assert p.act("camera:a") is None
    opener.readers["a"].push(img(), 0.0)
    assert p.tick() is True
    assert p.tick() is False  # same frame again
    seq, data = p.jpeg()
    assert data[:2] == b"\xff\xd8"
    assert cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR).shape[1] <= 960
    s = p.status()
    assert s["text"] == "fake on a" and s["buttons"] == [{"id": "poke", "label": "Poke"}]
    assert s["cameras"][0] == {"name": "a", "selected": True, "state": "live"}


def test_switch_camera_stops_old_reader_and_resets_step():
    p, opener, _, factory, _ = make()
    p.act("camera:a")
    p.act("camera:b")
    assert opener.log == [("open", "a"), ("stop", "a"), ("open", "b")]
    assert factory.calls == ["a", "b"]
    assert p.jpeg() is None


def test_camera_health_states():
    p, opener, _, _, clock = make()
    p.act("camera:a")
    clock.t = 5
    assert p.status()["camera"]["state"] == "connecting"
    clock.t = 31
    assert p.status()["camera"]["state"] == "offline"
    clock.t = 40
    opener.readers["a"].push(img(), 40)
    p.tick()
    assert p.status()["camera"]["state"] == "live"
    clock.t = 45
    cam = p.status()["camera"]
    assert cam["state"] == "offline" and cam["text"] == "offline (no frame for 5 s)"


def test_headset_messages_reach_step_and_rate():
    p, _, link, _, clock = make()
    p.act("camera:a")
    poses = [HeadsetPose(0.0, np.zeros(3), np.eye(3)) for _ in range(10)]
    link.inbox = poses
    p.tick()
    assert p.step.seen == poses
    assert p.status()["headset"].startswith("anchored")
    clock.t = 3
    assert p.status()["headset"] == "no data"


def test_step_choice_without_camera_builds_step_when_camera_picked():
    p, *_ = make()
    assert p.act("step:other") is None
    assert p.status()["step"] == "other" and p.status()["text"] == "pick a camera"
    p.act("camera:a")
    assert p.status()["step"] == "other" and p.status()["text"] == "fake on a"


def test_unknown_actions():
    p, opener, *_ = make()
    p.act("camera:a")
    before = p.status()
    for a in ("camera:zzz", "step:zzz", "bogus"):
        assert isinstance(p.act(a), str)
    assert p.status() == before and opener.log == [("open", "a")]
    assert p.act("poke") is None


# --- web server ---
import http.client
import json
import socket
import threading

import pytest

import eagleeye.panel as panel_mod
from eagleeye.panel import allowed, serve


def test_allowed():
    assert allowed("192.168.1.5") and allowed("10.0.0.2") and allowed("127.0.0.1")
    assert not allowed("8.8.8.8")


class Feeder:
    """Keeps pushing fresh frames into a selected fake camera so /video has something to stream."""
    def __init__(self, opener, name):
        self.stop = threading.Event()
        r = opener.readers[name]

        def run():
            i = 0
            while not self.stop.wait(0.02):
                i += 1
                r.push(img(320, 240), float(i))
        threading.Thread(target=run, daemon=True).start()


@pytest.fixture
def server():
    import time
    p, opener, link, factory, _ = make(Clock())
    p.clock = time.monotonic
    srv = serve(p, port=0, host="127.0.0.1")
    feeders = []
    yield srv, p, opener, feeders
    for f in feeders:
        f.stop.set()
    srv.shutdown()
    srv.server_close()


def request(srv, method, path, body=None):
    c = http.client.HTTPConnection("127.0.0.1", srv.server_address[1], timeout=5)
    c.request(method, path, body=body, headers={"Content-Type": "application/json"} if body else {})
    r = c.getresponse()
    data = r.read()
    c.close()
    return r.status, data


def post(srv, action):
    return request(srv, "POST", "/action", json.dumps({"action": action}))


def test_page_status_and_action(server):
    srv, *_ = server
    status, page = request(srv, "GET", "/")
    assert status == 200 and b"<img" in page
    assert post(srv, "camera:a")[0] == 200
    status, data = request(srv, "GET", "/status")
    assert status == 200 and json.loads(data)["cameras"][0]["selected"] is True


def test_bad_actions_rejected(server):
    srv, *_ = server
    before = request(srv, "GET", "/status")[1]
    assert request(srv, "POST", "/action", "not json")[0] == 400
    status, data = post(srv, "camera:zzz")
    assert status == 400 and "error" in json.loads(data)
    assert request(srv, "GET", "/status")[1] == before


def read_part(sock_file):
    """Read until one whole JPEG part has arrived; returns its bytes."""
    buf = b""
    while b"\xff\xd9" not in buf:
        chunk = sock_file.read1(4096)
        if not chunk:
            break
        buf += chunk
    return buf


def open_video(srv):
    s = socket.create_connection(("127.0.0.1", srv.server_address[1]), timeout=5)
    s.sendall(b"GET /video HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
    return s, s.makefile("rb")


def test_video_streams_jpeg_parts(server):
    srv, p, opener, feeders = server
    post(srv, "camera:a")
    feeders.append(Feeder(opener, "a"))
    s, f = open_video(srv)
    data = read_part(f)
    s.close()
    head = data.split(b"\r\n\r\n", 1)[0].lower()
    assert b"content-type: multipart/x-mixed-replace" in head
    assert b"\xff\xd8" in data


def test_video_client_disconnect_is_harmless(server):
    srv, p, opener, feeders = server
    post(srv, "camera:a")
    feeders.append(Feeder(opener, "a"))
    s, f = open_video(srv)
    read_part(f)
    f.close()
    s.close()
    import time
    time.sleep(0.2)
    assert request(srv, "GET", "/status")[0] == 200


def test_two_video_clients_one_camera(server):
    srv, p, opener, feeders = server
    post(srv, "camera:a")
    feeders.append(Feeder(opener, "a"))
    clients = [open_video(srv) for _ in range(2)]
    for s, f in clients:
        assert b"\xff\xd8" in read_part(f)
        s.close()
    assert opener.log == [("open", "a")]


def test_forbidden_client(server, monkeypatch):
    srv, *_ = server
    monkeypatch.setattr(panel_mod, "allowed", lambda ip: False)
    assert request(srv, "GET", "/status")[0] == 403


def test_status_sent_to_headset_twice_a_second():
    p, _, link, _, clock = make()
    for i in range(20):
        clock.t = i * 0.1
        p.tick()
    assert 4 <= len(link.sent) <= 5 and link.sent[-1]["text"] == "pick a camera"  # the headset must not think the PC is off
    assert link.sent[-1]["guide"]["step"] == 1 and "Pick a camera" in link.sent[-1]["guide"]["say"]
    link.sent.clear()
    p.act("camera:a")
    for i in range(20):
        clock.t = 10 + i * 0.1
        p.tick()
    sent = [m for m in link.sent if m["type"] == "status"]
    assert 4 <= len(sent) <= 5
    assert all(m["text"].endswith(p.status()["text"]) for m in sent)  # prefixed while the camera isn't live


# --- review fixes ---
def test_reselecting_current_step_keeps_progress():
    p, _, _, factory, _ = make()
    p.act("camera:a")
    step = p.step
    assert p.act("step:fake") is None
    assert p.step is step and factory.calls == ["a"]


def test_reselecting_blocked_step_rebuilds_it():
    p, _, _, factory, _ = make()
    p.act("camera:a")
    p.step.blocked = "needs lens calibration first"
    p.act("step:fake")
    assert factory.calls == ["a", "a"]


def test_headset_status_says_camera_offline():
    p, opener, link, _, clock = make()
    p.act("camera:a")
    clock.t = 31
    p.tick()
    assert link.sent[-1]["text"] == "camera offline (no frame for 31 s) | fake on a"
    opener.readers["a"].push(img(), 40)
    clock.t = 40
    p.tick()
    assert link.sent[-1]["text"] == "fake on a"


class BrokenStep(FakeStep):
    def on_frame(self, frame, t):
        raise RuntimeError("model fell over")


def test_step_error_shown_and_panel_keeps_running():
    p, opener, link, _, clock = make()
    p.factories["fake"] = BrokenStep
    p.act("camera:a")
    opener.readers["a"].push(img(), 0.0)
    assert p.tick() is True
    assert "model fell over" in p.status()["text"]


def test_failed_step_build_leaves_state_consistent():
    p, *_ = make()
    p.act("camera:a")
    step = p.step

    def boom(cam):
        raise ValueError("corrupt calib json")
    p.factories["other"] = boom
    err = p.act("step:other")
    assert "corrupt calib json" in err
    assert p.status()["step"] == "fake" and p.step is step


def test_failed_camera_open_can_be_retried():
    p, opener, *_ = make()
    real = p.open_reader
    p.open_reader = lambda name: (_ for _ in ()).throw(OSError("no stream"))
    assert "no stream" in p.act("camera:a")
    assert not any(c["selected"] for c in p.status()["cameras"]) and "no stream" in p.status()["text"]
    p.open_reader = real
    assert p.act("camera:a") is None and opener.log == [("open", "a")]


def test_foreign_host_and_origin_rejected(server):
    srv, *_ = server
    port = srv.server_address[1]
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    c.request("GET", "/status", headers={"Host": f"evil.example:{port}"})
    assert c.getresponse().status == 403  # DNS rebinding: a website's name pointing at this PC
    c.close()
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    c.request("POST", "/action", body=json.dumps({"action": "camera:a"}),
              headers={"Origin": "http://evil.example", "Content-Type": "text/plain"})
    assert c.getresponse().status == 403  # another site's page posting to the panel
    c.close()
    assert request(srv, "GET", "/status")[0] == 200


# --- room scan hooks ---
class ScanFake(FakeStep):
    scanning = True

    def __init__(self, camera):
        super().__init__(camera)
        self.got, self.err, self.closed = [], None, 0

    def submit(self, meta, jpeg):
        self.got.append((meta, jpeg))
        return self.err

    def close(self):
        self.closed += 1


def test_step_replaced_is_closed():
    p, *_ = make()
    p.factories["fake"] = p.factories["other"] = ScanFake
    p.act("camera:a")
    first = p.step
    p.act("step:other")
    assert first.closed == 1
    second = p.step
    p.act("camera:b")
    assert second.closed == 1
    third = p.step
    p.close()
    assert third.closed == 1


def post_frame(srv, headers, body=b"jpeg"):
    c = http.client.HTTPConnection("127.0.0.1", srv.server_address[1], timeout=5)
    c.request("POST", "/scan/frame", body=body, headers=headers)
    r = c.getresponse()
    data = r.read()
    c.close()
    return r.status, json.loads(data)


def test_scan_frame_upload(server):
    srv, p, *_ = server
    assert post_frame(srv, {"X-Frame": "{}"}) == (400, {"error": "scan step not active"})
    p.factories["fake"] = ScanFake
    post(srv, "camera:a")
    assert post_frame(srv, {"X-Frame": json.dumps({"seq": 3})}) == (200, {"ok": True})
    assert p.step.got == [({"seq": 3}, b"jpeg")]
    p.step.err = "busy"
    assert post_frame(srv, {"X-Frame": "{}"}) == (400, {"error": "busy"})


def test_scan_frame_rejects_oversize_and_bad_header(server):
    srv, p, *_ = server
    p.factories["fake"] = ScanFake
    post(srv, "camera:a")
    s = socket.create_connection(("127.0.0.1", srv.server_address[1]), timeout=5)
    s.sendall(b"POST /scan/frame HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Frame: {}\r\nContent-Length: 5000000\r\n\r\n")
    assert s.recv(4096).startswith(b"HTTP/1.0 413")  # answered before any body was sent
    s.close()
    for h in ("", "X-Frame: not json\r\n", "X-Frame: [1]\r\n"):  # headers only: refused before any body is read
        s = socket.create_connection(("127.0.0.1", srv.server_address[1]), timeout=5)
        s.sendall(b"POST /scan/frame HTTP/1.1\r\nHost: 127.0.0.1\r\n" + h.encode() + b"Content-Length: 4\r\n\r\n")
        assert s.recv(4096).startswith(b"HTTP/1.0 400")
        s.close()
    assert p.step.got == []


def test_scan_frame_with_empty_body_is_refused(server, tmp_path):
    from eagleeye.steps import ScanStep
    from test_headcam import quest_meta
    srv, p, *_ = server
    p.factories["fake"] = lambda camera: ScanStep(camera, None, [camera], scan_root=tmp_path / "scans")
    post(srv, "camera:a")
    p.step.act("scan:start")
    meta, jpeg = quest_meta()
    h = {"X-Frame": json.dumps(meta)}
    status, body = post_frame(srv, h, body=b"")  # a valid header with no image: decoding must not crash the handler
    assert status == 400 and "bad frame" in body["error"]
    assert post_frame(srv, h, body=jpeg) == (200, {"ok": True})
    p.step.close()


def test_headset_status_carries_scan_flag():
    p, _, link, *_ = make()
    p.act("camera:a")
    p.tick()
    assert link.sent[-1]["scan"] is False
    p.factories["fake"] = ScanFake
    p.act("camera:b")
    p.clock.t += 1
    p.tick()
    assert link.sent[-1]["scan"] is True


def test_grab_still_returns_a_frame_and_closes_the_stream():
    opener, frame = Opener(Clock()), np.zeros((4, 4, 3), np.uint8)

    def open_with_frame(name):
        r = opener(name)
        r.push(frame, 1.0)
        return r
    assert grab_still(open_with_frame, "a") is frame
    assert grab_still(opener, "b", timeout=0.0) is None
    assert opener.log == [("open", "a"), ("stop", "a"), ("open", "b"), ("stop", "b")]


# --- scan view endpoints ---
class ScanViewFake(ScanFake):
    def scan_state(self):
        return {"scanning": True, "cameras": [{"name": "a"}]}

    def points_since(self, n):
        return {"start": n, "xyz": [], "rgb": []}

    def still_jpeg(self, camera):
        return b"\xff\xd8still" if camera == "a" else None

    best_jpeg = still_jpeg


def test_scan_endpoints(server):
    srv, p, *_ = server
    p.factories["fake"] = ScanViewFake
    post(srv, "camera:a")
    status, data = request(srv, "GET", "/scan/state")
    assert status == 200 and json.loads(data)["cameras"] == [{"name": "a"}]
    assert json.loads(request(srv, "GET", "/scan/points?since=7")[1])["start"] == 7
    for path in ("/scan/points", "/scan/points?since=x", "/scan/points?since=-1"):
        assert request(srv, "GET", path)[0] == 400
    for kind in ("still", "best"):
        c = http.client.HTTPConnection("127.0.0.1", srv.server_address[1], timeout=5)
        c.request("GET", f"/scan/{kind}/a.jpg?123")
        r = c.getresponse()
        assert r.status == 200 and r.getheader("Content-Type") == "image/jpeg" and r.read() == b"\xff\xd8still"
        c.close()
        assert request(srv, "GET", f"/scan/{kind}/zzz.jpg")[0] == 404  # unknown camera
        assert request(srv, "GET", f"/scan/{kind}/b.jpg")[0] == 404  # known camera, no image yet


def test_scan_endpoints_need_scan_step(server):
    srv, *_ = server
    for path in ("/scan/state", "/scan/points?since=0", "/scan/still/a.jpg", "/scan/best/a.jpg"):
        assert request(srv, "GET", path) == (404, b'{"error": "scan step not active"}')  # no step yet
    post(srv, "camera:a")
    assert request(srv, "GET", "/scan/state") == (404, b'{"error": "scan step not active"}')  # another step
    assert request(srv, "GET", "/scan/nope")[0] == 404


def test_page_has_scan_view(server):
    srv, *_ = server
    page = request(srv, "GET", "/")[1]
    assert b'id="scan"' in page and b"/scan/state" in page and b"/scan/points" in page
    assert b'id="view"' in page and b'"/scene"' in page and b"/scene/points" in page


class CareFake:
    def __init__(self):
        self.camera, self.got, self.frames, self.poses, self.placed, self.note, self.closed = None, [], 0, 0, None, "", False

    def watch(self, camera):
        self.camera = camera

    def on_frame(self, frame):
        self.frames += 1

    def on_headset(self):
        self.poses += 1

    def on_floor(self, y):
        self.floor = y

    def wants_photo(self):
        return self.camera is not None

    def submit(self, meta, jpeg):
        self.got.append((meta, jpeg))
        return None

    def take_placed(self):
        cam, self.placed = self.placed, None
        return cam

    def close(self):
        self.closed = True


class WatchedStep(FakeStep):
    watched = True
    renewed = 0

    def recalibrated(self):
        self.renewed += 1


def cared():
    p, opener, link, _, clock = make()
    p.caretaker, p.factories["fake"] = CareFake(), WatchedStep
    p.act("camera:a")
    return p, opener, link, clock


def test_photo_goes_to_the_caretaker_unless_scanning():
    p, *_ = cared()
    assert p.scan_frame({"seq": 1}, b"x") is None and p.caretaker.got == [({"seq": 1}, b"x")]
    p.factories["other"] = ScanFake
    p.act("step:other")
    p.scan_frame({"seq": 2}, b"y")
    assert len(p.caretaker.got) == 1 and p.caretaker.camera is None


def test_status_asks_for_a_photo_only_on_watched_steps():
    p, _, link, clock = cared()
    p.tick()
    assert link.sent[-1]["photo"] is True and p.caretaker.camera == "a"
    p.act("step:other")
    clock.t += 1
    p.tick()
    assert link.sent[-1]["photo"] is False and p.caretaker.camera is None


def test_caretaker_sees_frames_and_poses():
    p, opener, link, _ = cared()
    link.inbox = [HeadsetPose(0.0, np.zeros(3), np.eye(3))]
    opener.readers["a"].push(img(), 1.0)
    assert p.tick() and (p.caretaker.frames, p.caretaker.poses) == (1, 1)


def test_floor_press_goes_to_the_caretaker():
    p, _, link, _ = cared()
    link.inbox = [Touch(0.0, "floor", np.array([1.0, 0.02, 3.0]))]
    p.tick()
    assert p.caretaker.floor == 0.02


def test_step_is_recalibrated_after_a_placement():
    p, opener, *_ = cared()
    p.caretaker.placed = "a"
    opener.readers["a"].push(img(), 1.0)
    p.tick()
    assert p.step.renewed == 1
    p.caretaker.placed = "b"  # finished after a switch: the step that shows camera a has nothing to reload
    opener.readers["a"].push(img(), 2.0)
    p.tick()
    assert p.step.renewed == 1


def test_note_is_shown_on_page_and_headset():
    p, _, link, _ = cared()
    p.caretaker.note = "camera moved 10 cm, turned 10°, fixed"
    p.tick()
    assert p.status()["text"] == "fake on a | camera moved 10 cm, turned 10°, fixed"
    assert p.status()["text"] in link.sent[-1]["text"]
    assert p.status()["note"] == link.sent[-1]["note"] == p.caretaker.note


def test_close_stops_the_caretaker():
    p, *_ = cared()
    p.close()
    assert p.caretaker.closed


def test_live_accuracy_and_track_are_watched():
    from eagleeye.steps import AccuracyStep, LensStep, LiveStep, PoseStep, ScanStep, TrackStep
    assert [s.watched for s in (LiveStep, AccuracyStep, TrackStep, LensStep, PoseStep, ScanStep)] == [True] * 3 + [False] * 3


# --- setup guide ---
class ScanStub(FakeStep):
    name, label = "scan", "Scan"

    def guide(self):
        return {"step": 3, "foot": "12 photos"}

    def dots(self):
        return {"type": "dots", "at": 0}


def test_guide_and_dots_go_to_the_headset():
    p, _, link, _, clock = make()
    p.factories["scan"] = ScanStub
    p.act("camera:a")
    p.tick()
    assert link.sent[-1]["guide"] is None and not any(m["type"] == "dots" for m in link.sent)
    p.act("step:scan")
    link.sent.clear()
    for i in range(20):
        clock.t = 10 + i * 0.05
        p.tick()
    assert next(m for m in link.sent if m["type"] == "status")["guide"]["step"] == 3
    assert 8 <= sum(m["type"] == "dots" for m in link.sent) <= 11


def test_y_opens_the_room_scan_but_does_not_start_it():
    p, _, link, _, clock = make()
    p.factories["scan"] = ScanStub
    p.act("camera:a")
    link.inbox = [ScanToggle(0.0)]
    p.tick()
    assert p.step_name == "fake"  # a calibration in progress must not be lost to a stray press
    p.step.watched = True
    link.inbox = [ScanToggle(0.0)]
    p.tick()
    assert p.step_name == "scan" and p.step.seen == []
    link.inbox = [ScanToggle(0.0)]
    p.tick()
    assert len(p.step.seen) == 1


class SceneFake:
    def state(self):
        return {"room": {"id": "r", "points": 0, "floor_y": None}, "cameras": [{"name": "a", "cone": None}]}

    def points_since(self, n):
        return {"id": "r", "start": n, "xyz": [], "rgb": []}


def test_live_scene_has_anchor_headset_and_trail():
    p, _, link, _, clock = make()
    s = p.scene_live()
    assert s["headset"] is None and s["selected"] is None and s["boxes"] == []
    assert s["anchor"] == [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, -1]]  # blue is forward, as in the headset
    for x in (0.0, 0.01, 1.0):  # a centimetre is not worth a point of the trail
        link.inbox.append(HeadsetPose(clock(), np.array([x, 1.6, 0]), np.eye(3)))
    p.tick()
    clock.t = 5.0
    h = p.scene_live()["headset"]
    assert h["pos"] == [1, 1.6, 0] and h["forward"] == [0, 0, -1] and h["age"] == 5.0
    assert h["trail"] == [[0, 1.6, 0], [1, 1.6, 0]]


def test_live_scene_anchor_follows_a_correction():
    p, _, link, *_ = make()
    link.fix = Fix(np.pi / 2, np.array([1.0, 0, 0]))
    np.testing.assert_allclose(p.scene_live()["anchor"], [[1, 0, 0], [1, 0, -1], [1, 1, 0], [0, 0, 0]], atol=1e-3)


def test_live_scene_boxes_only_while_the_camera_is_live():
    p, opener, _, _, clock = make()
    p.act("camera:a")
    p.step.boxes = [("person", 0.9, np.array([1.0, 0, 2]), np.array([0.5, 1.7, 0.4]))]
    assert p.scene_live()["boxes"] == []
    opener.readers["a"].push(img(), 0.0)
    p.tick()
    s = p.scene_live()
    assert s["boxes"] == [{"label": "person", "pos": [1, 0, 2], "size": [0.5, 1.7, 0.4]}] and s["selected"] == "a"
    clock.t = 60.0
    assert p.scene_live()["boxes"] == []


def test_scene_endpoints(server):
    srv, p, *_ = server
    p.scene = SceneFake()
    status, data = request(srv, "GET", "/scene")
    s = json.loads(data)
    assert status == 200 and s["room"]["id"] == "r" and s["cameras"][0]["name"] == "a" and s["headset"] is None
    assert json.loads(request(srv, "GET", "/scene/points?since=7")[1])["start"] == 7
    for path in ("/scene/points", "/scene/points?since=x", "/scene/points?since=-1"):
        assert request(srv, "GET", path)[0] == 400


# --- a step that uses several cameras ---
class SeveralStep(FakeStep):
    name, label, cameras = "several", "Several", ("a", "b")

    def __init__(self, camera):
        super().__init__(camera)
        self.got, self.bad, self.closed, self.rounds, self.no_rounds = [], set(), False, [], False

    def _take(self, camera):
        if camera in self.bad:
            raise ValueError("no luck")
        self.got.append(camera)
        self.boxes = [("person 1", 0.9, np.zeros(3), (0.5, 1.7, 0.5))]

    def together(self, pictures):
        self.rounds.append([camera for camera, _, _ in pictures])
        if self.no_rounds:
            raise ValueError("no room for so many")

    def on_frame(self, frame, t):
        self._take(self.camera)
        return frame

    def on_other(self, camera, frame, t):
        assert camera != self.camera
        self._take(camera)

    def show(self, camera):
        self.camera = camera
        return True

    def close(self):
        self.closed = True


def several(start=("camera:a", "step:several")):
    clock = Clock()
    opener, link = Opener(clock), FakeLink()
    p = Panel(["a", "b", "c"], opener, link, {"fake": StepFactory(), "several": SeveralStep}, clock=clock)
    for action in start:
        assert p.act(action) is None
    return p, opener, clock


def push(opener, clock, *names):
    clock.t += 0.1
    for name in names:
        opener.readers[name].push(img(64, 36), clock.t)


def open_now(log):
    """Cameras open after these events; fails if one was opened twice or closed while not open."""
    held = []
    for what, name in log:
        assert (name in held) == (what == "stop")
        held.remove(name) if what == "stop" else held.append(name)
    return sorted(held)


def test_step_opens_the_cameras_it_uses():
    _, opener, _ = several()
    assert opener.log == [("open", "a"), ("open", "b")]


def test_showing_another_camera_keeps_every_reader_and_the_step():
    p, opener, clock = several()
    step, before = p.step, list(opener.log)
    assert p.act("camera:b") is None
    assert opener.log == before and p.step is step and step.camera == "b" and p.reader is opener.readers["b"]
    push(opener, clock, "b")
    assert p.jpeg() is None and p.tick() is True and p.jpeg()[0] == 1


def test_leaving_the_step_closes_the_others():
    p, opener, _ = several()
    step = p.step
    p.act("step:fake")
    assert open_now(opener.log) == ["a"] and step.closed


def test_shown_camera_the_step_does_not_use_stays_open_beside_the_others():
    p, opener, _ = several(("camera:c", "step:several"))
    assert open_now(opener.log) == ["a", "b", "c"]
    p.act("camera:a")
    assert open_now(opener.log) == ["a", "b"]


def test_never_two_readers_for_one_camera():
    rng = np.random.default_rng(0)
    p, opener, _ = several(())
    for action in rng.choice(["camera:a", "camera:b", "camera:c", "step:several", "step:fake"], 200):
        p.act(str(action))
        want = {p.camera} - {None} | ({"a", "b"} if p.camera and p.step_name == "several" else set())
        assert open_now(opener.log) == sorted(want)


def test_new_pictures_of_all_cameras_are_handled_in_one_round():
    p, opener, clock = several()
    for _ in range(10):
        push(opener, clock, "a", "b")
        assert p.tick() is True
    assert p.step.got == ["a", "b"] * 10 and p.step.rounds == [["a", "b"]] * 10
    assert p.tick() is False


def test_a_round_that_fails_still_handles_each_picture():
    p, opener, clock = several()
    p.step.no_rounds, p.step.bad = True, {"b"}
    push(opener, clock, "a", "b")
    assert p.tick() is True
    assert p.step.got == ["a"] and "b: ValueError('no luck')" in p.status()["text"]


def test_frozen_camera_costs_the_others_nothing():
    p, opener, clock = several()
    push(opener, clock, "b")
    p.tick()
    for _ in range(10):
        push(opener, clock, "a")
        assert p.tick() is True
    assert p.step.got == ["b"] + ["a"] * 10


def test_only_the_shown_camera_becomes_the_video():
    p, opener, clock = several()
    push(opener, clock, "b")
    assert p.tick() is True and p.jpeg() is None


def test_error_in_one_camera_is_shown_and_the_rest_goes_on():
    p, opener, clock = several()
    p.step.bad = {"b"}
    for _ in range(6):
        push(opener, clock, "a", "b")
        p.tick()
    assert p.step.got == ["a"] * 6 and "b" in p.status()["text"] and "no luck" in p.status()["text"]
    p.step.bad = set()
    for _ in range(2):
        push(opener, clock, "a", "b")
        p.tick()
    assert p.status()["text"] == "fake on a"


def test_camera_that_does_not_open_leaves_the_others_running():
    clock = Clock()
    opener = Opener(clock)

    def open_reader(name):
        if name == "b":
            raise OSError("gone")
        return opener(name)
    p = Panel(["a", "b"], open_reader, FakeLink(), {"several": SeveralStep}, clock=clock)
    p.act("camera:a")
    assert "b" in p.status()["text"] and "gone" in p.status()["text"]
    push(opener, clock, "a")
    assert p.tick() is True and p.step.got == ["a"]


def test_boxes_stay_in_the_3d_view_while_any_camera_is_live():
    p, opener, clock = several()
    push(opener, clock, "a", "b")
    p.tick()
    clock.t += 5
    assert p.scene_live()["boxes"] == []
    push(opener, clock, "b")
    assert len(p.scene_live()["boxes"]) == 1


def test_boxes_leave_the_3d_view_when_only_an_unused_camera_is_live():
    p, opener, clock = several(("camera:c", "step:several"))
    p.step.on_frame = lambda frame, t: frame  # c has no place: its picture says nothing about the boxes
    push(opener, clock, "a", "c")
    p.tick(), p.tick()
    assert len(p.scene_live()["boxes"]) == 1
    clock.t += 5
    push(opener, clock, "c")
    assert p.scene_live()["boxes"] == []


def test_close_stops_every_reader():
    p, opener, _ = several()
    p.close()
    assert open_now(opener.log) == [] and p.tick() is False


def test_buttons_show_the_state_of_every_open_camera():
    p, opener, clock = several()
    push(opener, clock, "b")
    assert [c["state"] for c in p.status()["cameras"]] == ["connecting", "live", None]


def test_other_cameras_pictures_are_not_for_the_caretaker():
    class Care:
        note, frames = "", 0
        def watch(self, camera): pass
        def on_frame(self, frame): self.frames += 1
        def take_placed(self): return None
        def wants_photo(self): return False
    p, opener, clock = several()
    p.caretaker, p.step.watched = Care(), True
    for _ in range(4):
        push(opener, clock, "a", "b")
        p.tick()
    assert p.caretaker.frames == 4


def test_an_error_does_not_outlive_the_camera_it_was_about():
    p, opener, clock = several()
    p.step.bad = {"b"}
    push(opener, clock, "b")
    p.tick()
    p.act("step:fake")  # b closes
    p.step.act = lambda action: 1 / 0
    assert p.act("poke").startswith("error")
    push(opener, clock, "a")
    p.tick()
    assert p.status()["text"] == "fake on a"
