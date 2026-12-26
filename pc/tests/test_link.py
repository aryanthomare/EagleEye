import json
import socket
import time

import numpy as np
import pytest

from eagleeye.fix import Fix
from eagleeye.geometry import unity_quat_to_house_R
from eagleeye.link import HeadsetLink, HeadsetPose, ScanToggle, Touch, objects_message


@pytest.fixture
def headset():
    """A fake headset: a UDP socket that both sends to the link and receives its replies."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(("127.0.0.1", 0))
    s.settimeout(1.0)
    yield s
    s.close()


@pytest.fixture
def link(headset):
    l = HeadsetLink(listen_port=0, send_port=headset.getsockname()[1])
    yield l
    l.close()


def send(sock, link, payload):
    sock.sendto(payload if isinstance(payload, bytes) else json.dumps(payload).encode(), ("127.0.0.1", link.port))


def poll_until(link, n=1, timeout=1.0):
    got, end = [], time.monotonic() + timeout
    while len(got) < n and time.monotonic() < end:
        got += link.poll()
        time.sleep(0.005)
    return got


def test_pose_converted_to_house(headset, link):
    send(headset, link, {"type": "pose", "pos": [1, 2, 3], "rot": [0, 0, 0, 1]})
    [p] = poll_until(link)
    assert isinstance(p, HeadsetPose)
    assert np.allclose(p.pos, [1, 2, -3]) and np.allclose(p.R, np.eye(3))
    assert abs(p.t - time.monotonic()) < 1.0


def test_touch_parsed(headset, link):
    send(headset, link, {"type": "touch", "kind": "floor", "pos": [0, -0.2, 1]})
    [t] = poll_until(link)
    assert isinstance(t, Touch) and t.kind == "floor" and np.allclose(t.pos, [0, -0.2, -1])


def test_malformed_packet_ignored(headset, link):
    send(headset, link, b"\xff\x00junk")
    send(headset, link, {"type": "nope"})
    send(headset, link, {"type": "pose", "pos": [1, 2]})
    send(headset, link, {"type": "touch", "kind": "floor", "pos": [0, 0, 0]})
    got = poll_until(link, n=1)
    assert len(got) == 1 and isinstance(got[0], Touch)


def test_send_before_address_known_is_noop(headset, link):
    link.send({"type": "captured", "n": 1})
    headset.settimeout(0.1)
    with pytest.raises(socket.timeout):
        headset.recvfrom(4096)


def test_send_after_packet_reaches_headset(headset, link):
    send(headset, link, {"type": "pose", "pos": [0, 0, 0], "rot": [0, 0, 0, 1]})
    poll_until(link)
    link.send({"type": "captured", "n": 2})
    data, _ = headset.recvfrom(4096)
    assert json.loads(data) == {"type": "captured", "n": 2}


def test_objects_message_converts_to_unity():
    msg = objects_message([("potted plant", 0.8, np.array([1.0, 0.0, -2.0]), (0.4, 0.6, 0.4))],
                          {"err_m": 0.1, "jitter_m": None, "latency_s": 0.9})
    assert msg["type"] == "objects"
    [o] = msg["objects"]
    assert o["label"] == "potted plant" and o["score"] == 0.8
    assert o["pos"] == [1.0, 0.0, 2.0] and o["size"] == [0.4, 0.6, 0.4]
    assert msg["stats"] == {"err_m": 0.1, "jitter_m": None, "latency_s": 0.9}
    json.dumps(msg)  # serializable


def test_speed_is_sent_in_unity_axes():
    dets = [("person 1", 0.8, np.array([1.0, 0.0, -2.0]), (0.4, 1.7, 0.4))]
    assert objects_message(dets, {}, speeds=[np.array([1.0, -2.0])])["objects"][0]["vel"] == [1.0, 0.0, 2.0]
    assert "vel" not in objects_message(dets, {})["objects"][0]


def test_fix_turns_a_speed_but_does_not_shift_it(headset, link):
    link.fix = Fix(np.radians(30), np.array([0.25, 0.02, 0.165]))
    send(headset, link, {"type": "hello"})
    end = time.monotonic() + 1.0
    while link.headset_ip is None and time.monotonic() < end:
        link.poll()
    msg = objects_message([("person 1", 0.8, np.array([1.0, 0.0, -2.0]), (0.4, 1.7, 0.4))], {}, speeds=[np.array([1.0, 0.5])])
    before = json.dumps(msg)
    link.send(msg)
    got = json.loads(headset.recvfrom(4096)[0])["objects"][0]
    assert np.allclose(got["vel"], link.fix.R.T @ [1.0, 0.0, 0.5] * [1, 1, -1], atol=1e-3) and json.dumps(msg) == before


def test_scan_toggle_parsed(headset, link):
    send(headset, link, {"type": "scan", "action": "other"})
    send(headset, link, {"type": "scan", "action": "toggle"})
    [m] = poll_until(link)
    assert isinstance(m, ScanToggle)


def test_fix_applies_to_poses_touches_and_objects(headset, link):
    F = Fix(np.radians(30), np.array([0.25, 0.02, 0.165]))
    link.fix = F
    q = [0, np.sin(np.radians(10)), 0, np.cos(np.radians(10))]
    send(headset, link, {"type": "pose", "pos": [1, 1.6, 2], "rot": q})
    send(headset, link, {"type": "touch", "kind": "floor", "pos": [1, 0, 2]})
    pose, touch = poll_until(link, n=2)
    assert np.allclose(pose.pos, F.point([1, 1.6, -2])) and np.allclose(pose.R, F.R @ unity_quat_to_house_R(q))
    assert np.allclose(touch.pos, F.point([1, 0, -2]))

    p, v = np.array([1.0, 0.0, -2.0]), np.array([0.5, 2.0, 1.0])
    msg = objects_message([("person", 0.8, p, (0.4, 1.7, 0.4))], {}, view=[v])
    before = json.dumps(msg)
    link.send(msg)
    got = json.loads(headset.recvfrom(4096)[0])
    assert np.allclose(got["objects"][0]["pos"], F.back(p) * [1, 1, -1], atol=1e-3)
    assert np.allclose(got["view"][0], F.back(v) * [1, 1, -1], atol=1e-3)
    assert got["objects"][0]["size"] == [0.4, 1.7, 0.4] and json.dumps(msg) == before
    link.send({"type": "status", "text": "x", "scan": False})
    assert json.loads(headset.recvfrom(4096)[0]) == {"type": "status", "text": "x", "scan": False}


def test_hello_tells_where_the_headset_is(headset, link):
    """Before there is an anchor there are no poses, but the wearer needs the PC's guide."""
    send(headset, link, {"type": "hello"})
    end = time.monotonic() + 1.0
    while link.headset_ip is None and time.monotonic() < end:
        assert link.poll() == []
    link.send({"type": "status", "text": "x"})
    assert json.loads(headset.recv(65536))["text"] == "x"
