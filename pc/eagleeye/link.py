"""UDP JSON link with the Quest app. Unity coordinates on the wire, house frame in Python."""
import json
import socket
import time
from dataclasses import dataclass

import numpy as np

from eagleeye.fix import Fix
from eagleeye.geometry import house_to_unity, unity_quat_to_house_R, unity_to_house


@dataclass
class HeadsetPose:
    t: float          # PC arrival time, time.monotonic()
    pos: np.ndarray   # house frame
    R: np.ndarray     # head-to-house rotation


@dataclass
class Touch:
    t: float
    kind: str         # "floor" | "truth"
    pos: np.ndarray   # house frame


@dataclass
class ScanToggle:
    t: float          # the headset asked to start or finish a room scan


def _vec(v, n):
    a = np.asarray(v, dtype=float)
    if a.shape != (n,) or not np.isfinite(a).all():
        raise ValueError("bad vector")
    return a


class HeadsetLink:
    """Callers only see the room map's frame: `fix` takes the headset's anchor to it, both ways."""

    def __init__(self, listen_port=9001, send_port=9002):
        self.send_port = send_port
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("0.0.0.0", listen_port))
        self.sock.setblocking(False)
        self.port = self.sock.getsockname()[1]
        self.headset_ip = None
        self.fix = Fix()

    def poll(self) -> list:
        out = []
        while True:
            try:
                data, (ip, _) = self.sock.recvfrom(65536)
            except BlockingIOError:
                return out
            except ConnectionResetError:  # Windows reports an earlier unreachable send here
                continue
            try:
                msg = json.loads(data)
                t = time.monotonic()
                if msg["type"] == "pose":
                    out.append(HeadsetPose(t, self.fix.point(unity_to_house(_vec(msg["pos"], 3))),
                                           self.fix.R @ unity_quat_to_house_R(_vec(msg["rot"], 4))))
                elif msg["type"] == "touch" and msg["kind"] in ("floor", "truth"):
                    out.append(Touch(t, msg["kind"], self.fix.point(unity_to_house(_vec(msg["pos"], 3)))))
                elif msg["type"] == "scan" and msg["action"] == "toggle":
                    out.append(ScanToggle(t))
                elif msg["type"] == "hello":  # no anchor yet, so no poses: only its address is news
                    pass
                else:
                    continue
                self.headset_ip = ip
            except (ValueError, KeyError, TypeError):
                continue  # malformed packet from the network: drop it

    def _to_anchor(self, p) -> list[float]:
        return house_to_unity(self.fix.back(unity_to_house(p))).round(4).tolist()

    def _turned(self, o: dict) -> dict:
        """The object with its place, and its speed if it has one, as the anchor sees them."""
        out = o | {"pos": self._to_anchor(o["pos"])}
        if "vel" in o:
            out["vel"] = house_to_unity(self.fix.R.T @ unity_to_house(o["vel"])).round(4).tolist()
        return out

    def send(self, msg: dict) -> None:
        if self.headset_ip is not None:
            if msg["type"] == "objects":
                # shortcut: boxes are not turned by the fix, a few cm at 5 deg; send the yaw when anchors can be far off
                msg = msg | {"objects": [self._turned(o) for o in msg["objects"]],
                             "view": [self._to_anchor(p) for p in msg["view"]]}
            self.sock.sendto(json.dumps(msg).encode(), (self.headset_ip, self.send_port))

    def close(self):
        self.sock.close()


def objects_message(dets, stats: dict, view=(), speeds=None) -> dict:
    """dets: (label, score, base-center position in house frame, (w, h, d) size). view: placement.view_outline of the
    camera; millimetres, to keep the packet small. speeds: (x, z) in m/s per box, for the headset to move it on with."""
    objects = [{"label": l, "score": float(s), "pos": house_to_unity(p).tolist(), "size": [float(x) for x in size]}
               for l, s, p, size in dets]
    for o, (x, z) in zip(objects, () if speeds is None else speeds):
        o["vel"] = house_to_unity(np.array([x, 0.0, z])).tolist()
    return {
        "type": "objects",
        "objects": objects,
        "stats": stats,
        "view": [house_to_unity(p).round(3).tolist() for p in view],
    }


if __name__ == "__main__":
    # Spike S1/S2 tool: prints pose rate, the largest gap between poses, and every touch (house frame).
    link = HeadsetLink()
    print(f"listening on udp {link.port}")
    n, worst_gap, last_t, t0 = 0, 0.0, None, time.monotonic()
    try:
        while True:
            for m in link.poll():
                if isinstance(m, HeadsetPose):
                    if last_t is not None:
                        worst_gap = max(worst_gap, m.t - last_t)
                    last_t, n = m.t, n + 1
                else:
                    print(f"touch {m.kind}: {np.round(m.pos, 3)}")
            if time.monotonic() - t0 >= 2:
                print(f"{n / (time.monotonic() - t0):.0f} poses/s | worst gap {worst_gap:.2f} s")
                n, t0 = 0, time.monotonic()
            time.sleep(0.002)
    except KeyboardInterrupt:
        link.close()
