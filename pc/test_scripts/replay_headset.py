"""Plays the newest saved walkthrough to the control panel as if the headset were being worn, to try the page's 3D view
without it. Close the app on the headset first: the panel can't tell the two apart.

    cd pc
    python test_scripts/replay_headset.py          # with the panel running
"""
import json
import socket
import time

import numpy as np

from eagleeye.area import Area
from eagleeye.geometry import house_to_unity
from eagleeye.scanstore import area_root, load_poses, scan_root

STEP_S, HZ = 0.7, 30  # between two photos of the walk


def quat(forward) -> list[float]:
    """Unity (x, y, z, w) of a level head looking that way: turn, then tilt."""
    x, y, z = house_to_unity(forward)
    yaw, down = np.arctan2(x, z) / 2, np.arcsin(np.clip(-y, -1, 1)) / 2
    return [np.cos(yaw) * np.sin(down), np.sin(yaw) * np.cos(down), -np.sin(yaw) * np.sin(down), np.cos(yaw) * np.cos(down)]


def main():
    area = Area.current(area_root())
    if area is None:
        return print("no saved walk yet: do a Room scan first")
    walk = max(w.stem for w in (area.dir / "walks").glob("*.npz"))
    poses = load_poses(scan_root() / walk)[1]
    print(f"playing walk {walk}: {len(poses)} photos, {STEP_S * len(poses):.0f} s; Ctrl+C to stop")
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    n = round(STEP_S * HZ)
    try:
        for a, b in zip(poses, poses[1:]):
            for k in np.arange(n) / n:
                look = (1 - k) * a.forward + k * b.forward
                pos, rot = house_to_unity((1 - k) * a.center + k * b.center), quat(look / np.linalg.norm(look))
                sock.sendto(json.dumps({"type": "pose", "pos": pos.tolist(), "rot": [float(q) for q in rot]}).encode(),
                            ("127.0.0.1", 9001))
                time.sleep(1 / HZ)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
