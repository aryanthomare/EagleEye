"""Every camera in cameras.json in one window, each tile labeled with its name.

    cd pc
    python test_scripts/show_streams.py      # q = quit
"""
import json
from pathlib import Path

import cv2
import numpy as np

from eagleeye.stream import open_camera

CAMERAS_JSON = Path(__file__).resolve().parents[1] / "cameras.json"
TW, TH, COLS = 480, 360, 3


def tile(frame, name):
    """Letterbox frame (or a placeholder) into a fixed TW x TH tile with a name bar."""
    t = np.zeros((TH, TW, 3), np.uint8)
    if frame is None:
        cv2.putText(t, "connecting / no video", (20, TH // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    else:
        s = min(TW / frame.shape[1], TH / frame.shape[0])
        f = cv2.resize(frame, (int(frame.shape[1] * s), int(frame.shape[0] * s)))
        y, x = (TH - f.shape[0]) // 2, (TW - f.shape[1]) // 2
        t[y:y + f.shape[0], x:x + f.shape[1]] = f
    cv2.rectangle(t, (0, 0), (TW, 30), (0, 0, 0), -1)
    cv2.putText(t, name, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    return t


def grid(tiles):
    tiles = tiles + [np.zeros_like(tiles[0])] * (-len(tiles) % COLS)
    return np.vstack([np.hstack(tiles[i:i + COLS]) for i in range(0, len(tiles), COLS)])


assert grid([tile(None, "a")] * 4).shape == (2 * TH, COLS * TW, 3)


def main():
    names = list(json.loads(CAMERAS_JSON.read_text()))
    readers = {n: open_camera(n, CAMERAS_JSON) for n in names}
    print(f"opening {len(names)} cameras: {', '.join(names)} (first frames can take ~15 s); q quits")
    while cv2.waitKey(30) & 0xFF != ord("q"):
        cv2.imshow("EagleEye streams", grid([tile((readers[n].read() or (None,))[0], n) for n in names]))
    for r in readers.values():
        r.stop()


if __name__ == "__main__":
    main()
