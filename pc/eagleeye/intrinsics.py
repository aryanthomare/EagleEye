"""Lens calibration helpers for a ChArUco board (fisheye model); the capture runs in the panel's lens step.

CLI: python -m eagleeye.intrinsics --print-board board.png
Outdoors use a printed board, not a tablet: sunlight glares on the screen.
"""
import argparse

import cv2
import numpy as np

MIN_CORNERS = 8
MIN_VIEWS = 20


def make_board(square_m: float):
    return cv2.aruco.CharucoBoard((7, 5), square_m, square_m * 0.75,
                                  cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50))


def detect_charuco(gray, board):
    corners, ids, _, _ = cv2.aruco.CharucoDetector(board).detectBoard(gray)
    if ids is None or len(ids) < MIN_CORNERS:
        return None
    obj = board.getChessboardCorners()[ids.ravel()].reshape(-1, 1, 3).astype(np.float64)
    return obj, corners.reshape(-1, 1, 2).astype(np.float64)


AUTO_VIEWS, AUTO_MAX_VIEWS = 30, 45


class AutoCapture:
    """Hands-free: saves a view once the board is held still somewhere it hasn't been saved yet."""
    def __init__(self, still_frames=10, still_px=4.0, new_px=80.0):
        self.still_frames, self.still_px, self.new_px = still_frames, still_px, new_px
        self.prev, self.still, self.saved = None, 0, []  # saved: (centre px, size px)

    def update(self, img_pts) -> bool:
        if img_pts is None:
            self.prev, self.still = None, 0
            return False
        p = np.asarray(img_pts).reshape(-1, 2)
        c, s = p.mean(0), np.ptp(p, axis=0).max()
        moved = self.prev is None or np.linalg.norm(c - self.prev[0]) > self.still_px or abs(s - self.prev[1]) > self.still_px
        self.prev, self.still = (c, s), 0 if moved else self.still + 1
        if self.still < self.still_frames:
            return False
        if any(np.linalg.norm(c - c0) < self.new_px and abs(s / s0 - 1) < 0.25 for c0, s0 in self.saved):
            return False
        self.saved.append((c, s))
        return True


def missing_cells(centres, size) -> list[str]:
    """Which of the 3x3 image regions have no saved board centre yet."""
    names = [f"{r}-{c}" for r in ("top", "middle", "bottom") for c in ("left", "centre", "right")]
    hit = {int(min(y * 3 // size[1], 2)) * 3 + int(min(x * 3 // size[0], 2)) for x, y in centres}
    return [n for i, n in enumerate(names) if i not in hit]


def calibrate_fisheye(obj_list, img_list, image_size):
    K, D = np.zeros((3, 3)), np.zeros((4, 1))
    flags = cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC | cv2.fisheye.CALIB_FIX_SKEW
    crit = (cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 200, 1e-9)
    rms, K, D, _, _ = cv2.fisheye.calibrate(
        [np.asarray(o, np.float64) for o in obj_list], [np.asarray(i, np.float64) for i in img_list],
        tuple(image_size), K, D, flags=flags, criteria=crit)
    return K, D.ravel(), float(rms)


def main():
    ap = argparse.ArgumentParser(description="Write a printable ChArUco board (lens calibration runs in the panel).")
    ap.add_argument("--print-board", required=True, help="output PNG path")
    ap.add_argument("--square-m", type=float, default=0.03, help="square size in metres (K and D don't depend on it)")
    a = ap.parse_args()
    cv2.imwrite(a.print_board, make_board(a.square_m).generateImage((2100, 1500), marginSize=100))
    print(f"wrote {a.print_board}; print it flat or show it on a tablet")


if __name__ == "__main__":
    main()
