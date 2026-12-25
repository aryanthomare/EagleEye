"""Calibration pairs from the wearer: head keypoints <-> headset 3D position, ankles <-> ankle joint below it.

CLI (spike S3): python -m eagleeye.headpose --camera doorbell
"""
import argparse
import time

import numpy as np

from eagleeye.geometry import unity_to_house

NOSE, L_EAR, R_EAR, L_ANKLE, R_ANKLE = 0, 3, 4, 15, 16
ANKLE_H = 0.08  # height of the ankle joint above the floor, metres
# Head-local Unity metres from the headset's tracked center (starting values, tune on hardware).
EAR_MID_OFFSET = (0.0, -0.02, -0.08)
NOSE_OFFSET = (0.0, -0.06, 0.04)


class KeypointModel:
    def __init__(self, model="yolo26s-pose.pt", conf=0.5):
        from ultralytics import YOLO
        self.model, self.conf = YOLO(model), conf

    def detect(self, frame) -> list[np.ndarray]:
        r = self.model.predict(frame, conf=self.conf, verbose=False)[0]
        if r.keypoints is None or r.keypoints.data.numel() == 0:
            return []
        return list(r.keypoints.data.cpu().numpy())  # each (17, 3): u, v, conf


def head_pixel(kpts, min_conf=0.5):
    """(pixel, head-local offset) from both ears, else the nose; None if neither is confident."""
    if kpts[L_EAR, 2] >= min_conf and kpts[R_EAR, 2] >= min_conf:
        return (kpts[L_EAR, :2] + kpts[R_EAR, :2]) / 2, EAR_MID_OFFSET
    if kpts[NOSE, 2] >= min_conf:
        return kpts[NOSE, :2].copy(), NOSE_OFFSET
    return None


def head_pair(kpts, pose, min_conf=0.5):
    hp = head_pixel(kpts, min_conf)
    if hp is None:
        return None
    px, offset = hp
    return px, pose.pos + pose.R @ unity_to_house(offset)


def ankle_pair(kpts, pose, floor_y, min_conf=0.5):
    if kpts[L_ANKLE, 2] < min_conf or kpts[R_ANKLE, 2] < min_conf:
        return None
    return (kpts[L_ANKLE, :2] + kpts[R_ANKLE, :2]) / 2, np.array([pose.pos[0], floor_y + ANKLE_H, pose.pos[2]])


def single_person(people):
    return people[0] if len(people) == 1 else None  # >1 person: can't tell which head is the wearer


def main():
    from eagleeye.stream import open_camera

    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", required=True)
    ap.add_argument("--seconds", type=float, default=60)
    a = ap.parse_args()
    model = KeypointModel()
    reader = open_camera(a.camera)
    frames = usable = 0
    last, end = None, time.monotonic() + a.seconds
    while time.monotonic() < end:
        got = reader.read()
        if got is None or got[1] == last:
            time.sleep(0.005)
            continue
        last = got[1]
        frames += 1
        k = single_person(model.detect(got[0]))
        usable += k is not None and head_pixel(k) is not None
    reader.stop()
    print(f"usable head pixel in {usable}/{frames} frames = {usable / max(frames, 1):.0%} (pass >= 80%)")


if __name__ == "__main__":
    main()
