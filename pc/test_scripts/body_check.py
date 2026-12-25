"""Check the 3D body model on saved scan photos of a camera: how far does a person move when their legs are hidden?

    cd pc
    python test_scripts/body_check.py [--camera living_room]

Uses the real detector and body model (Windows PC with CUDA, NLF weights at the repo root) on <scan>/stills/<camera>.jpg.
Prints numbers only; no image is saved or shown.
"""
import argparse
import time

import cv2
import numpy as np

from eagleeye.body import BodyModel, place_body
from eagleeye.config import load_calib
from eagleeye.detector import YoloeDetector
from eagleeye.geometry import camera_center
from eagleeye.scanstore import scan_root
from eagleeye.steps import AccuracyStep

GREY = 110
WARM_UP, TIMED = 10, 60


class NoLink:
    def send(self, msg):
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", default="living_room")
    a = ap.parse_args()
    calib, model, det = load_calib(a.camera), BodyModel(), YoloeDetector()
    det.set_prompts(["person"])
    C, still = camera_center(calib), None
    for path in sorted(scan_root().glob(f"*/stills/{a.camera}.jpg")):
        img = cv2.imread(str(path))
        people = det.detect(img)
        if not people:
            print(f"{path.parent.parent.name}: nobody in the photo")
            continue
        still, d = img, max(people, key=lambda d: d.score)
        whole = model.estimate(img, [d.box], calib)[0]
        p = place_body(whole, d.mask, calib)
        print(f"{path.parent.parent.name}: {np.hypot(*(p.pos - C)[[0, 2]]):.2f} m away, feet "
              + ("not used" if p.sample is None else f"used, size correction {p.sample:.2f}"))
        for part, row in (("knees", whole.px[[4, 5], 1].min()), ("hips", whole.px[[1, 2], 1].max() + 10),
                          ("chest", whole.px[9, 1])):
            y, (x0, y0, x1, _) = int(row), d.box
            hidden, mask = img.copy(), d.mask.copy()
            hidden[y:, max(0, int(x0) - 30):int(x1) + 30] = GREY
            mask[y:] = False
            q = place_body(model.estimate(hidden, [(x0, y0, x1, y)], calib)[0], mask, calib, p.sample)
            print(f"  hidden below the {part:5s}: moves {np.linalg.norm((q.pos - p.pos)[[0, 2]]):.2f} m")
    if still is None:
        return
    step = AccuracyStep(a.camera, NoLink(), lambda: det, bodies=lambda: model)
    step.act("object:person")
    for i in range(WARM_UP + TIMED):
        if i == WARM_UP:
            t0 = time.perf_counter()
        step.on_frame(still, i / 15)
    print(f"Accuracy step with the detector and body model: {TIMED / (time.perf_counter() - t0):.1f} fps")


if __name__ == "__main__":
    main()
