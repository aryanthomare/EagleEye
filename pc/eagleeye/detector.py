"""Text-prompted detection behind a small interface (frame -> masks + labels), so SAM 3 can swap in later.

CLI: python -m eagleeye.detector --camera doorbell --prompt "potted plant"
"""
import argparse
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np


@dataclass
class Detection:
    label: str
    score: float
    mask: np.ndarray  # bool, H x W of the input frame
    box: tuple[float, float, float, float]


class Detector(Protocol):
    def set_prompts(self, prompts: list[str]) -> None: ...
    def detect(self, frame) -> list[Detection]: ...
    def detect_many(self, frames) -> list[list[Detection]]: ...


class YoloeDetector:
    def __init__(self, model="yoloe-26l-seg.pt", conf=0.25):
        from ultralytics import YOLOE
        self.model, self.conf, self.names = YOLOE(model), conf, []

    def set_prompts(self, prompts: list[str]) -> None:
        self.names = list(prompts)
        self.model.set_classes(self.names, self.model.get_text_pe(self.names))

    def detect(self, frame) -> list[Detection]:
        return self.detect_many([frame])[0]

    def detect_many(self, frames) -> list[list[Detection]]:
        """One list per picture. Three pictures at once take hardly longer than one."""
        out = [[] for _ in frames]
        for shape in {f.shape for f in frames}:  # mixed sizes would be scaled another way than each alone
            same = [i for i, f in enumerate(frames) if f.shape == shape]
            for i, r in zip(same, self.model.predict([frames[i] for i in same], conf=self.conf, verbose=False,
                                                     retina_masks=True)):
                out[i] = self._found(r, shape)
        return out

    def _found(self, r, shape) -> list[Detection]:
        if r.masks is None:
            return []
        h, w = shape[:2]
        out = []
        for m, cls, score, box in zip(r.masks.data.cpu().numpy(), r.boxes.cls.tolist(),
                                      r.boxes.conf.tolist(), r.boxes.xyxy.tolist()):
            if m.shape != (h, w):
                m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
            out.append(Detection(self.names[int(cls)], float(score), m > 0.5, tuple(box)))
        return out


SAM3_WEIGHTS = Path(__file__).resolve().parents[2] / "sam3.pt"  # gated on Hugging Face, kept at the repo root


class Sam3Detector:
    """SAM 3 text-prompted segmentation: far better recall than YOLOE on household objects, ~6 fps on an RTX 5080."""

    def __init__(self, model=SAM3_WEIGHTS, conf=0.6):  # first living-room frames: objects 0.69-0.97, false hits <= 0.54
        from ultralytics.models.sam import SAM3SemanticPredictor
        self.predictor = SAM3SemanticPredictor(overrides=dict(
            conf=conf, task="segment", mode="predict", model=str(model), half=True, verbose=False, save=False))
        self.names = []

    def set_prompts(self, prompts: list[str]) -> None:
        self.names = list(prompts)

    def detect(self, frame) -> list[Detection]:
        if not self.names:
            return []
        self.predictor.set_image(frame)
        r = self.predictor(text=self.names)[0]
        if r.masks is None:
            return []
        h, w = frame.shape[:2]
        out = []
        for m, cls, score, box in zip(r.masks.data.cpu().numpy(), r.boxes.cls.tolist(),
                                      r.boxes.conf.tolist(), r.boxes.xyxy.tolist()):
            if m.shape != (h, w):
                m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
            out.append(Detection(self.names[int(cls)], float(score), m > 0.5, tuple(box)))
        return out

    def detect_many(self, frames) -> list[list[Detection]]:
        return [self.detect(f) for f in frames]


def base_pixel(mask) -> tuple[float, float] | None:
    rows = np.flatnonzero(mask.any(axis=1))
    if rows.size == 0:
        return None
    v = rows[-1]
    return float(np.median(np.flatnonzero(mask[v]))), float(v)


def main():
    from eagleeye.stream import open_camera

    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", required=True)
    ap.add_argument("--prompt", required=True, action="append")
    ap.add_argument("--model", default="yoloe-26l-seg.pt")
    a = ap.parse_args()
    det = YoloeDetector(a.model)
    det.set_prompts(a.prompt)
    reader = open_camera(a.camera)
    n, t0, last = 0, time.monotonic(), None
    while cv2.waitKey(1) & 0xFF != ord("q"):
        got = reader.read()
        if got is None or got[1] == last:
            continue
        last = got[1]
        frame = got[0].copy()
        for d in det.detect(got[0]):
            frame[d.mask] = (0.5 * frame[d.mask] + [0, 100, 0]).astype(np.uint8)
            bp = base_pixel(d.mask)
            if bp:
                cv2.circle(frame, (int(bp[0]), int(bp[1])), 6, (0, 0, 255), -1)
            cv2.putText(frame, f"{d.label} {d.score:.2f}", (int(d.box[0]), int(d.box[1]) - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.imshow("detector", frame)
        n += 1
        if time.monotonic() - t0 >= 2:
            print(f"{n / (time.monotonic() - t0):.1f} fps")
            n, t0 = 0, time.monotonic()
    reader.stop()


if __name__ == "__main__":
    main()
