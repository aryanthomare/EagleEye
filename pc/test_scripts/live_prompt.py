"""Live camera view with YOLOE text prompts you can change while it runs.

    cd pc
    python test_scripts/live_prompt.py                      # doorbell, prompt "person"
    python test_scripts/live_prompt.py --camera pan --prompt "chair, potted plant"

Type new prompts in this terminal (comma-separated) and press Enter; they apply on the next frame.
In the video window: q = quit.
"""
import argparse
import queue
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from eagleeye.detector import YoloeDetector, base_pixel
from eagleeye.stream import open_camera

CAMERAS_JSON = Path(__file__).resolve().parents[1] / "cameras.json"


def parse_prompts(line: str) -> list[str]:
    return [p.strip() for p in line.split(",") if p.strip()]


assert parse_prompts(" chair, potted plant ,, ") == ["chair", "potted plant"]


def read_prompts(q: queue.Queue):
    while True:
        try:
            line = input()
        except EOFError:
            return
        prompts = parse_prompts(line)
        if prompts:
            q.put(prompts)


def draw(frame, dets, prompts, fps):
    vis = frame.copy()
    for d in dets:
        vis[d.mask] = (0.5 * vis[d.mask] + [0, 110, 0]).astype(np.uint8)
        x1, y1, x2, y2 = (int(v) for v in d.box)
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 1)
        cv2.putText(vis, f"{d.label} {d.score:.2f}", (x1, max(14, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        bp = base_pixel(d.mask)
        if bp:
            cv2.circle(vis, (int(bp[0]), int(bp[1])), 4, (0, 0, 255), -1)
    cv2.rectangle(vis, (0, 0), (vis.shape[1], 24), (0, 0, 0), -1)
    cv2.putText(vis, f"{', '.join(prompts)} | {len(dets)} found | {fps:.0f} fps", (6, 17),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return vis


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", default="doorbell")
    ap.add_argument("--prompt", default="person", help="comma-separated")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--model", default="yoloe-26s-seg.pt")
    a = ap.parse_args()

    det = YoloeDetector(a.model, conf=a.conf)
    prompts = parse_prompts(a.prompt)
    det.set_prompts(prompts)
    reader = open_camera(a.camera, CAMERAS_JSON)
    q = queue.Queue()
    threading.Thread(target=read_prompts, args=(q,), daemon=True).start()
    print(f"prompts: {prompts}\ntype new prompts (comma-separated) + Enter; q in the video window quits")

    last, fps, t_prev = None, 0.0, time.monotonic()
    while True:
        while not q.empty():  # apply typed prompts between frames, never mid-detection
            prompts = q.get()
            det.set_prompts(prompts)
            print(f"prompts: {prompts}")
        got = reader.read()
        if got is not None and got[1] != last:
            last = got[1]
            dets = det.detect(got[0])
            now = time.monotonic()
            fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-3)
            t_prev = now
            cv2.imshow(f"live_prompt - {a.camera}", draw(got[0], dets, prompts, fps))
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    reader.stop()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
