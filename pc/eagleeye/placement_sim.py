"""Simulated room: how far off are people and objects placed when part of them is hidden? No camera or headset needed.

    python -m eagleeye.placement_sim [--camera living_room] [--no-body] [--check] [--save FILE]

Runs the real Accuracy step with a fake detector and fake pose and body models on made-up people and chairs, and prints the error
per case. The scene is built in a local frame (floor at y = 0, camera above the origin looking along +z).
"""
import argparse
import json
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from eagleeye.body import Body
from eagleeye.config import CameraCalib, load_calib, save_calib
from eagleeye.detector import Detection
from eagleeye.geometry import house_to_unity, project_house
from eagleeye.objects import EDGE_PX
from eagleeye.steps import AccuracyStep

FPS, PHASE, MEASURED = 15, 20, 10  # frames per phase, frames the error is taken over
DISTANCES, HEIGHTS = (2.0, 3.0, 4.0), (1.55, 1.75, 1.90)
PERSON_X = 0.3
NO_BOX_ERR = 5.0  # a frame without a box counts as this much error, so sending nothing never looks good
CUT_AT, SLIDE_SPEED = 1.3, 0.8  # chair_cut: the image cuts the chair's bottom off here; m/s on the way
CHAIR_H, SEAT_H, BACK_W, BASE_W, SQUARE_W = 0.95, 0.40, 0.45, 0.62, 0.50
DEEP, PUSH_M = 0.65, 0.5  # chair_deep: front to back; chair_moved: how far


BASELINE = Path(__file__).resolve().parents[1] / "tests" / "data" / "placement_baseline.json"  # before this work
VISIBLE = ("stand", "chair", "chair_turn")  # may be this much worse than the baseline:
VISIBLE_SLACK = 0.05
HIDDEN = ("stand_blocked", "sit_blocked", "sit_table", "chair_cut", "chair_blocked", "chair_slow", "chair_moved",
          "chair_deep")  # median target, once seen whole:
HIDDEN_TARGET = 0.30


@dataclass
class Case:
    kind: str                   # "person" | "chair"
    after: str                  # pose or chair in the hidden phase
    block: float | None = None  # everything below this height is hidden, in the hidden phase
    seen_first: bool = True     # starts with a fully visible phase
    slow: int = 1               # the hidden phase is this many times longer, and the chair is hidden bit by bit


CASES = {
    "stand": Case("person", "stand"),
    "stand_blocked": Case("person", "stand", 0.45),
    "sit_blocked": Case("person", "sit", 0.45),
    "sit_unseen": Case("person", "sit", 0.45, seen_first=False),
    "sit_table": Case("person", "sit", 0.75),
    "sit_feet_up": Case("person", "feet_up"),
    "chair": Case("chair", "office"),
    "chair_cut": Case("chair", "slide"),
    "chair_blocked": Case("chair", "office", 0.40),
    "chair_slow": Case("chair", "office", 0.40, slow=4),
    "chair_moved": Case("chair", "push", 0.40),
    "chair_uncover": Case("chair", "uncover"),
    "chair_turn": Case("chair", "turn"),
    "chair_deep": Case("chair", "turn_deep"),
    "chair_unseen": Case("chair", "slide", seen_first=False),
}


def sim_calib() -> CameraCalib:
    R = np.diag([-1.0, -1.0, 1.0])  # level, looking along +z, image y down
    return CameraCalib("sim", (1280, 720), np.array([[700.0, 0, 640], [0, 700, 360], [0, 0, 1]]), np.zeros(4), 0.0,
                       rvec=cv2.Rodrigues(R)[0].ravel(), tvec=-R @ np.array([0.0, 0.93, 0.0]), floor_y=0.0)


def to_house(local, calib) -> np.ndarray:
    """Local scene points -> house frame: under the camera, turned to where it looks."""
    R = cv2.Rodrigues(np.asarray(calib.rvec, float))[0]
    cx, _, cz = -R.T @ np.asarray(calib.tvec, float).ravel()
    fx, _, fz = R[2]
    c, s = np.array([fz, fx]) / np.hypot(fx, fz)
    return np.asarray(local, float) @ np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]).T + [cx, calib.floor_y, cz]


# --- people ---
def body_joints(pose: str, height: float, x: float, z: float) -> np.ndarray:
    """24 joints in SMPL order of a person whose pelvis is above (x, z), facing the camera; local frame."""
    hip = 0.55 * height if pose == "stand" else 0.50
    up = lambda f: hip + f * height
    # forward = towards the camera, metres
    knee = (0.30 * height, 0.0) if pose == "stand" else (0.50, 0.40)
    ankle = {"stand": (0.08, 0.0), "sit": (0.08, 0.45), "feet_up": (0.45, 0.80)}[pose]
    side = lambda w, y, fwd=0.0: [(w, y, fwd), (-w, y, fwd)]
    j = [(0, hip, 0), *side(0.09, hip - 0.05), (0, up(0.06), 0), *side(0.10, *knee), (0, up(0.13), 0),
         *side(0.10, *ankle), (0, up(0.18), 0), *side(0.10, ankle[0] - 0.04, ankle[1] + 0.12), (0, up(0.30), 0),
         *side(0.07, up(0.26)), (0, up(0.37), 0), *side(0.18, up(0.27)), *side(0.24, up(0.12)),
         *side(0.24, up(-0.02), 0.08), *side(0.24, up(-0.05), 0.12)]
    j = np.array(j, float)
    fwd = -np.array([x, 0, z]) / np.hypot(x, z)
    right = np.array([fwd[2], 0, -fwd[0]])
    return np.array([x, 0, z]) + j[:, :1] * right + j[:, 1:2] * [0, 1, 0] + j[:, 2:] * fwd


BONES = [(0, 12, 0.15), (16, 17, 0.07), (1, 4, 0.08), (2, 5, 0.08), (4, 7, 0.06), (5, 8, 0.06), (16, 18, 0.05),
         (17, 19, 0.05), (18, 20, 0.04), (19, 21, 0.04), (15, 15, 0.12), (7, 10, 0.04), (8, 11, 0.04)]
CUBE = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)


def _person_parts(j) -> list[np.ndarray]:
    return [np.maximum(np.vstack([j[a] + CUBE * r, j[b] + CUBE * r]), [-np.inf, 0, -np.inf]) for a, b, r in BONES]


COCO = {0: 15, 5: 16, 6: 17, 7: 18, 8: 19, 9: 20, 10: 21, 11: 1, 12: 2, 13: 4, 14: 5, 15: 7, 16: 8}  # COCO -> SMPL


def _keypoints(j, calib, block_row, rng) -> np.ndarray:
    """COCO keypoints with 3 px noise; confidence 0.1 where hidden or outside the image."""
    pts, conf = np.tile(j[15], (17, 1)), np.full(17, 0.1)
    for coco, smpl in COCO.items():
        pts[coco] = j[smpl]
    pts[3], pts[4] = j[15] + [0.08, 0, 0], j[15] - [0.08, 0, 0]
    px = project_house(to_house(pts, calib), calib)
    w, h = calib.image_size
    seen = (px >= 0).all(1) & (px[:, 0] < w) & (px[:, 1] < min(h, block_row))
    seen[[1, 2]] = False  # eyes are not modelled
    conf[seen] = 0.9
    return np.c_[px + rng.normal(0, 3, px.shape), conf]


class _BodyErrors:
    """How far off the body model is, copied from the first check on real photos (see the design): its distance is off
    by one factor per person's size, one per run for hidden legs or hips, and a little per frame."""
    def __init__(self, height, rng):
        self.rng, self.size = rng, (1.72 / height) ** 0.5
        self.legs, self.upper = rng.normal(1, 0.03), rng.normal(1, 0.09)

    def body(self, j, calib, block) -> Body:
        low = j[:, 1] < (-np.inf if block is None else block)
        factor = self.size * self.rng.normal(1, 0.01) * (self.upper if low[0] else self.legs if low.any() else 1.0)
        house = to_house(j, calib)
        cam = house @ cv2.Rodrigues(np.asarray(calib.rvec, float))[0].T + np.ravel(calib.tvec)
        px = project_house(house, calib)
        return Body(cam * factor, px + self.rng.normal(0, 3, px.shape), np.where(low, 0.25, 0.06))


# --- chairs ---
def _box(center, along, width, y0, y1, turn=0.0, depth=None) -> np.ndarray:
    """Corners of an upright box, square unless `depth` is given; `along` is the camera's line of sight on the floor."""
    a = np.arctan2(along[0], along[2]) + turn
    f, r = np.array([np.sin(a), 0, np.cos(a)]), np.array([np.cos(a), 0, -np.sin(a)])
    return np.array([center + sr * r * width / 2 + sf * f * (depth or width) / 2 + [0, y, 0]
                     for sr in (-1, 1) for sf in (-1, 1) for y in (y0, y1)])


def chair_parts(kind: str, edge: np.ndarray, turn=0.0, depth=SQUARE_W) -> list[np.ndarray]:
    """Boxes of a chair whose nearest base edge is at floor point `edge` before it turns; local frame."""
    u = edge / np.linalg.norm(edge)
    if kind == "square":
        return [_box(edge + u * depth / 2, u, SQUARE_W, 0.0, CHAIR_H, turn, depth)]
    c = edge + u * BASE_W / 2
    return [_box(c, u, BASE_W, 0.0, SEAT_H), _box(c, u, BACK_W, SEAT_H, CHAIR_H)]


def outline(parts, calib, below: np.ndarray | None = None, rng=None) -> np.ndarray:
    """Mask of the projected parts, without the rows below the local point `below`."""
    w, h = calib.image_size
    mask = np.zeros((h, w), np.uint8)
    for p in parts:
        px = project_house(to_house(p, calib), calib)
        if rng is not None:
            px = px + rng.uniform(-2, 2, 2)
        cv2.fillConvexPoly(mask, cv2.convexHull(np.round(px).astype(np.int32)), 1)
    if below is not None:
        mask[_row(below, calib):] = 0
    return mask.astype(bool)


def _row(local, calib) -> int:
    v = project_house(to_house(np.asarray(local, float)[None], calib), calib)[0, 1]
    return int(np.clip(round(v), 0, calib.image_size[1]))


# --- running the step ---
class _Fakes:
    """Detector, pose model and body model that report the current frame of the scene."""
    dets, bodies = [], []

    def set_prompts(self, prompts):
        pass

    def detect(self, frame):
        return self.dets

    def detect_many(self, frames):
        return [self.dets for _ in frames]

    def estimate_many(self, pictures):
        return [self.bodies for _ in pictures]


class _Link:
    def send(self, msg):
        self.last = msg


def _line_of_sight(distance) -> np.ndarray:
    u = np.array([PERSON_X, 0, 3.0])
    return u / np.linalg.norm(u) * distance


def _chair_frame(case, distance, i, hidden):
    """(parts, true floor point) of frame i of the hidden (or visible) phase."""
    if case.after.startswith("turn"):
        turn = np.radians(90) * min(1.0, i / (PHASE - 1)) if hidden else 0.0
        edge = _line_of_sight(distance)
        u = edge / distance
        depth = SQUARE_W if case.after == "turn" else DEEP
        near = min(half / max(abs(side), 1e-9) for half, side in ((depth / 2, np.cos(turn)), (SQUARE_W / 2, np.sin(turn))))
        return chair_parts("square", edge, turn, depth), u * (distance + depth / 2 - near)
    d = distance
    if case.after == "push" and hidden:  # once hidden, pushed 0.5 m further away
        d += PUSH_M * min(1.0, i / (PHASE - 1))
    if case.after == "slide" and hidden:
        d = CUT_AT if not case.seen_first else max(CUT_AT, distance - SLIDE_SPEED * (i + 1) / FPS)
    edge = _line_of_sight(d)
    return chair_parts("office", edge), edge


def _errors(name, distance, height, calib, seed, bodies) -> tuple[list[float], int, bool]:
    """(errors at the end, most boxes at once, whether it was seen whole before being hidden)"""
    case, rng = CASES[name], np.random.default_rng(seed)
    dets, poses, link = _Fakes(), _Fakes(), _Link()
    hidden_n = PHASE
    if case.after == "slide" and case.seen_first:
        hidden_n += int(np.ceil((distance - CUT_AT) / SLIDE_SPEED * FPS))
    hidden_n = PHASE * case.slow if case.slow > 1 else 2 * PHASE if case.after == "push" else hidden_n
    frames = [(False, i) for i in range(PHASE * case.seen_first)] + [(True, i) for i in range(hidden_n)]
    errs, boxes, whole = [], 0, case.seen_first
    model = _BodyErrors(height, np.random.default_rng(seed + 1000))
    w, h = calib.image_size
    blank = np.zeros((h, w, 3), np.uint8)
    with tempfile.TemporaryDirectory() as tmp:
        save_calib(calib, tmp)
        step = AccuracyStep(calib.name, link, lambda: dets, calib_dir=tmp, keypoints=lambda: poses,
                            bodies=(lambda: poses) if bodies else None)
        step.act(f"object:{case.kind}")
        for n, (hidden, i) in enumerate(frames):
            block = case.block if hidden else None
            if case.kind == "person":
                j = body_joints(case.after if hidden else "stand", height, PERSON_X, distance)
                parts, truth = _person_parts(j), np.array([PERSON_X, 0, distance])
            else:
                parts, truth = _chair_frame(case, distance, i, hidden)
            if block is not None and case.slow > 1:
                block *= min(1.0, i / (hidden_n - MEASURED))
            below = None if block is None else truth + [0, block, 0]
            mask = outline(parts, calib, below, rng)
            if case.after == "uncover" and not hidden:  # someone stands in front of its left half at first
                cols = np.flatnonzero(mask.any(0))
                mask[:, :(cols[0] + cols[-1]) // 2] = False
            rows, cols = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
            box = tuple(float(v) for v in (cols[0], rows[0], cols[-1] + 1, rows[-1] + 1))
            whole &= hidden or bool(min(box[:2]) >= EDGE_PX and box[2] <= w - EDGE_PX and box[3] <= h - EDGE_PX)
            dets.dets = [Detection(case.kind, 0.9, mask, box)]
            if case.kind == "person":
                poses.dets = [_keypoints(j, calib, h if below is None else _row(below, calib), rng)]
                poses.bodies = [model.body(j, calib, block)]
            step.on_frame(blank, n / FPS)
            goal = house_to_unity(to_house(truth, calib))[[0, 2]]
            sent = [np.asarray(o["pos"])[[0, 2]] for o in link.last["objects"]]
            boxes = max(boxes, len(sent))
            errs.append(min((float(np.linalg.norm(p - goal)) for p in sent), default=NO_BOX_ERR))
        step.close()
    return errs[-MEASURED:], boxes, whole


def _summary(runs) -> dict:
    e = np.concatenate([r[0] for r in runs])
    return {"median": round(float(np.median(e)), 3), "p90": round(float(np.percentile(e, 90)), 3),
            "boxes": max(r[1] for r in runs), "whole": all(r[2] for r in runs)}


def run_case(name, distance, height=1.75, calib=None, seed=0, bodies=True) -> dict:
    return _summary([_errors(name, distance, height, calib or sim_calib(), seed, bodies)])


def run_all(calib=None, bodies=True) -> dict[str, dict]:
    calib, out = calib or sim_calib(), {}
    for name, case in CASES.items():
        for d in DISTANCES:
            heights = HEIGHTS if case.kind == "person" else HEIGHTS[:1]
            out[f"{name}@{d:g}"] = _summary([_errors(name, d, h, calib, k, bodies) for k, h in enumerate(heights)])
    return out


def missed(rows, baseline) -> list[str]:
    """The targets these rows miss. baseline: the rows from before this work, or None to skip that comparison."""
    out = []
    for key, r in rows.items():
        name = key.split("@")[0]
        limit = None
        if name in VISIBLE and baseline is not None and key in baseline:
            limit = baseline[key]["median"] + VISIBLE_SLACK
        elif name == "chair_uncover":  # in plain view again: as good as one that always was
            limit = rows[key.replace(name, "chair")]["median"] + VISIBLE_SLACK
        elif name in HIDDEN and r["whole"]:
            limit = HIDDEN_TARGET
        if limit is not None and r["median"] > limit:
            out.append(f"{key} median {r['median']:.2f} m, target {limit:.2f} m")
        if r["boxes"] > 1:
            out.append(f"{key} showed {r['boxes']} boxes for one {CASES[name].kind}")
    return out


def main():
    ap = argparse.ArgumentParser(description="Placement errors in a simulated room")
    ap.add_argument("--camera", help="use this camera's real calibration (default: a made-up camera 0.93 m high)")
    ap.add_argument("--no-body", action="store_true", help="place people by ankles and head, without the body model")
    ap.add_argument("--check", action="store_true", help="exit 1 if a target is missed")
    ap.add_argument("--save", type=Path, help="write the table as JSON")
    a = ap.parse_args()
    rows = run_all(None if a.camera is None else load_calib(a.camera), not a.no_body)
    print(f"{'error in m':16s}" + "".join(f"{f'{d:g} m: median':>16s}{'90%':>7s}{'boxes':>7s}" for d in DISTANCES))
    for name in CASES:
        cells = [rows[f"{name}@{d:g}"] for d in DISTANCES]
        print(f"{name:16s}" + "".join(f"{r['median']:15.2f}{' ' if r['whole'] else '*'}{r['p90']:7.2f}{r['boxes']:7d}" for r in cells))
    print("* never seen whole before the measured part")
    if a.save:
        a.save.parent.mkdir(parents=True, exist_ok=True)
        a.save.write_text(json.dumps(rows, indent=1) + "\n", newline="\n")
    if a.check:
        misses = missed(rows, json.loads(BASELINE.read_text()) if a.camera is None else None)
        print("\n".join(["targets missed:", *misses]) if misses else "all targets met")
        sys.exit(1 if misses else 0)


if __name__ == "__main__":
    main()
