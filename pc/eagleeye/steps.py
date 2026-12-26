"""Control-panel steps: each wraps one session activity (live view, calibrations, accuracy) behind one small interface.

The panel feeds every camera frame to the active step's on_frame and every headset message to on_headset;
the page shows status() and buttons() and sends button ids to act().
"""
import json
import shutil
import statistics
import threading
import time
from collections import deque
from dataclasses import replace
from functools import cache
from pathlib import Path
from typing import Callable

try:
    import winsound
except ImportError:  # not Windows
    winsound = None

import cv2
import numpy as np

from eagleeye import intrinsics as lens
from eagleeye.area import Area, Walk, placed_elsewhere, reference_from, store_walk
from eagleeye.body import BONES, SEEN_SIGMA_M, head_position, place_body, real_people
from eagleeye.config import CameraCalib, load_calib, save_calib, save_latency
from eagleeye.delay import HEADSET
from eagleeye.detector import Detector, base_pixel
from eagleeye.features import N_FRAME, prepare_still
from eagleeye.fix import Fix
from eagleeye.geometry import (CalibrationError, camera_center, house_to_unity, project_house, solve_pose,
                               undistort_to_normalized, unity_to_house)
from eagleeye.headpose import EAR_MID_OFFSET, head_pixel, single_person
from eagleeye.headcam import FramePose, parse_frame
from eagleeye.lensfit import NEAR_M, STARTS, fit_placement, generic_calib, match_touches
from eagleeye.guide import scan_guide
from eagleeye.link import HeadsetPose, ScanToggle, Touch, objects_message
from eagleeye.objects import measure, place_object
from eagleeye.people import match_pose, place_person
from eagleeye.placement import GRID, MIN_INLIERS, CameraPlacement, save_placement, view_cone, view_outline
from eagleeye.roommap import RoomMap
from eagleeye.run import STATS_WINDOW, base_and_size, track_stats
from eagleeye.pairs import PairCollector
from eagleeye.scanstore import ScanStore, floor_ok, keep_frame
from eagleeye.several import People
from eagleeye.tracker import Obs, Tracker

MIN_SEEN = 5  # frames showing an object whole before it can be judged partly hidden; one bad outline must not decide

STILL_S, STILL_M = 2.0, 0.05  # the wearer's head counts as still after this long within this distance; pictures lag ~1 s

PRESETS = ["person", "chair", "blue globe", "potted plant", "bottle"]

MIN_PAIRS = 8
AUTO_SOLVE_PAIRS = 10  # hands-free: the person calibrating is wearing the headset, not at the keyboard
# Head/ankle keypoints on a headset wearer are only good to a few cm (~16 px rms in the first real session),
# so the 8 px / 5 px limits that synthetic data passes rejected every real spot.
POSE_INLIER_PX = 25.0
MAX_SAVE_REPROJ_PX = 15.0  # above this the pose is too inconsistent to trust
FLOOR_MAX_RISE_M = 0.25  # a floor press higher than this above the current floor was made in the air
VIEW_M = 0.3  # how far the camera view drawn in the headset reaches
WAITING = "waiting for still"
NO_LENS = "no lens yet: do a Room scan or Lens calibration"
TOUCH_LENS = "touch its lens and press B"
TOUCH_AGAIN = "look from more places at what it sees and touch its lens again"
UNCLEAR = "the walk does not show it clearly, look from more places at what it sees"
DOT_M, DOTS_MAX, DOTS_PER_PACKET = 0.1, 6000, 100  # one dot per 10 cm; one real room gave 3600; a packet stays under 1500 bytes
DOT_FAR_M = 6.0  # points further from the headset than this are too rough to draw
POINTS_PER_CALL = 50_000  # room-map points per /scan/points reply
STILL_JPEG_W = 960
SURE_BGR, GUESS_BGR, BOX_BGR = (90, 230, 60), (40, 140, 255), (255, 200, 90)  # joints seen, joints guessed, 3D box
# one colour per camera, in camera order: the page cards and the 3D view use the same one
CAMERA_COLORS = ["#ff7043", "#42a5f5", "#66bb6a", "#ffca28", "#ab47bc", "#26c6da"]


class Step:
    name = ""
    label = ""
    blocked: str | None = None  # set when the step can't run (e.g. calibration missing)
    scanning: bool = False  # tells the headset to stream camera frames
    watched: bool = False  # the caretaker may place the camera again and correct the headset while this step runs
    cameras: tuple[str, ...] = ()  # to be kept open besides the shown one; their pictures go to on_other
    boxes: list = ()  # what the last picture showed: (label, score, base centre in the room, (w, h, d) size)

    def together(self, pictures: list[tuple[str, np.ndarray, float]]) -> None:
        """(camera, frame, t) of all the pictures that on_frame and on_other get next: a chance to run a model once for all."""

    def on_frame(self, frame: np.ndarray, t: float) -> np.ndarray:
        return frame

    def on_other(self, camera: str, frame: np.ndarray, t: float) -> None:
        """A picture of one of self.cameras that is not the shown one."""

    def show(self, camera: str) -> bool:
        """Another camera is shown from now on. False: this step is about one camera, make a new one."""
        return False

    def on_headset(self, msg) -> None:
        pass

    def status(self) -> str:
        return self.blocked or ""

    def buttons(self) -> list[tuple[str, str]]:
        return []

    def act(self, action: str) -> bool:
        return False

    def guide(self) -> dict | None:
        """The headset's guide card (guide.card) and marks; None: it shows the status text."""

    def dots(self) -> dict | None:
        """The next packet of scanned points for the headset, if there is one to send."""

    def recalibrated(self) -> None:
        """The caretaker placed this step's camera again."""

    def close(self) -> None:
        """Called when the panel drops this step (camera or step switch, shutdown)."""


def draw_detections(frame, dets, bodies=()) -> np.ndarray:
    """bodies: ids of the detections that get a skeleton, which a filled outline would hide."""
    vis = frame.copy()
    for d in dets:
        if id(d) not in bodies:
            vis[d.mask] = (0.5 * vis[d.mask] + [0, 110, 0]).astype(np.uint8)
        x1, y1, x2, y2 = (int(v) for v in d.box)
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 1)
        cv2.putText(vis, f"{d.label} {d.score:.2f}", (x1, max(14, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        bp = base_pixel(d.mask)
        if bp:
            cv2.circle(vis, (int(bp[0]), int(bp[1])), 4, (0, 0, 255), -1)
    return vis


def draw_body(vis, body) -> None:
    """Bones and joints: green where the model is sure, orange where it is guessing (hidden)."""
    if not np.isfinite(body.px).all():
        return
    k = max(1, round(vis.shape[1] / 640))
    px = [tuple(int(v) for v in p) for p in body.px.clip(-9999, 9999)]
    for a, b in BONES:
        sure = max(body.sigma[a], body.sigma[b]) < SEEN_SIGMA_M
        cv2.line(vis, px[a], px[b], SURE_BGR if sure else GUESS_BGR, k + 1, cv2.LINE_AA)
    for p in px:
        cv2.circle(vis, p, k + 1, (255, 255, 255), -1, cv2.LINE_AA)


def draw_box(vis, base, size, calib) -> None:
    """The headset's box in the picture. Edges are cut where the lens can't see: behind it or past the lens model."""
    w, h, d = size
    c = np.array([[x, y, z] for x in (-w / 2, w / 2) for y in (0, h) for z in (-d / 2, d / 2)]) + base
    R, tvec = cv2.Rodrigues(np.asarray(calib.rvec, float))[0], np.ravel(calib.tvec)
    for a, b in ((a, b) for b in range(8) for a in range(b) if bin(a ^ b).count("1") == 1):
        pts = np.linspace(c[a], c[b], 24)
        cam = pts @ R.T + tvec
        px, z = project_house(pts, calib), np.maximum(cam[:, 2:], 1e-6)
        ok = (cam[:, 2] > 0.1) & (np.abs(undistort_to_normalized(px, calib.K, calib.D) - cam[:, :2] / z) < 0.05).all(1)
        for i in np.flatnonzero(ok[:-1] & ok[1:]):
            p, q = (tuple(int(v) for v in x) for x in px[i:i + 2].clip(-9999, 9999))
            cv2.line(vis, p, q, BOX_BGR, max(2, round(vis.shape[1] / 640)), cv2.LINE_AA)


def draw_found(frame, found, tracks, calib) -> np.ndarray:
    """found: (detection, its body or None, ...) of this picture; tracks: everyone and everything to box."""
    bodies = {id(d): b for d, b, *_ in found if b is not None}
    vis = draw_detections(frame, [d for d, *_ in found], bodies)
    for tr in tracks:
        draw_box(vis, *base_and_size(tr), calib)
    for b in bodies.values():
        draw_body(vis, b)
    return vis


def _person_placer(d, body, kpts, calib) -> Callable:
    outline = cache(lambda: measure(d.mask, calib))  # hardly ever needed

    def place(tr):
        size, p = None if tr is None else tr.learned(), None
        if body is not None:
            p = place_body(body, d.mask, calib, size)
        elif kpts is not None:
            p = place_person(kpts, calib, size)
        if p is None and (p := place_object(outline(), calib)) is not None:  # neither head nor feet usable: the outline,
            p = replace(p, sample=None, anchor=None)                       # with nothing to learn from it
        return p
    return place


def find_people(pictures, bodies: Callable | None, keypoints: Callable | None) -> list[list[tuple]]:
    """pictures: (frame, calib, detections) each. Per picture (detection, its body or None, place) for each person;
    place(track) is where they are if they are that track's person (None: someone new). bodies, keypoints: factories
    of the models, or None."""
    if not any(dets for *_, dets in pictures):  # models load only when people show up
        return [[] for _ in pictures]
    if bodies is not None:
        found = bodies().estimate_many([(frame, [d.box for d in dets], calib) for frame, calib, dets in pictures])
        return [[(dets[i], of[i], _person_placer(dets[i], of[i], None, calib)) for i in real_people(of)]
                for (_, calib, dets), of in zip(pictures, found)]
    out = []
    for frame, calib, dets in pictures:
        poses = [] if keypoints is None or not dets else keypoints().detect(frame)
        out.append([(d, None, _person_placer(d, None, match_pose(d.mask, poses), calib)) for d in dets])
    return out


class ObjectChoice:
    """Object preset buttons over a lazily created shared detector."""
    def __init__(self, detector: Callable[[], Detector]):
        self._factory, self._det, self.preset = detector, None, None

    def buttons(self):
        return [(f"object:{p}", p) for p in PRESETS] + [("object:off", "Off")]

    def act(self, action: str) -> bool:
        if action == "object:off":
            self.preset = None
            return True
        p = action.removeprefix("object:")
        if not action.startswith("object:") or p not in PRESETS:
            return False
        if self._det is None:
            self._det = self._factory()
        self._det.set_prompts([p])
        self.preset = p
        return True

    def detect(self, frame):
        return self.detect_many([frame])[0]

    def detect_many(self, frames):
        return [[] for _ in frames] if self.preset is None else self._det.detect_many(frames)


class LiveStep(Step):
    name, label = "live", "Live"
    watched = True

    def __init__(self, detector: Callable[[], Detector]):
        self.objects, self.found = ObjectChoice(detector), 0

    def on_frame(self, frame, t):
        if self.objects.preset is None:
            return frame
        dets = self.objects.detect(frame)
        self.found = len(dets)
        return draw_detections(frame, dets)

    def status(self):
        return "off" if self.objects.preset is None else f"{self.objects.preset} | found {self.found}"

    def buttons(self):
        return self.objects.buttons()

    def act(self, action):
        return self.objects.act(action)


class LensStep(Step):
    """Hands-free lens calibration: hold the ChArUco board still in new spots; finishes on its own."""
    name, label = "lens", "Lens calibration"

    def __init__(self, camera: str, calib_dir="calib", square_m=0.03):
        # square size doesn't change K or D; it only scales the board's own coordinates
        self.camera, self.calib_dir, self.board = camera, calib_dir, lens.make_board(square_m)
        self._restart()

    def _restart(self):
        self.objs, self.imgs, self.result, self.note, self.size = [], [], None, "", None
        self.ac = lens.AutoCapture()

    def _missing(self):
        return lens.missing_cells([i.reshape(-1, 2).mean(0) for i in self.imgs], self.size)

    def on_frame(self, frame, t):
        self.size = (frame.shape[1], frame.shape[0])
        if self.result is not None:
            return frame
        det = lens.detect_charuco(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), self.board)
        if self.ac.update(None if det is None else det[1]):
            self.objs.append(det[0])
            self.imgs.append(det[1])
            self.note = ""
            if winsound:
                winsound.Beep(1200, 120)  # the person holding the board can't see the screen
            if len(self.objs) >= lens.AUTO_MAX_VIEWS or (len(self.objs) >= lens.AUTO_VIEWS and not self._missing()):
                self._calibrate()
        return self._draw(frame, det)

    def _draw(self, frame, det):
        vis = frame.copy()
        w, h = self.size
        missing = self._missing()
        names = [f"{r}-{c}" for r in ("top", "middle", "bottom") for c in ("left", "centre", "right")]
        for i, n in enumerate(names):
            if n not in missing:
                x0, y0, x1, y1 = (i % 3) * w // 3, (i // 3) * h // 3, (i % 3 + 1) * w // 3, (i // 3 + 1) * h // 3
                vis[y0:y1, x0:x1] = (0.75 * vis[y0:y1, x0:x1] + [0, 60, 0]).astype(np.uint8)
        for k in (1, 2):
            cv2.line(vis, (k * w // 3, 0), (k * w // 3, h), (255, 255, 255), 1)
            cv2.line(vis, (0, k * h // 3), (w, k * h // 3), (255, 255, 255), 1)
        if det is not None:
            for x, y in det[1].reshape(-1, 2):
                cv2.circle(vis, (int(x), int(y)), 4, (0, 255, 0), -1)
        return vis

    def _calibrate(self):
        if len(self.objs) < lens.MIN_VIEWS or self.size is None:
            self.note = f"need {lens.MIN_VIEWS} views for Calibrate now (have {len(self.objs)})"
            return
        try:
            K, D, rms = lens.calibrate_fisheye(self.objs, self.imgs, self.size)
        except cv2.error as e:  # degenerate views: keep them so the person can add more
            self.note = f"calibration failed ({str(e).strip().splitlines()[-1][:60]}) - add views"
            return
        save_calib(CameraCalib(name=self.camera, image_size=self.size, K=K, D=D, reproj_px=rms, lens_from="board"),
                   self.calib_dir)
        self.result = f"saved, rms {rms:.2f} px" + (" - high, add edge views" if rms >= 0.5 else "")

    def status(self):
        if self.result is not None:
            return self.result
        if self.note:
            return self.note
        missing = self._missing() if self.imgs else None
        need = "need: all regions" if missing is None else (f"need: {', '.join(missing)}" if missing else "all regions covered")
        return f"views {len(self.objs)}/{lens.AUTO_VIEWS} | {need}"

    def buttons(self):
        return [("undo", "Undo last view"), ("calibrate", "Calibrate now"), ("restart", "Restart")]

    def act(self, action):
        if action == "undo":
            if self.objs and self.result is None:
                self.objs.pop()
                self.imgs.pop()
                self.ac.saved.pop()
                self.ac.prev, self.ac.still = None, 0  # hold still again before the spot re-saves
            self.note = ""
        elif action == "calibrate":
            if self.result is None:
                self._calibrate()
        elif action == "restart":
            self._restart()
        else:
            return False
        return True


def accept_floor(current: float | None, touch_y: float) -> bool:
    return current is None or touch_y <= current + FLOOR_MAX_RISE_M


class PoseStep(Step):
    """Stand-still pose calibration with the headset as the target: A on the floor, then stand still at spots."""
    name, label = "pose", "Pose calibration"

    def __init__(self, camera: str, link, keypoints: Callable, calib_dir="calib", clock=time.monotonic):
        self.camera, self.link, self._keypoints, self.calib_dir, self.clock = camera, link, keypoints, calib_dir, clock
        try:
            self.calib = load_calib(camera, calib_dir)
        except FileNotFoundError:
            self.calib, self.blocked = None, NO_LENS
        self._restart()

    def _restart(self):
        self.collector, self.spots, self.floor_y = PairCollector(), [], None
        self.note, self.result, self.head = "", None, None

    @property
    def pairs(self):
        return [p for spot in self.spots for p in spot]

    def on_headset(self, msg):
        if self.blocked or self.result:
            return
        if isinstance(msg, HeadsetPose):
            self.collector.add_pose(msg)
        elif isinstance(msg, Touch) and msg.kind == "floor":
            y = float(msg.pos[1])
            if accept_floor(self.floor_y, y):
                self.floor_y, self.note = y, ""
            else:
                self.note = f"floor press ignored ({y - self.floor_y:.2f} m above floor)"

    def on_frame(self, frame, t):
        if self.blocked or self.result:
            return frame
        k = single_person(self._keypoints().detect(frame))
        self.collector.add_frame(t, k)
        hp = head_pixel(k) if k is not None else None
        self.head = None if hp is None else hp[0]
        spot = self.collector.poll(self.clock(), self.floor_y)
        if spot:
            self.spots.append(spot)
            n = len(self.pairs)
            for i in range(len(spot)):
                self.link.send({"type": "captured", "n": n - len(spot) + i + 1})  # controller buzz per point
            if n >= AUTO_SOLVE_PAIRS:
                self._solve()
        return self._draw(frame)

    def _draw(self, frame):
        vis = frame.copy()
        for p in self.pairs:
            cv2.circle(vis, tuple(int(x) for x in p.pixel), 6, (0, 255, 0) if p.kind == "head" else (255, 0, 0), -1)
        if self.head is not None:
            cv2.circle(vis, tuple(int(x) for x in self.head), 8, (0, 0, 255), 2)
        return vis

    def _solve(self):
        pairs = self.pairs
        if self.floor_y is None:
            self.note = "not solved: press A on the floor first"
            return
        if len(pairs) < MIN_PAIRS:
            self.note = f"not solved: need {MIN_PAIRS} points (have {len(pairs)})"
            return
        c = self.calib
        # kept so a failed or poor solve can be re-run offline with other thresholds
        (Path(self.calib_dir) / f"{self.camera}_pairs.json").write_text(json.dumps({
            "floor_y": self.floor_y,
            "pairs": [{"kind": p.kind, "pixel": p.pixel.tolist(), "point": p.point.tolist()} for p in pairs]}))
        try:
            res = solve_pose([p.point for p in pairs], [p.pixel for p in pairs], c.K, c.D, reproj_thresh_px=POSE_INLIER_PX)
        except CalibrationError as e:
            self.note = f"not solved: {e}"
            return
        if res.reproj_px > MAX_SAVE_REPROJ_PX:
            self.note = f"not saved: {res.reproj_px:.1f} px > {MAX_SAVE_REPROJ_PX:.0f} px - add spots"
            return
        c.rvec, c.tvec, c.floor_y, c.pose_reproj_px = res.rvec, res.tvec, self.floor_y, res.reproj_px
        save_calib(c, self.calib_dir)
        self.result = f"solved {res.reproj_px:.1f} px, saved"

    def status(self):
        if self.blocked or self.result:
            return self.blocked or self.result
        floor = "floor: press A on the floor" if self.floor_y is None else f"floor {self.floor_y:.2f} m"
        text = f"{floor} | points {len(self.pairs)}/{AUTO_SOLVE_PAIRS}"
        return f"{text} | {self.note}" if self.note else text

    def buttons(self):
        return [("undo", "Undo last spot"), ("clear_floor", "Clear floor"), ("solve", "Solve now"), ("restart", "Restart")]

    def act(self, action):
        if action == "undo":
            if self.spots:
                self.spots.pop()
            self.collector.last_spot = None  # lets the person redo the spot where they stand
        elif action == "clear_floor":
            self.floor_y, self.note = None, ""
        elif action == "solve":
            if not (self.blocked or self.result):
                self._solve()
        elif action == "restart":
            self._restart()
        else:
            return False
        return True


class AccuracyStep(Step):
    """Boxes to the headset at the detected floor positions; B on an object's base centre sets the truth."""
    name, label = "accuracy", "Accuracy"
    watched = True

    def __init__(self, camera: str, link, detector: Callable[[], Detector], calib_dir="calib",
                 keypoints: Callable | None = None, bodies: Callable | None = None):
        """keypoints, bodies: zero-argument factories of the pose model and the 3D body model; people are placed by
        the body model if there is one, else by ankles or head."""
        self.link, self.objects, self._keypoints, self.tracker = link, ObjectChoice(detector), keypoints, Tracker()
        self._bodies, self.camera, self.calib_dir = bodies, camera, calib_dir
        self.window, self.truth = deque(maxlen=STATS_WINDOW), None
        self._worn, self._head_off = deque(), deque(maxlen=STATS_WINDOW)  # headset poses; head minus headset (x, z)
        self._load()

    def _load(self):
        self.blocked = None
        try:
            self.calib = load_calib(self.camera, self.calib_dir)
        except FileNotFoundError:
            self.calib, self.blocked = None, NO_LENS
            return
        if self.calib.rvec is None or self.calib.floor_y is None:
            self.blocked = "needs pose calibration first"
            return
        self.view = view_outline(self.calib, VIEW_M)

    def recalibrated(self):
        self._load()
        self._forget()

    def _forget(self):
        """Positions belong to one object and one calibration; learned sizes stay."""
        self.window.clear()
        self._head_off.clear()
        self.tracker = Tracker(memory=self.tracker.memory)

    def on_headset(self, msg):
        if isinstance(msg, Touch) and msg.kind == "truth":
            self.truth = msg.pos
        elif isinstance(msg, HeadsetPose):
            self._worn.append((msg.t, msg.pos + msg.R @ unity_to_house(EAR_MID_OFFSET)))
            while self._worn[-1][0] - self._worn[0][0] > STILL_S:
                self._worn.popleft()

    def _check_head(self, body, pos, t):
        """Compare the head of the only person seen with the headset, while it is worn, sending and still."""
        times = [s for s, _ in self._worn]
        if not times or times[-1] - times[0] < 0.8 * STILL_S or t - times[-1] > 1.0:
            return
        path = np.array([p for _, p in self._worn])
        if np.ptp(path, axis=0).max() <= STILL_M:
            self._head_off.append((head_position(body, pos, self.calib) - path[-1])[[0, 2]])

    def on_frame(self, frame, t):
        if self.blocked:
            return frame
        c = self.calib
        dets = sorted(self.objects.detect(frame), key=lambda d: -d.score)
        found = find_people([(frame, c, [d for d in dets if d.label == "person"])], self._bodies, self._keypoints)[0]
        found += [(d, None, self._placer(d, t)) for d in dets if d.label != "person"]
        placed = self.tracker.place(t, [(d.label, place) for d, _, place in found])
        bodies = [b for _, b, _ in found if b is not None]
        for (_, body, _), (p, _) in zip(found, placed):
            if len(bodies) == 1 and body is not None and p is not None:
                self._check_head(body, p.pos, t)
        obs = [Obs(d.label, d.score, p.pos, p.cov, p.sample, p.approx, p.anchor, tr, p.box)
               for (d, _, _), (p, tr) in zip(found, placed) if p is not None]
        tracks = self.tracker.update(t, obs)
        out = self.boxes = [(tr.display_label(), tr.score, *base_and_size(tr)) for tr in tracks]
        if tracks:
            self.window.append(tracks[0].pos)
        err, jitter = track_stats(list(self.window), self.truth)
        self.link.send(objects_message(out, {"err_m": err, "jitter_m": jitter, "latency_s": c.latency_s}, self.view))
        return draw_found(frame, found, tracks, c)

    def _placer(self, d, t) -> Callable:
        """place(track): where this object is if it belongs to that track (None: a new one)."""
        # shortcut: lowest mask pixel is the object's nearest base edge, not its center - biases position
        # toward the camera by ~half the object depth; upgrade with mask-footprint centering if err exceeds target.
        c, o = self.calib, measure(d.mask, self.calib)

        def place(tr):
            near = None if tr is None else float(np.hypot(*(tr.predict(t) - camera_center(c))[[0, 2]]))
            sure = tr is not None and len(tr.samples) >= MIN_SEEN
            return place_object(o, c, self.tracker.learned(d.label, tr), near, tr.anchor if sure else None)
        return place

    def status(self):
        if self.blocked:
            return self.blocked
        if self.objects.preset is None:
            return "pick an object"
        fmt = lambda v: "-" if v is None else f"{v:.2f}"
        err, jitter = track_stats(list(self.window), self.truth)
        text = f"err {fmt(err)} m | jitter {fmt(jitter)} m"
        if self._head_off:
            x, z = np.median(self._head_off, axis=0)
            text += f" | head {np.hypot(x, z):.2f} m from headset (x {x:+.2f}, z {z:+.2f})"
        return text

    def buttons(self):
        return self.objects.buttons() + [("clear_truth", "Clear truth")]

    def act(self, action):
        if action == "clear_truth":
            self.truth = None
            return True
        if action.startswith("object:"):
            self._forget()
        return self.objects.act(action)


FIND_DELAY = "delay unknown: walk around in view for 10 s with the headset on"
NEW_DELAY_S = 0.1  # a delay is saved again when it is this far from the saved one


class TrackStep(Step):
    """Everyone in view of any placed camera, one numbered box each. The shown camera only decides whose picture is seen."""
    name, label = "track", "Track people"
    watched = True
    RATE_S = 2.0

    def __init__(self, camera: str, cameras: list[str], link, detector: Callable[[], Detector], calib_dir="calib",
                 keypoints: Callable | None = None, bodies: Callable | None = None, area_root: Path | None = None,
                 clock=time.monotonic):
        self.camera, self.link, self.objects, self.clock = camera, link, ObjectChoice(detector), clock
        self._all, self._keypoints, self._bodies = list(cameras), keypoints, bodies
        self.calib_dir, self.area_root = calib_dir, area_root
        self.people, self._times = People(), {name: deque() for name in cameras}  # when its pictures were handled
        self._pose = None  # the headset's newest, not used yet
        self._load()

    def _load(self):
        self._ready = {}  # camera -> its picture in this round and who is in it; stale after a new calibration
        self.calibs = {name: c for name in self._all if (c := self._placed(name)) is not None}
        self.cameras = tuple(self.calibs)
        self.people.known = {name: c.latency_s for name, c in self.calibs.items() if c.latency_s is not None}
        self.blocked = None if self.calibs else "no camera has a place yet: do a Room scan"
        self.show(self.camera)

    def _placed(self, name) -> CameraCalib | None:
        """The camera's calibration if it has a place in the map in use."""
        try:
            c = load_calib(name, self.calib_dir)
        except (OSError, ValueError, KeyError, TypeError):  # none yet, or damaged: the others go on
            return None
        away = self.area_root is not None and placed_elsewhere(self.area_root, name)
        return None if away or c.rvec is None or c.floor_y is None else c

    def recalibrated(self):
        self._load()
        self.people.finder.forget(self.camera)  # what it saw from its old place

    def show(self, camera):
        self.camera = camera
        self.view = view_outline(self.calibs[camera], VIEW_M) if camera in self.calibs else []
        return True

    def together(self, pictures):
        self._ready = {}
        mine = [(camera, frame) for camera, frame, _ in pictures if camera in self.calibs]
        if len(mine) > 1:
            self._ready = {camera: (frame, found) for (camera, frame), found in zip(mine, self._find(mine))}

    def _find(self, pictures) -> list[list[tuple]]:
        """The people in each (camera, frame)."""
        if self.objects.preset is None:  # the model loads with the first picture
            self.objects.act("object:person")
        dets = self.objects.detect_many([frame for _, frame in pictures])
        return find_people([(frame, self.calibs[camera], d) for (camera, frame), d in zip(pictures, dets)],
                           self._bodies, self._keypoints)

    def on_frame(self, frame, t):
        if self.camera not in self.calibs:
            return frame
        return draw_found(frame, *self._track(self.camera, frame, t), self.calibs[self.camera])

    def on_other(self, camera, frame, t):
        if camera in self.calibs:
            self._track(camera, frame, t)

    def _track(self, camera, frame, t):
        """Takes one camera's picture; returns (what it shows, everyone)."""
        if self._pose is not None:  # the newest of the poses that came in while the models ran
            head = self._pose.pos + self._pose.R @ unity_to_house(EAR_MID_OFFSET)
            self.people.finder.add(HEADSET, self._pose.t, head[[0, 2]])
            self._pose = None
        of, found = self._ready.pop(camera, (None, None))
        if of is not frame:
            found = self._find([(camera, frame)])[0]
        tracks = self.people.picture(camera, t, [(d.score, place) for d, _, place in found])
        self._times[camera].append(self.clock())
        self._keep_delays()
        ahead = self.people.ahead(self.clock())  # the headset and the 3D view show now, the video shows the picture's moment
        self.boxes = [(self.people.label(tr), tr.score, *base_and_size(tr)) for tr, _ in ahead]
        self.link.send(objects_message(self.boxes, {"err_m": None, "jitter_m": None, "latency_s": self.calibs[camera].latency_s},
                                       self.view, [speed for _, speed in ahead]))
        return found, tracks

    def on_headset(self, msg):
        if isinstance(msg, HeadsetPose):
            self._pose = msg

    def _keep_delays(self) -> None:
        for name, c in self.calibs.items():
            late = self.people.known.get(name)
            if late is not None and (c.latency_s is None or abs(late - c.latency_s) > NEW_DELAY_S):
                c.latency_s = late  # first, so that a file that can't be written is tried once
                save_latency(name, late, self.calib_dir)

    def _runs(self, name) -> str:
        if name not in self.calibs:
            return "not placed"
        times, now = self._times[name], self.clock()
        while times and now - times[0] > self.RATE_S:
            times.popleft()
        if not times:
            return "no picture"
        late = self.people.delays().get(name)
        return f"{len(times) / self.RATE_S:.0f} fps" + ("" if late is None else f", {late:.1f} s late")

    def status(self):
        if self.blocked:
            return self.blocked
        runs, delays = [f"{name.replace('_', ' ')} {self._runs(name)}" for name in self._all], self.people.delays()
        notes = [FIND_DELAY if any(self._times[name] and name not in delays for name in self.calibs) else "", self.people.note]
        return " | ".join(runs + [note for note in notes if note])


def _unplaced(msg: str | None) -> dict:
    """Page data of a camera that has no placement (no still yet, or setup failed)."""
    state = WAITING if msg in (None, WAITING) else "not placed"
    return {"state": state, "hint": msg or "", "frames_matched": 0, "located": 0, "inliers": 0, "reproj_px": None,
            "cells": [False] * GRID * GRID, "cone": None, "solve_points": []}


def _size_error(image, calib) -> str | None:
    """A sub-stream or rotated camera: the lens model would not fit."""
    (h, w), (cw, ch) = image.shape[:2], calib.image_size
    return None if (w, h) == (cw, ch) else f"still is {w}x{h}, lens calibration is for {cw}x{ch}"


class ScanStep(Step):
    """Room scan: the headset streams posed photos over HTTP; a worker keeps the useful ones, matches them against
    each camera's still and grows the room map, and at the end saves the placements that pass. A camera without a lens
    calibration gets its lens from the walk too, best with one B press on its lens.

    All shared state sits behind one lock; the worker does the slow work (decode is done by the caller,
    disk writes and matching here) outside it. Frame upload (submit) runs on HTTP threads, everything else on the
    panel thread. Placements, the room map and the matcher are touched only by the worker (none is thread-safe).
    matcher: zero-argument factory returning a features.Matcher; None stores frames only.
    """
    name, label = "scan", "Room scan"
    QUEUE_MAX = 10  # frames waiting or in process; beyond this the headset is told "busy" and the video keeps streaming
    STILL_WAIT_S = 30.0
    LATE_WAIT_S = 5.0  # how long a finish waits for a still that is still on its way
    FINISH_WAIT_S = 60.0  # how long close() waits for a running finish (the last frame, joining the area, the solves)

    def __init__(self, camera: str, link, cameras: list[str], *, calib_dir="calib", scan_root: Path,
                 keep_images=False, grab_still=None, matcher=None, area_root: Path | None = None):
        self.area_root = area_root  # None: the walkthrough is not kept
        self.camera, self.link, self.cameras, self.calib_dir = camera, link, list(cameras), calib_dir
        self.scan_root, self.keep_images, self.grab_still, self.matcher = Path(scan_root), keep_images, grab_still, matcher
        self._cv = threading.Condition(threading.Lock())
        self._q, self._busy = deque(), False
        self._closed = self._finishing = False
        self._worker = self._store = self._last = None
        self._kept, self._floors, self._press = [], [], None
        self._result = self._note = ""
        self._want_still, self._still, self._msgs, self._best = False, None, {}, {}
        self._touches, self._arrived = [], {}
        self._work, self._outcomes = "", {}  # what a finish is doing; per camera what it came to, a key of guide.NEEDS
        self._clear_dots(Fix())
        # what the page shows, published by the worker after each frame; replaced as a whole, never edited in place
        self._scan_id, self._snap, self._images = None, {}, {}
        self._xyz, self._rgb = np.empty((0, 3), np.float32), np.empty((0, 3), np.uint8)

    # --- headset / panel side ---
    def on_frame(self, frame, t):
        with self._cv:
            if self._want_still:  # the selected camera's still: never open it a second time
                self._still, self._want_still = frame.copy(), False
                self._cv.notify_all()
        return frame

    def on_headset(self, msg):
        if isinstance(msg, ScanToggle):
            self._toggle()
        elif isinstance(msg, Touch) and msg.kind == "truth":  # B: the tip is on a camera's lens
            with self._cv:
                if not self.scanning:
                    return
                self._touches.append(np.asarray(msg.pos, float))
                n = len(self._touches)
            if self.link is not None:
                self.link.send({"type": "captured", "n": n})  # controller buzz
        elif isinstance(msg, Touch) and msg.kind == "floor":
            with self._cv:
                y, floor = float(msg.pos[1]), self._floor()
                if not self.scanning:
                    return
                # a press in the air must not win: checked against the headset's own floor and the wearer's height
                if not accept_floor(floor, y):
                    self._note = f"floor press ignored ({y - floor:.2f} m above floor)"
                elif self._kept and not floor_ok(self._kept, y):
                    below = statistics.median(f.center[1] for f in self._kept) - y
                    self._note = f"floor press ignored ({below:.1f} m below your head)"
                else:
                    self._press, self._note = y, ""

    def act(self, action):
        if action in ("scan:start", "scan:finish"):
            self._toggle(action == "scan:start")
        else:
            return False
        return True

    def buttons(self):
        return [("scan:start", "Start scan"), ("scan:finish", "Finish scan")]

    def _toggle(self, want: bool | None = None):
        """Start or finish; want=None flips. A press while a finish is still running is ignored."""
        with self._cv:
            if self._closed or self._finishing or want == self.scanning:
                return
            if self.scanning:
                self.scanning, self._finishing = False, True
            else:
                self._begin()
            self._cv.notify_all()

    def _begin(self):
        base = time.strftime("%Y%m%d-%H%M%S")
        scan_id, n = base, 1
        while (self.scan_root / scan_id).exists():
            n += 1
            scan_id = f"{base}-{n}"
        self._store = ScanStore(self.scan_root, scan_id)
        self._q.clear()
        self._last, self._kept, self._floors, self._press = None, [], [], None
        self._result = self._note = ""
        self._want_still, self._still, self._msgs, self._best = True, None, {}, {}
        self._touches, self._arrived = [], {}
        self._work, self._outcomes = "", {}
        self._clear_dots(Fix() if self.link is None else self.link.fix)
        self._scan_id, self._snap, self._images = scan_id, {}, {}
        self._xyz, self._rgb = np.empty((0, 3), np.float32), np.empty((0, 3), np.uint8)
        # worker-only from here on
        self._m = self._map = None
        self._places, self._found, self._sizes, self._saved, self._walk = {}, {}, [], set(), []
        self._lensless, self._new_lens, self._grabs = set(), set(), []
        self.scanning = True
        self._worker = threading.Thread(target=self._run, daemon=True)
        self._worker.start()

    def _floor(self) -> float | None:
        if self._press is not None:
            return self._press
        floor = statistics.median(self._floors) if self._floors else None
        return floor if floor is not None and floor_ok(self._kept, floor) else None

    def status(self):
        with self._cv:
            if self.scanning:
                floor = self._floor()
                parts = [f"{c}: {m}" for c, m in self._msgs.items()]
                parts += [f"floor {'? (press A on the floor)' if floor is None else f'{floor:.2f}'}"] + ([self._note] if self._note else [])
                parts += [f"lens touched: {len(self._touches)}"] if self._touches else []
                return f"scanning: {len(self._kept)} frames | " + " | ".join(parts)
            if self._finishing:
                return "finishing scan..."
            return self._result or "ready: press Start scan"

    # --- headset guide ---
    def _touched(self, presses) -> int:
        """How many lenses the presses were on: one near an earlier one is the same lens again."""
        return sum(all(np.linalg.norm(t - u) > NEAR_M for u in presses[:i]) for i, t in enumerate(presses))

    def _in_headset(self, points) -> list:
        """Points of this scan's frame in the anchor's Unity frame. The scan's own fix: storing the walk changes the link's."""
        return [house_to_unity(self._fix.back(p)).round(3).tolist() for p in points]

    def guide(self):
        with self._cv:
            phase = "walk" if self.scanning else "work" if self._finishing else "done" if self._result else "ready"
            snap, msgs, outcomes, presses = self._snap.get("cams", {}), dict(self._msgs), dict(self._outcomes), list(self._touches)
            floor, frames, work, note, result = self._floor(), len(self._kept), self._work, self._note, self._result
        cams = []
        for cam in self.cameras:
            s = snap.get(cam)
            c = {"name": cam, "new": False, "part": "", "progress": 0.0, "need": "wait" if msgs.get(cam) in (None, WAITING) else "failed"}
            if s is not None:
                c |= {k: s[k] for k in ("new", "need", "part", "progress")}
            if phase == "done":
                c["need"] = outcomes.get(cam, "failed")
            cams.append(c)
        if phase == "done":
            note = result if result.startswith(("scan failed", "scan finished: no frames")) else ""
        g = scan_guide(phase, cams, self._touched(presses), floor is not None, frames, work, note)
        cones = [np.array(s["cone"]) for s in snap.values() if s["cone"] is not None]
        g["balls"] = self._in_headset(presses)
        g["cams"] = [self._in_headset(c[0] + VIEW_M * (c - c[0])) for c in cones]  # the page's cones are 1 m deep
        return g

    def _clear_dots(self, fix: Fix):
        self._fix, self._dots, self._voxels, self._dot_at, self._dots_sent = fix, np.empty((0, 3), int), {}, 0, 0

    def _add_dots(self, xyz, head):
        """New room-map points: a 10 cm cube gets its dot with the second point in it, as single ones are often wrong."""
        xyz = np.asarray(xyz, float).reshape(-1, 3)
        new = []
        for p in xyz[np.linalg.norm(xyz - head, axis=1) < DOT_FAR_M]:
            key = tuple(np.floor(p / DOT_M).astype(int))
            self._voxels[key] = n = self._voxels.get(key, 0) + 1
            if n == 2:
                new.append(p)
        if new:
            cm = np.round(100 * np.array(self._in_headset(new))).astype(int)
            with self._cv:
                self._dots = np.concatenate([self._dots, cm])[:DOTS_MAX]

    def dots(self):
        with self._cv:
            n = len(self._dots)
            if not n or not (self.scanning or self._finishing):
                return None
            at = self._dots_sent if self._dots_sent < n else self._dot_at if self._dot_at < n else 0  # new ones first
            part = self._dots[at:at + DOTS_PER_PACKET]
            end = at + len(part)
            self._dot_at, self._dots_sent = end, max(self._dots_sent, end)
            return {"type": "dots", "id": self._scan_id, "at": at, "n": n, "p": part.ravel().tolist()}

    # --- upload side (HTTP threads) ---
    def _refusal(self) -> str | None:
        if self._closed:
            return "scan step closed"
        if not self.scanning:
            return "not scanning"
        if len(self._q) + self._busy >= self.QUEUE_MAX:
            return "busy"
        return None

    def submit(self, meta, jpeg: bytes) -> str | None:
        """Queues one headset frame; returns an error text, or None when accepted."""
        with self._cv:
            err = self._refusal()
        if err:
            return err
        try:
            f = parse_frame(meta, jpeg)
        except ValueError as e:
            return f"bad frame: {e}"
        fix = Fix() if self.link is None else self.link.fix
        f = fix.frame(f)
        if f.floor_y is not None:
            f.floor_y += fix.shift[1]
        with self._cv:
            err = self._refusal()  # the scan may have ended or the step closed while decoding
            if err:
                return err
            self._q.append((f, jpeg))
            self._cv.notify_all()
        return None

    def join(self, timeout: float = 10.0) -> bool:
        with self._cv:
            return self._cv.wait_for(lambda: self._closed or not (self._q or self._busy or self._finishing), timeout)

    def close(self):
        with self._cv:
            self._closed, worker, finishing = True, self._worker, self._finishing
            self.scanning = False
            self._q.clear()
            self._cv.notify_all()
        # a running finish is waited for: the step that replaces this one reads the calibration it saves
        if worker is not None and worker is not threading.current_thread():
            worker.join(timeout=self.FINISH_WAIT_S if finishing else 2.0)

    # --- scan view (HTTP threads: read the published snapshot only, draw and encode outside the lock) ---
    def scan_state(self) -> dict:
        with self._cv:
            snap, msgs, floor = self._snap, dict(self._msgs), self._floor()
            out = {"scanning": self.scanning, "scan_id": self._scan_id, "frames": len(self._kept),
                   "floor_y": floor, "points": len(self._xyz)}
        out |= {"path": snap.get("path", []), "arrows": snap.get("arrows", [])}
        cams = snap.get("cams", {})
        out["cameras"] = [{"name": c, "color": CAMERA_COLORS[i % len(CAMERA_COLORS)], **(cams.get(c) or _unplaced(msgs.get(c)))}
                          for i, c in enumerate(self.cameras)]
        return out

    def points_since(self, n: int) -> dict:
        with self._cv:
            xyz, rgb = self._xyz, self._rgb
        n = max(n, 0)
        xyz, rgb = xyz[n:n + POINTS_PER_CALL], rgb[n:n + POINTS_PER_CALL]
        return {"start": n, "xyz": np.round(xyz.astype(float), 3).ravel().tolist(), "rgb": rgb.ravel().tolist()}

    def best_jpeg(self, camera) -> bytes | None:
        with self._cv:
            return self._best.get(camera)

    def still_jpeg(self, camera) -> bytes | None:
        """The camera's still with its keypoints: matched-only yellow, located blue, solve inliers green; covered cells tinted."""
        with self._cv:
            image, draw = self._images.get(camera), self._snap.get("draw", {}).get(camera)
        if image is None or draw is None:
            return None
        kp, seen, located, inliers, cells = draw
        h, w = image.shape[:2]
        s = min(1.0, STILL_JPEG_W / w)
        img = cv2.resize(image, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else image.copy()
        h, w = img.shape[:2]
        tint = img.copy()
        for r, c in zip(*np.nonzero(cells)):
            cv2.rectangle(tint, (c * w // GRID, r * h // GRID), ((c + 1) * w // GRID, (r + 1) * h // GRID), (255, 255, 255), -1)
        img = cv2.addWeighted(tint, 0.15, img, 0.85, 0)
        for idx, color in ((seen, (0, 255, 255)), (located, (255, 128, 0)), (inliers, (0, 200, 0))):  # later ones on top
            for x, y in np.round(kp[idx] * s).astype(int):
                cv2.circle(img, (int(x), int(y)), 3, color, -1)
        return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()

    # --- worker ---
    def _run(self):
        try:
            self._setup()
            self._publish()
        except Exception as e:  # e.g. the matcher failed to load: frames are still stored
            with self._cv:
                self._note = f"setup error: {e!r}"
        store = None
        while True:
            with self._cv:
                self._cv.wait_for(lambda: self._q or self._closed or self._finishing)
                if self._closed and not self._finishing:  # a finish touches no camera, so it runs to the end
                    store, self._store = self._store, None
                    break
                if not self._q:
                    break  # finishing, and every frame sent before the finish has been handled
                item, self._busy = self._q.popleft(), True
            try:
                self._process(item)
            except Exception as e:  # a bad disk write must not kill the scan
                with self._cv:
                    self._note = f"frame error: {e!r}"
            finally:
                with self._cv:
                    self._busy = False
                    self._cv.notify_all()
        if store is not None:  # closed mid-scan: nothing was finished, so don't leave house photos behind
            if not self.keep_images:
                shutil.rmtree(store.dir, ignore_errors=True)
            return
        self._finish()

    def _publish(self, final=False):
        """Copies what the page shows into plain data for the HTTP threads (worker only: placements and the
        map are not thread-safe). shortcut: room-map points are sent once, so a point refined by a later
        frame keeps its first position on the page; resend changed points if the map looks smeared."""
        with self._cv:
            kept = list(self._kept)
        cams, draw = {}, {}
        for cam, p in self._places.items():
            r, hint = p.result, p.hint()
            located = p.located
            # the last solve's inliers can include points a later frame has since dropped from `located`
            inliers = np.array([i for i in (r.inliers if r else ()) if i in located], int)
            cone = view_cone(replace(p.calib, rvec=r.rvec, tvec=r.tvec)) if r and r.ok else None
            state = ("placed" if cam in self._saved else "not placed") if final else \
                ("ready" if hint.startswith("ready") else "matching")
            cams[cam] = {"state": state, "hint": hint, "frames_matched": p.frames_matched, "located": len(located),
                         "inliers": len(inliers), "reproj_px": float(r.reproj_px) if r and np.isfinite(r.reproj_px) else None,
                         "cells": p.cells().ravel().tolist(),
                         "need": p.need()[0], "part": p.need()[1], "progress": p.progress(), "new": cam in self._lensless,
                         "cone": None if cone is None else np.round(cone, 3).tolist(),
                         "solve_points": np.round([located[i] for i in inliers], 3).ravel().tolist()}
            draw[cam] = (p.still.raw_kp, p.seen(), np.array(sorted(located), int), np.asarray(inliers, int), p.cells())
        snap = {"cams": cams, "draw": draw,
                "path": [np.round(k.center, 3).tolist() for k in kept],
                "arrows": [np.round(np.concatenate([k.center, 0.2 * k.forward]), 3).tolist() for k in kept]}
        xyz, rgb = self._xyz, self._rgb  # only the worker changes them
        if self._map is not None:
            new_xyz, new_rgb = self._map.points_since(len(xyz))
            if len(new_xyz) and kept:
                self._add_dots(new_xyz, kept[-1].center)
            xyz, rgb = np.concatenate([xyz, new_xyz]), np.concatenate([rgb, new_rgb])
        with self._cv:
            self._snap, self._xyz, self._rgb = snap, xyz, rgb

    def _say(self, camera, text):
        with self._cv:
            self._msgs[camera] = text

    def _setup(self):
        """Lens calibrations, stills and placements, before the first frame.
        shortcut: frames arriving meanwhile queue up to QUEUE_MAX and then get "busy" (a camera that is not open
        takes up to STILL_WAIT_S); grab stills in parallel with frame processing if that loses too much of a scan."""
        if self.matcher is None:
            return
        self._m = m = self.matcher()
        self._map = RoomMap(m.match)
        calibs = {}
        for cam in self.cameras:
            try:
                calibs[cam] = load_calib(cam, self.calib_dir)
                self._say(cam, WAITING)
            except FileNotFoundError:
                self._lensless.add(cam)
                self._say(cam, WAITING)
                if cam == self.camera:
                    calibs[cam] = None
                else:  # opening a camera can take STILL_WAIT_S: the walk goes on meanwhile
                    self._grabs.append(threading.Thread(target=self._grab_late, args=(cam, self._scan_id), daemon=True))
                    self._grabs[-1].start()
            except Exception as e:  # a corrupt file must not stop the scan for the others
                self._say(cam, f"lens calibration unreadable: {e!r}")
        for cam, calib in calibs.items():
            if self._closed:
                return
            try:
                self._say(cam, self._add_camera(cam, calib))
            except Exception as e:  # one camera's still or features must not stop the scan for the others
                self._say(cam, f"setup failed: {e!r}")

    def _grab_late(self, cam, scan_id):
        try:
            image, err = self.grab_still(cam), f"no still from the camera in {self.STILL_WAIT_S:.0f} s"
        except Exception as e:
            image, err = None, f"no still: {e!r}"
        with self._cv:
            if self._closed or self._scan_id != scan_id:
                return
            if image is None:
                self._msgs[cam] = err
            else:
                self._arrived[cam] = image

    def _take_late(self):
        """Starts the cameras whose still has arrived since, and shows them the walk so far."""
        with self._cv:
            arrived, self._arrived = self._arrived, {}
        for cam, image in arrived.items():
            try:
                self._start(cam, image, None)
                for pose, feats in self._walk:
                    self._add_frame(cam, pose, feats)
                self._say(cam, self._places[cam].hint())
            except Exception as e:  # as in _setup
                self._say(cam, f"setup failed: {e!r}")

    def _add_camera(self, cam, calib) -> str:
        """Gets and checks the camera's still, starts its placement; returns the camera's status text."""
        if cam == self.camera:
            with self._cv:
                self._cv.wait_for(lambda: self._still is not None or self._closed, self.STILL_WAIT_S)
                image, self._still, self._want_still = self._still, None, False
        else:
            try:
                image = self.grab_still(cam)
            except Exception as e:
                return f"no still: {e!r}"
        # closed meanwhile: close() stopped waiting for this worker, so a new step may already use the matcher
        if self._closed:
            return "closed"
        if image is None:
            return f"no still from the camera in {self.STILL_WAIT_S:.0f} s"
        if calib is not None and (err := _size_error(image, calib)):
            return err
        self._start(cam, image, calib)
        return self._places[cam].hint() if cam in self._places else "closed"

    def _start(self, cam, image, calib, start=STARTS[0]):
        """Starts a camera's placement; calib None: with a generic lens, to be solved at the end."""
        self._store.add_still(cam, image)
        with self._cv:
            self._images[cam] = image
        known, calib = calib is not None, calib or generic_calib(cam, image.shape[1::-1], start)
        still = prepare_still(cam, image, calib, self._m)
        if self._closed and not self._finishing:
            return
        p = CameraPlacement(cam, still, calib, self._m.match)
        if not known:
            p.ask = TOUCH_LENS
        self._places[cam] = p

    def _add_frame(self, cam, pose, feats) -> bool:
        p = self._places[cam]
        if not p.add_frame(pose, feats):
            return False
        idx = p.matched[pose.seq]
        self._found[cam, pose.seq] = feats.kp[idx], feats.desc[idx].astype(np.float16)
        return True

    def _process(self, item):
        f, jpeg = item
        with self._cv:
            if f.floor_y is not None:
                self._floors.append(f.floor_y)
            keep, store = keep_frame(self._last, f), self._store
        if keep:
            store.add_frame(f, jpeg)
            pose = FramePose(f.seq, f.K, f.rvec, f.tvec)  # not the HeadFrame: its image would stay in memory
            with self._cv:
                self._last = pose
                self._kept.append(pose)
            self._sizes.append(f.image.shape[1::-1])
            if self._m is not None:
                self._match(f, pose, jpeg)

    def _match(self, f, pose, jpeg):
        t0 = time.perf_counter()
        self._take_late()
        feats = self._m.extract(f.image, N_FRAME)
        self._walk.append((pose, replace(feats, desc=feats.desc.astype(np.float16))))
        hints, best = {}, {}
        with self._cv:
            presses = list(self._touches)
        done = self._touched(presses)
        n = len(self._lensless & self._places.keys())
        ask = "seen well: finish the scan" if done >= n else TOUCH_LENS + (f" ({done} of {n} done)" if n > 1 else "")
        for cam, p in self._places.items():
            if p.ask:
                p.ask = ask
            if self._add_frame(cam, pose, feats) and p.best_seq == pose.seq:
                best[cam] = jpeg
            hints[cam] = p.hint()
        new = self._map.add_frame(f, feats)
        # per-frame cost, for tuning keypoint counts and map pairing against the headset's frame rate
        print(f"scan frame {f.seq}: {time.perf_counter() - t0:.2f} s "
              f"({len(feats.kp)} kp, {len(self._places)} cameras, {new} new map points)")
        with self._cv:
            self._msgs.update(hints)
            self._best.update(best)
        self._publish()

    def _keep_walk(self, floor, pressed, scan_id, out: list[str]) -> tuple[Area | None, Fix]:
        """Adds the walkthrough to the area; returns it and what takes this scan's positions to it."""
        if self.area_root is None or not self._walk:
            return None, Fix()
        try:
            area, fix = store_walk(self.area_root, Walk(scan_id, self._walk), floor, self._m.match, pressed)
        except Exception as e:  # e.g. a full disk: the cameras can still be placed
            out.append(f"map not saved: {e!r}")
            return None, Fix()
        if area is None:
            out.append("not added to the map: too short, and not a place it knows")
        elif area.id == scan_id and len(Area.all(self.area_root)) > 1:
            out.append("new map started: this place is not in the old one, which is unused until you scan there again")
        if self.link is not None:  # the headset's anchor shifted as much as the walk did
            self.link.fix = fix.after(self.link.fix)
        return area, fix

    def _solve_lenses(self, out: list[str]):
        """Finds the lens of every camera that has none or was touched; the ones that pass get it, with their pose."""
        with self._cv:
            touches = list(self._touches)
        free, own = {}, {}
        for cam, p in self._places.items():
            if cam not in self._lensless:
                if not touches:
                    continue
                r = p.finish()
                own[cam] = None if r.rvec is None else camera_center(r)
            elif len(p.located) < MIN_INLIERS:
                p = self._other_start(cam, p)
            free[cam] = fit_placement(p)
        touched, stray = match_touches(touches, self._places, free, own)
        for cam, p in self._places.items():
            fit = touched.get(cam) or (free[cam] if cam in self._lensless else None)
            if fit is not None and fit[1].ok:
                p.calib, p.result, p.ask = *fit, ""
                self._new_lens.add(cam)
            elif cam in self._lensless:
                p.ask = TOUCH_AGAIN if stray else TOUCH_LENS
            elif cam in touched:
                out.append(f"{cam} kept its lens: {UNCLEAR}")
        if stray:
            out.append("a B press was near no camera, or the walk shows too little of what that camera sees")

    def _other_start(self, cam, p) -> CameraPlacement:
        """Too little was recognised with the first generic lens: try the longer one on the whole walk."""
        found = {k: v for k, v in self._found.items() if k[0] == cam}
        self._start(cam, self._images[cam], None, STARTS[1])
        for k in found:
            del self._found[k]
        for pose, feats in self._walk:
            self._add_frame(cam, pose, feats)
        if len(self._places[cam].located) <= len(p.located):  # no better: keep the first, for its hint and drawing
            for k in [k for k in self._found if k[0] == cam]:
                del self._found[k]
            self._places[cam] = p
            self._found |= found
        return self._places[cam]

    def _place(self, floor, scan_id, out: list[str], area: Area | None, fix: Fix):
        """Final solve per camera; saves the ones that pass, in the area's frame if there is one.
        Appends one message per camera to out as it goes."""
        ask = "press A on the floor"
        self._work = "Solving the cameras"
        if area is not None:
            floor, ask = area.floor_y, "open Live and " + ask  # the caretaker takes the press there
        try:
            self._solve_lenses(out)
        except Exception as e:  # e.g. out of GPU memory: cameras that have a lens can still be placed
            out.append(f"lenses not solved: {e!r}")
        for cam in self.cameras:
            p = self._places.get(cam)
            if p is None:
                with self._cv:
                    msg = self._msgs.get(cam)
                self._outcomes[cam] = "late" if msg == WAITING else "failed"
                if msg:
                    out.append(f"{cam}: {'its picture came too late: scan again' if msg == WAITING else msg}")
                continue
            new = cam in self._new_lens
            r = p.result if new else p.finish()  # a solved lens came with its pose
            if r.ok and floor is not None:
                rvec, tvec = fix.pose(r.rvec, r.tvec)
                save_placement(self.calib_dir, cam, replace(r, rvec=rvec, tvec=tvec), floor, scan_id, p.calib if new else None)
                if area is not None:
                    area.save_reference(cam, reference_from(p, fix))
                self._saved.add(cam)
                self._outcomes[cam] = "placed"
                out.append(f"{cam} placed ({r.reproj_px:.1f} px)" + (", lens from this walk" if new else ""))
            else:
                if r.ok and cam in self._lensless:  # the lens is good: with it the caretaker can place the camera once there is a floor
                    save_calib(p.calib, self.calib_dir)
                need = p.need()[0]
                self._outcomes[cam] = "floor" if r.ok else need if need != "ask" else "again" if p.ask == TOUCH_AGAIN else "touch"
                out.append(f"{cam}: not placed: {ask if r.ok else r.hint}")

    def _map_arrays(self, kept, floor, scan_id) -> dict:
        """Everything a later re-run needs, and no pixels."""
        out = {"scan_id": np.array(scan_id), "floor_y": np.array(np.nan if floor is None else floor),
               "frame_seq": np.array([k.seq for k in kept]), "frame_K": np.array([k.K for k in kept]),
               "frame_size": np.array(self._sizes), "frame_rvec": np.array([k.rvec.ravel() for k in kept]),
               "frame_tvec": np.array([k.tvec.ravel() for k in kept]), **self._map.arrays()}
        for cam, p in self._places.items():
            st = p.still
            out |= {f"cam.{cam}.kp_u": st.feats.kp, f"cam.{cam}.kp_raw": st.raw_kp,
                    f"cam.{cam}.desc": st.feats.desc.astype(np.float16), f"cam.{cam}.size": np.array(st.feats.size),
                    f"cam.{cam}.Knew": st.Knew, f"cam.{cam}.frames": np.array(sorted(p.matched), int)}
        for (cam, seq), (kp, desc) in self._found.items():
            out[f"match.{cam}.{seq}.kp"], out[f"match.{cam}.{seq}.desc"] = kp, desc
        return out

    def _finish(self):
        with self._cv:
            store, kept, floor, note, pressed = self._store, list(self._kept), self._floor(), self._note, self._press is not None
        msgs = []
        try:
            if not kept:
                shutil.rmtree(store.dir, ignore_errors=True)
                text = "scan finished: no frames"
            else:
                try:
                    for t in self._grabs:
                        t.join(self.LATE_WAIT_S)
                    self._take_late()
                    store.save_meta(kept, floor)
                    self._work = "Building the map"
                    self._place(floor, store.dir.name, msgs, *self._keep_walk(floor, pressed, store.dir.name, msgs))
                    self._work = "Saving"
                    if self._map is not None:  # None: no matcher, frames only
                        store.save_map(self._map_arrays(kept, floor, store.dir.name))
                finally:
                    if not self.keep_images:
                        store.delete_images()
                text = " | ".join([f"scan finished: {len(kept)} frames"] + msgs)
        except Exception as e:  # placements already saved are still reported
            text = " | ".join([f"scan failed: {e!r}"] + msgs)
        try:
            self._publish(final=True)
        except Exception as e:  # the page would keep showing "matching"; the saved results are unaffected
            text += f" | scan view error: {e!r}"
        if note:  # e.g. the matcher failed to load: say why nothing was placed
            text += f" | {note}"
        with self._cv:
            self._result, self._finishing = text, False
            self._cv.notify_all()
