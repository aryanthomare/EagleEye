"""Looks after one camera and the headset in the background: places the camera again when it moved, and keeps the
link's fix right from single headset photos. One worker thread does the matching; the panel only hands things over."""
import threading
import time
from pathlib import Path
from typing import Callable

import numpy as np

from eagleeye.area import Area
from eagleeye.features import N_FRAME
from eagleeye.fix import Fix, FixFinder, locate
from eagleeye.headcam import HeadFrame, parse_frame
from eagleeye.scanstore import floor_ok
from eagleeye.watch import CameraWatch

UNSETTLED_S, SETTLED_S = 10.0, 120.0  # between headset photos
SILENT_S = 10.0  # a headset back after this long may have found its anchor again somewhere else
SAY_S = 10.0


class Caretaker:
    def __init__(self, area_root: Path, calib_dir, matcher: Callable, link, clock=time.monotonic):
        """matcher: zero-argument factory of a features.Matcher."""
        self.area_root, self.calib_dir, self.matcher, self.link, self.clock = area_root, calib_dir, matcher, link, clock
        self._cv, self._stop = threading.Condition(), threading.Event()
        self._watch: CameraWatch | None = None  # None: paused
        self._frame = self._photo = self._placed = self._floor = None
        self._looking = self._busy = False  # a camera check is queued or running; anything is running
        self._finder, self._photo_t, self._pose_t = FixFinder(), 0.0, None
        self._said, self._said_t, self._error = "", 0.0, ""
        self._worker = threading.Thread(target=self._run, daemon=True)
        self._worker.start()

    # --- panel side ---
    def watch(self, camera: str | None) -> None:
        """The camera to look after; None pauses everything, and work in progress is dropped unsaved."""
        with self._cv:
            if camera == (None if self._watch is None else self._watch.camera):
                return
            self._watch = camera and CameraWatch(camera, self.calib_dir, self.area_root, self.matcher, self._stop.wait)
            self._frame, self._photo, self._floor, self._looking, self._error = None, None, None, False, ""
            self._finder.unsettle()
            self._photo_t = self.clock()

    def on_frame(self, frame) -> None:
        with self._cv:
            if self._watch is not None and not self._looking and self.clock() >= self._watch.next_t:
                self._frame, self._looking = frame.copy(), True
                self._cv.notify_all()

    def on_headset(self) -> None:
        """A pose arrived."""
        with self._cv:
            now = self.clock()
            if self._pose_t is None or now - self._pose_t > SILENT_S:
                self._finder.unsettle()
                self._photo_t = now
            self._pose_t = now

    def on_floor(self, y: float) -> None:
        """An A press: the height of the floor, for an area that has none."""
        with self._cv:
            if self._watch is not None:
                self._floor = float(y)
                self._cv.notify_all()

    def wants_photo(self) -> bool:
        with self._cv:
            now = self.clock()
            due = (self._watch is not None and self._photo is None and now >= self._photo_t
                   and self._pose_t is not None and now - self._pose_t <= SILENT_S)
        return due and Area.current(self.area_root) is not None

    def submit(self, meta, jpeg: bytes) -> str | None:
        """One headset photo; returns an error text, or None when accepted."""
        if not self.wants_photo():
            return "not wanted"
        try:
            f = parse_frame(meta, jpeg)
        except ValueError as e:
            return f"bad frame: {e}"
        with self._cv:
            if self._watch is None or self._photo is not None:
                return "not wanted"
            self._photo = f
            self._cv.notify_all()
        return None

    def take_placed(self) -> str | None:
        """The camera placed again since the last call."""
        with self._cv:
            cam, self._placed = self._placed, None
            return cam

    @property
    def note(self) -> str:
        with self._cv:
            said = self._said if self.clock() - self._said_t < SAY_S else ""
            return " | ".join(t for t in (self._watch.note if self._watch else "", said, self._error) if t)

    def join(self, timeout=10.0) -> bool:
        """Waits until nothing is queued or running."""
        with self._cv:
            return self._cv.wait_for(lambda: self._frame is None and self._photo is None and self._floor is None
                                     and not self._busy, timeout)

    def close(self) -> None:
        self._stop.set()
        with self._cv:
            self._watch = None
            self._cv.notify_all()
        self._worker.join(timeout=2.0)

    # --- worker ---
    def _run(self):
        while True:
            with self._cv:
                self._cv.wait_for(lambda: self._stop.is_set() or self._photo is not None or self._frame is not None
                                  or self._floor is not None)
                if self._stop.is_set():
                    return
                watch, photo, frame, self._busy = self._watch, self._photo, None, True
                floor, self._floor = self._floor, None
                if photo is None:
                    frame, self._frame = self._frame, None
            error = ""
            try:
                if floor is not None:
                    self._set_floor(watch, floor)
                if photo is not None:
                    self._look_from_headset(watch, photo)
                elif frame is not None and watch.check(frame, self.clock(), lambda: self._watch is watch):
                    with self._cv:
                        self._placed = watch.camera
            except Exception as e:  # out of GPU memory, a damaged file: say so and try again at the next look
                error = f"self-correction error: {e!r}"
            with self._cv:
                self._busy = False
                if self._watch is watch:
                    self._error = error
                    if frame is not None:
                        self._looking = False
                    if photo is not None:
                        self._photo = None
                        self._photo_t = self.clock() + (SETTLED_S if self._finder.settled else UNSETTLED_S)
                self._cv.notify_all()

    def _set_floor(self, watch: CameraWatch, y: float) -> None:
        area = Area.current(self.area_root)
        if area is None or area.floor_y is not None:
            return
        ok = floor_ok([p for p, _ in area.frames()], y)
        with self._cv:
            if self._watch is not watch:
                return
            if ok:
                area.set_floor(y)
                watch.floor_known()
            self._said, self._said_t = "floor set" if ok else "floor press ignored: touch the floor itself", self.clock()

    def _look_from_headset(self, watch: CameraWatch, f: HeadFrame) -> None:
        area = Area.current(self.area_root)
        if area is None:
            return
        self._finder.fix = self.link.fix  # a scan may have changed it
        m = self.matcher()
        found = locate(self._finder.fix.frame(f), m.extract(f.image, N_FRAME), area.frames(), m.match)
        with self._cv:
            if self._watch is not watch:  # e.g. a scan started: it must keep one frame of reference
                return
            old: Fix = self._finder.fix
            if self._finder.add(f, found):
                self.link.fix = self._finder.fix
                self._said_t = self.clock()
                self._said = f"headset was off by {100 * old.gap(self._finder.fix, f.center)[0]:.0f} cm, corrected"
            elif found is None and not self._finder.settled:
                self._said, self._said_t = "headset photo not recognised: stand up and look across the room", self.clock()
        where = "not found" if found is None else "{:.0f} cm / {:.1f} deg from the fix in use".format(
            *np.multiply(old.gap(Fix.between(f, found)[0], f.center), (100, 1)))
        print(f"headset photo {f.seq}: {where}, settled {self._finder.settled}", flush=True)
