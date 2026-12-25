"""Re-run camera placement on a finished scan, to tune it without rescanning.

Source: the kept images when the scan folder has frames/ and stills/ (--keep-scan-images), else map.npz
(the stills' features, and for each frame the keypoints that matched a still). Frames are fed in increasing seq order.
"""
import argparse
import math
import re
from pathlib import Path

import cv2
import numpy as np

from eagleeye.config import load_calib
from eagleeye.features import N_FRAME, Features, Still, prepare_still
from eagleeye.headcam import FramePose
from eagleeye.placement import GRID, CameraPlacement, Result, save_placement
from eagleeye.scanstore import load_map, load_poses


def _failed(hint: str) -> Result:
    return Result(None, None, np.inf, np.zeros(0, int), np.zeros((GRID, GRID), bool), np.inf, False, hint)


def _from_images(d: Path, calib_dir, match, extract):
    """(floor, {camera: (calib error or None, placement)}, [(pose, features)]) from frames/ and stills/."""
    floor, poses = load_poses(d)
    places, failed = {}, {}
    for path in sorted((d / "stills").glob("*.jpg")):
        cam, image = path.stem, cv2.imread(str(path))
        try:
            calib = load_calib(cam, calib_dir)
        except FileNotFoundError:
            failed[cam] = _failed("needs lens calibration first")
            continue
        (h, w), size = image.shape[:2], calib.image_size
        if (w, h) != tuple(size):
            failed[cam] = _failed(f"still is {w}x{h}, lens calibration is for {size[0]}x{size[1]}")
            continue
        places[cam] = CameraPlacement(cam, prepare_still(cam, image, calib, extract), calib, match)
    for pose in poses:  # frames whose photo is missing are skipped
        jpg = d / "frames" / f"{pose.seq}.jpg"
        if jpg.exists() and places:
            feats = extract.extract(cv2.imread(str(jpg)), N_FRAME)
            for p in places.values():
                p.add_frame(pose, feats)
    return floor, places, failed


def _from_map(d: Path, calib_dir, match):
    m = load_map(d)
    floor = float(m["floor_y"])
    seqs = {int(s): i for i, s in enumerate(m["frame_seq"])}
    places, failed = {}, {}
    for cam in sorted({g[1] for k in m if (g := re.fullmatch(r"cam\.(.+)\.kp_u", k))}):
        try:
            calib = load_calib(cam, calib_dir)
        except FileNotFoundError:
            failed[cam] = _failed("needs lens calibration first")
            continue
        feats = Features(m[f"cam.{cam}.kp_u"], m[f"cam.{cam}.desc"].astype(np.float32), tuple(int(v) for v in m[f"cam.{cam}.size"]))
        p = places[cam] = CameraPlacement(cam, Still(cam, feats, m[f"cam.{cam}.kp_raw"], m[f"cam.{cam}.Knew"]), calib, match)
        for seq in sorted(int(s) for s in m[f"cam.{cam}.frames"]):
            i = seqs[seq]
            pose = FramePose(seq, m["frame_K"][i], m["frame_rvec"][i].reshape(3, 1), m["frame_tvec"][i].reshape(3, 1))
            kp, desc = m[f"match.{cam}.{seq}.kp"], m[f"match.{cam}.{seq}.desc"].astype(np.float32)
            p.add_frame(pose, Features(kp, desc, tuple(int(v) for v in m["frame_size"][i])))
    return (None if math.isnan(floor) else floor), places, failed


def _run(scan_dir, calib_dir, save, matcher):
    d = Path(scan_dir)
    if matcher is None:
        from eagleeye.features import Matcher  # kornia/torch only when there is something to match
        matcher = Matcher()
    if (d / "frames").is_dir() and (d / "stills").is_dir():
        floor, places, failed = _from_images(d, calib_dir, matcher.match, matcher)
    else:
        floor, places, failed = _from_map(d, calib_dir, matcher.match)
    results, saved = dict(failed), set()
    for cam, p in places.items():
        results[cam] = r = p.finish()
        if save and r.ok and floor is not None:
            save_placement(calib_dir, cam, r, floor, d.name)
            saved.add(cam)
    return results, floor, saved


def run(scan_dir: Path, calib_dir="calib", save=False, matcher=None) -> dict[str, Result]:
    """Placement result per camera. save=True also writes the passing ones into calib (with backup).
    matcher: features.Matcher (built here when None); map mode only uses its match()."""
    return _run(scan_dir, calib_dir, save, matcher)[0]


def main():
    ap = argparse.ArgumentParser(description="Re-run camera placement on a saved scan.")
    ap.add_argument("scan_dir", type=Path)
    ap.add_argument("--save", action="store_true", help="write passing placements into the calibration files")
    ap.add_argument("--calib-dir", default="calib")
    a = ap.parse_args()
    results, floor, saved = _run(a.scan_dir, a.calib_dir, a.save, None)
    for cam, r in results.items():
        if r.ok and floor is None:
            print(f"{cam}: not placed: press A on the floor")
        elif r.rvec is None:
            print(f"{cam}: not placed: {r.hint}")
        else:
            print(f"{cam}: {'placed' if r.ok else 'not placed'} | {r.reproj_px:.1f} px | {len(r.inliers)} inliers | "
                  f"{int(r.cells.sum())} cells | stable {r.stable_m:.3f} m | {r.hint}" + (" | saved" if cam in saved else ""))


if __name__ == "__main__":
    main()
