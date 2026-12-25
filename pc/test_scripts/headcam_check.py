"""Checks headset scan frames against the anchor gizmo: draws the house axes with each frame's K and pose.

    cd pc
    python test_scripts/headcam_check.py "<scan dir>"    # needs a scan run with --keep-scan-images

Writes <scan dir>/check/<seq>.jpg. The drawn axes match the gizmo's cubes: red +x, green +y,
blue Unity +z (house -z), 0.1 m each. They should sit on the real gizmo within ~10 px.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from eagleeye.geometry import unity_to_house

AXES = unity_to_house(np.vstack([np.zeros(3), np.eye(3) * 0.1]))  # origin, x, y, z tips (the gizmo is built in Unity axes)
COLORS = [(0, 0, 255), (0, 255, 0), (255, 0, 0)]  # BGR red, green, blue


def main(scan_dir: Path) -> None:
    meta = json.loads((scan_dir / "frames.json").read_text())
    out = scan_dir / "check"
    out.mkdir(exist_ok=True)
    seen = drawn = 0
    for f in meta["frames"]:
        img = cv2.imread(str(scan_dir / "frames" / f"{f['seq']}.jpg"))
        if img is None:
            continue
        K, rvec, tvec = np.array(f["K"]), np.array(f["rvec"]), np.array(f["tvec"])
        depth = (cv2.Rodrigues(rvec)[0] @ AXES.T + tvec.reshape(3, 1))[2]
        px = cv2.projectPoints(AXES, rvec, tvec, K, None)[0].reshape(-1, 2)
        h, w = img.shape[:2]
        o = px[0]
        if depth[0] > 0 and 0 <= o[0] < w and 0 <= o[1] < h:
            seen += 1
        if (depth > 0).all():  # a point behind the camera projects to nonsense
            for tip, col in zip(px[1:], COLORS):
                cv2.line(img, tuple(np.round(o).astype(int)), tuple(np.round(tip).astype(int)), col, 2, cv2.LINE_AA)
        cv2.putText(img, f"seq {f['seq']}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.imwrite(str(out / f"{f['seq']}.jpg"), img)
        drawn += 1
    print(f"{drawn} frames written to {out}; {seen} see the origin")
    print(f"saved floor (A press if made, else headset median): {meta.get('floor_y')}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(Path(sys.argv[1]))
