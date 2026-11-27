"""Render the textured arena from each real camera's pose and compare with its (undistorted) clean plate."""
import sys
from pathlib import Path
import numpy as np
import cv2
from cams import load_cams
from scene import Arena, pinhole_rays

sess = Path(sys.argv[1])
cams = load_cams(next(sess.glob("*calibration.toml")))
arena = Arena(sess)
rows = []
for c in cams:
    W, H = c.size
    rend = arena.trace(c.center, pinhole_rays(c)).reshape(H, W)
    real = cv2.undistort(cv2.imread(str(sess / "clean_plates" / f"{c.serial}.png"), 0), c.K, c.dist)
    pair = np.hstack([real, rend.clip(0, 255).astype(np.uint8)])
    pair = cv2.resize(pair, (800, int(800 * H / (2 * W))))
    cv2.putText(pair, f"{c.serial}  real | rendered", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 255, 1)
    rows.append(cv2.copyMakeBorder(pair, 0, 400 - pair.shape[0], 0, 0, cv2.BORDER_CONSTANT))
cv2.imwrite(str(sess / "validate_scene.jpg"), np.vstack(rows))
