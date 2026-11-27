"""Diagnostic: project each clean plate onto the plane z=Z (top-down ortho map) to locate arena edges."""
import sys
from pathlib import Path
import numpy as np
import cv2
from cams import load_cams

sess = Path(sys.argv[1])
Z = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
cams = load_cams(next(sess.glob("*calibration.toml")))
r, s = 800, 2.0
xs = np.arange(-r, r, s)
X, Y = np.meshgrid(xs, -xs)  # image row 0 = +y
P = np.stack([X.ravel(), Y.ravel(), np.full(X.size, Z)], 1)
tiles = []
for c in cams:
    img = cv2.imread(str(sess / "clean_plates" / f"{c.serial}.png"), 0)
    uv, d = c.project(P)
    m = cv2.remap(img, uv[:, 0].reshape(X.shape).astype(np.float32), uv[:, 1].reshape(X.shape).astype(np.float32),
                  cv2.INTER_LINEAR, borderValue=0)
    m[(d <= 0).reshape(X.shape)] = 0
    for v in range(-r, r + 1, 200):  # 200 mm grid, labels at origin
        i = int((v + r) / s)
        m[:, min(i, m.shape[1] - 1)] = 255
        m[min(i, m.shape[0] - 1), :] = 255
    cv2.putText(m, c.serial, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, 255, 2)
    tiles.append(m)
tiles.append(np.zeros_like(tiles[0]))
grid = np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])])
cv2.imwrite(str(sess / f"orthomap_z{int(Z)}.jpg"), cv2.resize(grid, None, fx=0.5, fy=0.5))
