"""Bake textures for the arena box (floor + 4 walls) by blending the clean plates of all cameras.

Each surface is a rectangle (origin o, unit axes u, v, extents) sampled at RES mm/px. Per texel, cameras that
see it are blended with weight = (cos of viewing angle)^2 / distance^2 (frontal + close views win).
"""
import sys, json
from pathlib import Path
import numpy as np
import cv2
from cams import load_cams, bilinear

RES = 1.0  # mm per texel
WALL_H = 1000.0

sess = Path(sys.argv[1])
cams = load_cams(next(sess.glob("*calibration.toml")))
plates = {c.serial: cv2.imread(str(sess / "clean_plates" / f"{c.serial}.png"), 0).astype(np.float32) for c in cams}
fit = json.load(open(sess / "arena_fit.json"))
w = fit["walls"]
X0, X1, Y0, Y1 = w["xmin"]["offset"], w["xmax"]["offset"], w["ymin"]["offset"], w["ymax"]["offset"]

# name: origin, u axis, v axis, u length, v length, inward normal
ex, ey, ez = np.eye(3)
surfaces = {
    "floor": ([X0, Y0, 0], ex, ey, X1 - X0, Y1 - Y0, ez),
    "wall_xmin": ([X0, Y0, 0], ey, ez, Y1 - Y0, WALL_H, ex),
    "wall_xmax": ([X1, Y0, 0], ey, ez, Y1 - Y0, WALL_H, -ex),
    "wall_ymin": ([X0, Y0, 0], ex, ez, X1 - X0, WALL_H, ey),
    "wall_ymax": ([X0, Y1, 0], ex, ez, X1 - X0, WALL_H, -ey),
}

out = sess / "textures"
out.mkdir(exist_ok=True)
meta = {}
for name, (o, u, v, lu, lv, n) in surfaces.items():
    o = np.array(o, float)
    a, b = np.meshgrid(np.arange(0, lu, RES) + RES / 2, np.arange(0, lv, RES) + RES / 2)
    P = o + a.reshape(-1, 1) * u + b.reshape(-1, 1) * v
    acc = np.zeros(len(P)); wsum = np.zeros(len(P))
    for c in cams:
        ray = c.center - P
        dist = np.linalg.norm(ray, axis=1)
        cos = (ray @ n) / dist
        uv, d = c.project(P)
        W, H = c.size
        ok = (cos > 0.05) & (d > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < W - 1) & (uv[:, 1] >= 0) & (uv[:, 1] < H - 1)
        wt = np.where(ok, (cos ** 2 / (dist / 1000) ** 2) ** 4, 0)  # ^4: favor best view, avoid ghosting
        val = np.zeros(len(P)); val[ok] = bilinear(plates[c.serial], uv[ok, 0], uv[ok, 1])
        acc += wt * val; wsum += wt
    tex = np.where(wsum > 0, acc / np.maximum(wsum, 1e-9), 0).reshape(a.shape)
    # store with v increasing upward in image -> flip rows so row 0 = max v
    cv2.imwrite(str(out / f"{name}.png"), np.flipud(tex).clip(0, 255).astype(np.uint8))
    meta[name] = dict(origin=o.tolist(), u=u.tolist(), v=v.tolist(), lu=lu, lv=lv, normal=n.tolist(), res=RES)
    if name.startswith("wall"):  # wall top = where brightness of the central band falls off above the photo
        prof = tex[:, tex.shape[1] // 5: -tex.shape[1] // 5].mean(1)
        ref = np.median(prof[250:330])
        meta[name]["top"] = float(250 + np.argmax(prof[250:600] < 0.3 * ref))
        print("  top", meta[name]["top"])
    print(name, tex.shape, f"coverage {np.mean(wsum > 0):.2f}")
json.dump(meta, open(out / "surfaces.json", "w"), indent=2)
