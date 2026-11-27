"""Fit arena box: floor rectangle and wall planes, by multi-camera photo-consistency of clean plates.

A point on a real surface looks the same in every camera that sees it; off-surface points don't.
"""
import sys, json
from pathlib import Path
import numpy as np
import cv2
from cams import load_cams, bilinear

sess = Path(sys.argv[1])
cams = load_cams(next(sess.glob("*calibration.toml")))
plates = {c.serial: cv2.imread(str(sess / "clean_plates" / f"{c.serial}.png"), 0).astype(np.float32) for c in cams}


def sample(P):
    """P (N,3) -> (ncam,N) intensities, NaN where not visible in that camera."""
    out = np.full((len(cams), len(P)), np.nan, np.float32)
    for i, c in enumerate(cams):
        uv, d = c.project(P)
        w, h = c.size
        ok = (d > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < w - 1) & (uv[:, 1] >= 0) & (uv[:, 1] < h - 1)
        out[i, ok] = bilinear(plates[c.serial], uv[ok, 0], uv[ok, 1])
    return out


def consistency(P, min_views=3):
    S = sample(P)
    n = np.sum(~np.isnan(S), 0)
    sd = np.nanstd(S, 0)
    sd[n < min_views] = np.nan
    return sd, np.nanmean(S, 0)


# floor: per-point cross-camera std at z=0; floor = low std & bright
s = 2.0
xs = np.arange(-800, 800, s)
X, Y = np.meshgrid(xs, xs)
sd, mu = consistency(np.stack([X.ravel(), Y.ravel(), np.zeros(X.size)], 1))
sd, mu = sd.reshape(X.shape), mu.reshape(X.shape)
floor = (sd < 25) & (mu > 80)
floor = cv2.morphologyEx(floor.astype(np.uint8), cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
n, lab, stats, _ = cv2.connectedComponentsWithStats(floor)
big = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
ys_, xs_ = np.nonzero(lab == big)
col = np.bincount(xs_, minlength=X.shape[1]); row = np.bincount(ys_, minlength=X.shape[0])
xin = xs[col > 0.5 * col.max()]; yin = xs[row > 0.5 * row.max()]
x0, x1, y0, y1 = xin.min(), xin.max(), yin.min(), yin.max()
print(f"floor approx x[{x0:.0f},{x1:.0f}] y[{y0:.0f},{y1:.0f}]")

# walls: for each side, sweep plane offset; pick offset minimizing median cross-camera std over the
# textured (mountain photo) band, central 80% along the wall
def wall_pts(axis, off, z):
    lo, hi = (y0, y1) if axis == "x" else (x0, x1)
    m = 0.1 * (hi - lo)
    a, b = np.meshgrid(np.arange(lo + m, hi - m, 4.0), z)
    if axis == "x":
        return np.stack([np.full(a.size, off), a.ravel(), b.ravel()], 1)
    return np.stack([a.ravel(), np.full(a.size, off), b.ravel()], 1)

zs = np.arange(60, 320, 4.0)
walls = {}
for name, axis, base, sgn in [("xmin", "x", x0, -1), ("xmax", "x", x1, 1), ("ymin", "y", y0, -1), ("ymax", "y", y1, 1)]:
    offs = np.arange(base - 40 * sgn, base + 140 * sgn, 2.0 * sgn)
    curve = np.array([np.nanmedian(consistency(wall_pts(axis, o, zs), 2)[0]) for o in offs])
    i = int(np.nanargmin(curve))
    walls[name] = dict(offset=float(offs[i]), median_sd=float(curve[i]))
    if i in (0, len(offs) - 1):  # no interior minimum (e.g. wall only seen at grazing angles)
        walls[name]["needs_review"] = True
        print(f"WARNING: {name} wall has no clear photo-consistency minimum; check floor_fit / validate_scene and "
              f"set its offset in arena_fit.json by hand (floor-edge boundary), then rerun build_textures.py")
    print(name, walls[name], "curve:", " ".join(f"{o:.0f}:{c:.1f}" for o, c in zip(offs[::5], curve[::5])))

json.dump(dict(floor=dict(x0=float(x0), x1=float(x1), y0=float(y0), y1=float(y1)), walls=walls),
          open(sess / "arena_fit.json", "w"), indent=2)
