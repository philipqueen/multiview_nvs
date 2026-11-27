"""Per-pixel confidence for rendered views: how coarse the source camera data is, as seen from the viewer.

For a rendered pixel whose ray hits arena surface point X (normal n), each camera c that sees X contributes one
camera pixel covering about  dist_c / f_c / cos(theta_c)  mm of surface (stretched by its obliquity). Seen from the
viewer at O (distance d, obliquity theta_e) that patch subtends about  footprint * cos(theta_e) / d  radians.
The value reported is the blend-weight-weighted mean over cameras (same weights as the renderer), in degrees:
"one source-camera pixel spans this many degrees of the eye's view". Small = sharp; compare with the render's own
pixel size to see where the eye view is oversampling blurry camera data.
"""
import numpy as np


def classify_surfaces(X, surf):
    """index of the nearest arena plane for each point, plus its (inward) normal."""
    names = list(surf)
    d = np.stack([np.abs((X - np.array(surf[k]["origin"])) @ np.array(surf[k]["normal"])) for k in names], 1)
    i = np.argmin(d, 1)
    normals = np.array([surf[k]["normal"] for k in names], float)[i]
    return i, normals


def source_resolution(X, valid, O, cams, surf, view_power):
    """X (N,3) world points, valid (N,) bool (on an arena surface, has data), O (3,) viewer -> (N,) degrees."""
    out = np.full(len(X), np.nan)
    if not valid.any():
        return out
    Xv = X[valid]
    _, n = classify_surfaces(Xv, surf)
    V = Xv - O
    d_e = np.linalg.norm(V, axis=1)
    cos_e = np.abs(np.sum(V * n, 1)) / d_e
    a = 2 if view_power > 0 else 4
    acc = np.zeros(len(Xv)); ws = np.zeros(len(Xv))
    for c in cams:
        ray = c.center - Xv
        dist = np.linalg.norm(ray, axis=1)
        cos_c = np.sum(ray * n, 1) / dist
        uv, z = c.project(Xv)
        W, H = c.size
        ok = (cos_c > 0.05) & (z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < W - 1) & (uv[:, 1] >= 0) & (uv[:, 1] < H - 1)
        w = (cos_c ** 2 / (dist / 1000) ** 2) ** a
        if view_power > 0:
            sim = np.clip((1 + np.sum((V / d_e[:, None]) * (-ray / dist[:, None]), 1)) / 2, 1e-6, 1)
            w = w * sim ** view_power
        w = np.where(ok, w, 0)
        foot = dist / c.K[0, 0] / np.maximum(cos_c, 0.05)
        acc += w * foot; ws += w
    res = np.where(ws > 0, acc / np.maximum(ws, 1e-30), np.nan) * cos_e / d_e
    out[valid] = np.degrees(res)
    return out


def angles(dirs_cam):
    """camera-frame unit dirs (x right, y down, z forward) -> (N,2) [x_deg (right +), y_deg (up +)]."""
    x = np.degrees(np.arctan2(dirs_cam[:, 0], dirs_cam[:, 2]))
    y = np.degrees(np.arcsin(np.clip(-dirs_cam[:, 1], -1, 1)))
    return np.stack([x, y], 1)
