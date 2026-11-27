"""Ray-traced arena: textured box (floor + 4 walls, open top) + optional toy sphere."""
import json
from pathlib import Path
import numpy as np
import cv2
from cams import bilinear

SKY = 0.0  # rays leaving over the wall tops: no camera data -> black


class Arena:
    def __init__(self, sess):
        tdir = Path(sess) / "textures"
        self.surf = json.load(open(tdir / "surfaces.json"))
        self.tex = {k: cv2.imread(str(tdir / f"{k}.png"), 0).astype(np.float32) for k in self.surf}

    def trace(self, O, D, toy=None, toy_r=20.0, return_t=False):
        """O (3,) or (N,3) origins, D (N,3) unit dirs -> (N,) intensity."""
        O = np.broadcast_to(O, D.shape)
        N = len(D)
        best_t = np.full(N, np.inf); best_s = np.full(N, -1)
        names = list(self.surf)
        for i, k in enumerate(names):
            s = self.surf[k]
            n = np.array(s["normal"]); p0 = np.array(s["origin"])
            den = D @ n
            with np.errstate(divide="ignore", invalid="ignore"):
                t = ((p0 - O) @ n) / den
            hit = (den < 0) & (t > 1e-6) & (t < best_t)  # inward normals: rays from inside hit with den<0
            best_t[hit] = t[hit]; best_s[hit] = i
        out = np.full(N, SKY, np.float32)
        P = O + D * np.where(np.isfinite(best_t), best_t, 0)[:, None]
        for i, k in enumerate(names):
            m = best_s == i
            if not m.any():
                continue
            s = self.surf[k]
            rel = P[m] - np.array(s["origin"])
            a = rel @ np.array(s["u"]) / s["res"]
            b = rel @ np.array(s["v"]) / s["res"]
            img = self.tex[k]
            H, W = img.shape
            col = np.clip(a - 0.5, 0, W - 1.001)
            row = np.clip((H - 1) - (b - 0.5), 0, H - 1.001)  # textures stored with v flipped
            val = bilinear(img, col, row)
            if "top" in s:
                val = np.where(b * s["res"] > s["top"], SKY, val)
            out[m] = val
        if toy is not None and np.all(np.isfinite(toy)):
            # ray-sphere; Lambert shading from above
            oc = O - toy
            bq = np.sum(oc * D, 1); c = np.sum(oc * oc, 1) - toy_r ** 2
            disc = bq ** 2 - c
            th = -bq - np.sqrt(np.maximum(disc, 0))
            m = (disc > 0) & (th > 0) & (th < best_t)
            if m.any():
                nrm = (O[m] + D[m] * th[m, None] - toy) / toy_r
                out[m] = 70 + 150 * np.clip(0.5 + 0.5 * nrm[:, 2], 0, 1)
        return (out, best_t) if return_t else out


def fisheye_rays(fwd, up, fov_deg=180.0, size=480):
    """Equidistant fisheye. Returns (size*size,3) unit dirs and validity mask (inside image circle)."""
    f = fwd / np.linalg.norm(fwd)
    u = up - (up @ f) * f; u /= np.linalg.norm(u)
    r_ = np.cross(f, u)  # camera right
    g = (np.arange(size) + 0.5) / size * 2 - 1
    x, y = np.meshgrid(g, g)  # y down
    r = np.hypot(x, y)
    th = r * np.deg2rad(fov_deg) / 2
    ph = np.arctan2(y, x)
    d = (np.sin(th) * np.cos(ph))[..., None] * r_ - (np.sin(th) * np.sin(ph))[..., None] * u + np.cos(th)[..., None] * f
    return d.reshape(-1, 3), (r <= 1).ravel()


def pinhole_rays(cam):
    """Rays for a calibrated camera (undistorted pinhole), for validating the scene against clean plates."""
    W, H = cam.size
    u, v = np.meshgrid(np.arange(W) + 0.0, np.arange(H) + 0.0)
    pix = np.stack([u.ravel(), v.ravel(), np.ones(u.size)], 1)
    dc = pix @ np.linalg.inv(cam.K).T
    dw = dc @ cam.R  # R^T applied to row vectors
    return dw / np.linalg.norm(dw, axis=1, keepdims=True)
