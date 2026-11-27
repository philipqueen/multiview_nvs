"""Camera model from the freemocap/anipose calibration toml (OpenCV convention, mm)."""
import tomllib
import numpy as np
import cv2


class Cam:
    def __init__(self, d):
        self.serial = d["name"].split("_")[0]
        self.size = tuple(d["size"])  # (w, h)
        self.K = np.array(d["matrix"], float)
        self.dist = np.array(d["distortions"], float)
        self.rvec = np.array(d["rotation"], float)
        self.t = np.array(d["translation"], float)
        self.R = cv2.Rodrigues(self.rvec)[0]
        self.center = -self.R.T @ self.t  # camera position in world

    def project(self, X):
        """X: (N,3) world mm -> (N,2) distorted pixel coords, (N,) depth along optical axis."""
        Xc = X @ self.R.T + self.t
        uv, _ = cv2.projectPoints(X.reshape(-1, 1, 3), self.rvec, self.t, self.K, self.dist)
        return uv.reshape(-1, 2), Xc[:, 2]


def bilinear(img, u, v):
    """Sample img (H,W[,C]) at float pixel coords u (x), v (y); coords must be inside [0,W-1)x[0,H-1)."""
    u0 = np.floor(u).astype(int); v0 = np.floor(v).astype(int)
    fu = u - u0; fv = v - v0
    if img.ndim == 3:
        fu = fu[:, None]; fv = fv[:, None]
    return ((1 - fu) * (1 - fv) * img[v0, u0] + fu * (1 - fv) * img[v0, u0 + 1]
            + (1 - fu) * fv * img[v0 + 1, u0] + fu * fv * img[v0 + 1, u0 + 1])


def load_cams(toml_path):
    with open(toml_path, "rb") as f:
        c = tomllib.load(f)
    return [Cam(v) for k, v in sorted(c.items()) if k.startswith("cam_")]
