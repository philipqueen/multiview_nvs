"""Head occluder masks (snout, head-mounted eye cameras, ...) as seen from each eye.

Occluders are rigid in the skull frame and each eye sits at a fixed skull position, so the occluded set of
directions is constant per eye: precompute it once as an equirectangular lookup in head coordinates.
"""
import json
import numpy as np


def _hit_spheres(D, O, C, R):
    """D (N,3) unit dirs from origin O; spheres C (M,3), R (M,) -> (N,) bool any forward hit."""
    hit = np.zeros(len(D), bool)
    for c, r in zip(C, R):
        oc = O - c
        b = D @ oc
        disc = b * b - (oc @ oc - r * r)
        hit |= (disc > 0) & (-b + np.sqrt(np.maximum(disc, 0)) > 0)
    return hit


def _hit_ellipsoid(D, O, c, axes):
    s = 1.0 / np.asarray(axes)
    Ds = D * s; Os = (O - c) * s
    A = np.sum(Ds * Ds, 1); B = 2 * Ds @ Os; Cc = Os @ Os - 1
    disc = B * B - 4 * A * Cc
    return (disc > 0) & ((-B + np.sqrt(np.maximum(disc, 0))) / (2 * A) > 0)


class OccluderMask:
    def __init__(self, json_path, eye_origin, ppd=4.0):
        occ = json.load(open(json_path))
        self.ppd = ppd
        W, H = int(360 * ppd), int(180 * ppd)
        az = np.deg2rad(180 - (np.arange(W) + 0.5) / ppd)
        el = np.deg2rad(90 - (np.arange(H) + 0.5) / ppd)
        AZ, EL = np.meshgrid(az, el)
        D = np.stack([np.cos(EL) * np.cos(AZ), np.cos(EL) * np.sin(AZ), np.sin(EL)], -1).reshape(-1, 3)
        O = np.asarray(eye_origin, float)
        self.masks = {}
        for g in sorted({o.get("group", "head") for k in ("tapered_capsules", "spheres", "ellipsoids") for o in occ.get(k, [])}):
            C, R = [], []
            for t in occ.get("tapered_capsules", []):  # union of spheres along the segment, 0.5 mm apart
                if t.get("group", "head") != g: continue
                p0, p1 = np.array(t["p0"]), np.array(t["p1"])
                n = max(2, int(np.linalg.norm(p1 - p0) / 0.5))
                s = np.linspace(0, 1, n)[:, None]
                C += list(p0 + s * (p1 - p0)); R += list(t["r0"] + s[:, 0] * (t["r1"] - t["r0"]))
            for sp in occ.get("spheres", []):
                if sp.get("group", "head") == g:
                    C.append(np.array(sp["c"])); R.append(sp["r"])
            hit = _hit_spheres(D, O, np.array(C), np.array(R)) if C else np.zeros(len(D), bool)
            for e in occ.get("ellipsoids", []):
                if e.get("group", "head") == g:
                    hit |= _hit_ellipsoid(D, O, np.array(e["c"]), e["axes"])
            self.masks[g] = hit.reshape(H, W)

    def lookup(self, d_head):
        """d_head (N,3) unit dirs in skull frame -> {group: (N,) bool occluded}."""
        az = np.degrees(np.arctan2(d_head[:, 1], d_head[:, 0]))
        el = np.degrees(np.arcsin(np.clip(d_head[:, 2], -1, 1)))
        H, W = next(iter(self.masks.values())).shape
        col = np.clip(((180 - az) * self.ppd).astype(int), 0, W - 1)
        row = np.clip(((90 - el) * self.ppd).astype(int), 0, H - 1)
        return {g: m[row, col] for g, m in self.masks.items()}
