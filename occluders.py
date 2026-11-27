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


def load_mesh(path):
    """Minimal OBJ / STL (ascii or binary) loader -> vertices (V,3), faces (F,3) int."""
    path = str(path)
    if path.lower().endswith(".obj"):
        V, F = [], []
        for line in open(path):
            p = line.split()
            if not p:
                continue
            if p[0] == "v":
                V.append([float(x) for x in p[1:4]])
            elif p[0] == "f":
                idx = [int(q.split("/")[0]) for q in p[1:]]
                idx = [i - 1 if i > 0 else len(V) + i for i in idx]
                F += [[idx[0], idx[k], idx[k + 1]] for k in range(1, len(idx) - 1)]
        return np.array(V, float), np.array(F, int)
    if path.lower().endswith(".stl"):
        raw = open(path, "rb").read()
        n = int.from_bytes(raw[80:84], "little") if len(raw) >= 84 else -1
        if n >= 0 and len(raw) == 84 + 50 * n:  # binary
            rec = np.frombuffer(raw[84:], dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), count=n)
            tri = rec["v"].astype(float)
        else:  # ascii
            vs = [list(map(float, l.split()[1:4])) for l in raw.decode(errors="ignore").splitlines() if l.strip().startswith("vertex")]
            tri = np.array(vs, float).reshape(-1, 3, 3)
        return tri.reshape(-1, 3), np.arange(len(tri) * 3).reshape(-1, 3)
    raise ValueError(f"unsupported mesh format: {path} (use .obj or .stl)")


def mesh_mask(V, F, eye_origin, ppd=4.0):
    """Directions (equirect, skull frame) covered by a mesh as seen from eye_origin: rasterise every triangle."""
    W, H = int(360 * ppd), int(180 * ppd)
    D = V - np.asarray(eye_origin, float)
    r = np.linalg.norm(D, axis=1)
    az = np.degrees(np.arctan2(D[:, 1], D[:, 0])); el = np.degrees(np.arcsin(np.clip(D[:, 2] / r, -1, 1)))
    px = np.stack([(180 - az) * ppd, (90 - el) * ppd], 1)
    tri = px[F]
    keep = np.ptp(tri[:, :, 0], axis=1) < W / 2  # skip triangles wrapping around az = +-180
    mask = np.zeros((H, W), np.uint8)
    import cv2
    cv2.fillPoly(mask, [t.round().astype(np.int32) for t in tri[keep]], 1)
    return mask.astype(bool)
