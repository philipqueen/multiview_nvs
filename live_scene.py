"""Per-frame scene: arena surfaces re-textured from the live frames of all cameras, plus the toy
reconstructed (visual hull) from all cameras.

- Surfaces: each texel is a fixed 3D point, so its pixel position in every camera is precomputed once;
  per frame we remap the 5 live frames and blend them (best-view weighting), skipping pixels covered by the
  ferret/toy (masked geometrically from their 3D tracks). Texels no unmasked camera sees fall back to the
  median clean plate. Anything that changes on a surface (e.g. a monitor) comes through frame by frame.
- Toy: voxel grid around the tracked toy; keep voxels whose projection is foreground (live vs clean plate)
  in all-but-one of the cameras that see it; colour surface voxels from the cameras that see them.
"""
import json
from pathlib import Path
import numpy as np
import cv2
from scipy import ndimage
from cams import bilinear
from scene import Arena

BODY = [("nose", "spine_t1", 40), ("spine_t1", "sacrum", 45), ("sacrum", "tail_tip", 20)]
HEAD_PTS = [("nose", 25), ("left_eye", 25), ("right_eye", 25), ("left_ear", 25), ("right_ear", 25),
            ("base", 25), ("left_cam_tip", 15), ("right_cam_tip", 15)]


class LiveArena(Arena):
    def __init__(self, sess, cams, res=1.5, margin=10.0, view_power=32.0, lo=4):
        """view_power > 0: per-view weighting by how closely each camera's line of sight to a texel matches the
        viewer's (weight = resolution^2 * ((1 + cos angle)/2)^view_power). 0: fixed best-view weighting."""
        sess = Path(sess)
        base = json.load(open(sess / "textures" / "surfaces.json"))
        self.cams, self.view_power, self.lo = cams, view_power, lo
        clean = {c.serial: cv2.imread(str(sess / "clean_plates" / f"{c.serial}.png"), 0).astype(np.float32) for c in cams}
        self.surf, self.tex, self.static, self.maps, self.P_lo, self.cur = {}, {}, {}, {}, {}, {}
        for name, s in base.items():
            o, u, v, n = (np.array(s[k]) for k in ("origin", "u", "v", "normal"))
            lv = s["lv"] if "top" not in s else s["top"] + margin
            W, H = int(np.ceil(s["lu"] / res)), int(np.ceil(lv / res))
            lv = H * res
            A, B = np.meshgrid((np.arange(W) + 0.5) * res, lv - (np.arange(H) + 0.5) * res)  # row 0 = top (max v)
            P = (o + A.reshape(-1, 1) * u + B.reshape(-1, 1) * v)
            Plo = P.reshape(H, W, 3)[::lo, ::lo]
            per, acc, ws = [], 0, 0
            for c in cams:
                ray = c.center - P
                dist = np.linalg.norm(ray, axis=1)
                cos = (ray @ n) / dist
                uv, d = c.project(P)
                cw, ch = c.size
                ok = (cos > 0.05) & (d > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < cw - 1) & (uv[:, 1] >= 0) & (uv[:, 1] < ch - 1)
                rw = np.where(ok, cos ** 2 / (dist / 1000) ** 2, 0).reshape(H, W).astype(np.float32)
                mx = np.where(ok, uv[:, 0], -10).reshape(H, W).astype(np.float32)
                my = np.where(ok, uv[:, 1], -10).reshape(H, W).astype(np.float32)
                cd = Plo - c.center
                cd = (cd / np.linalg.norm(cd, axis=-1, keepdims=True)).astype(np.float32)  # camera -> texel
                per.append((c.serial, mx, my, rw, cd))
                acc = acc + rw ** 4 * cv2.remap(clean[c.serial], mx, my, cv2.INTER_LINEAR); ws = ws + rw ** 4
            self.maps[name] = per
            self.P_lo[name] = Plo.astype(np.float32)
            self.static[name] = np.where(ws > 0, acc / np.maximum(ws, 1e-12), 0).astype(np.float32)
            self.tex[name] = self.static[name].copy()
            self.surf[name] = dict(s, res=res, lv=lv)

    def update(self, frames, fg):
        """frames/fg: {serial: float32 gray image / uint8 mask (1 = ferret/toy)} for the current frame.
        Samples every camera once; call view(O) before tracing from viewpoint O."""
        a = 2 if self.view_power > 0 else 4
        for name, per in self.maps.items():
            cur = []
            for serial, mx, my, rw, cd in per:
                val = cv2.remap(frames[serial], mx, my, cv2.INTER_LINEAR)
                m = cv2.remap(fg[serial], mx, my, cv2.INTER_NEAREST, borderValue=1)
                cur.append((val, rw ** a * (m == 0), cd))
            self.cur[name] = cur
        if self.view_power <= 0:
            self.view(None)

    def view(self, O):
        """blend the current frame's camera samples for a viewer at O (world mm)."""
        for name, cur in self.cur.items():
            H, W = self.static[name].shape
            if self.view_power > 0:
                V = self.P_lo[name] - O
                V /= np.linalg.norm(V, axis=-1, keepdims=True)
            acc = 0; ws = 0
            for val, avail, cd in cur:
                if self.view_power > 0:
                    sim = np.clip((1 + np.sum(V * cd, -1)) / 2, 1e-6, 1)
                    dw = cv2.resize(np.exp(self.view_power * np.log(sim)).astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
                    w = avail * dw
                else:
                    w = avail
                acc = acc + w * val; ws = ws + w
            self.tex[name] = np.where(ws > 1e-20, acc / np.maximum(ws, 1e-20), self.static[name])


def _capsule(img, cam, p0, p1, r, step=5.0):
    n = max(2, int(np.linalg.norm(p1 - p0) / step) + 1)
    P = p0 + np.linspace(0, 1, n)[:, None] * (p1 - p0)
    uv, d = cam.project(P)
    for (x, y), z in zip(uv, d):
        if z > 1 and np.isfinite(x) and np.isfinite(y) and abs(x) < 1e5 and abs(y) < 1e5:
            cv2.circle(img, (int(x), int(y)), max(1, int(r * cam.K[0, 0] / z)), 1, -1)


def foreground_masks(cams, pts, toy_pts):
    """Geometric ferret + toy masks per camera from 3D keypoints (generous radii; body extruded to the floor)."""
    out = {}
    for c in cams:
        m = np.zeros((c.size[1], c.size[0]), np.uint8)
        for a, b, r in BODY:
            p0, p1 = pts.get(a), pts.get(b)
            if p0 is None or p1 is None or not (np.all(np.isfinite(p0)) and np.all(np.isfinite(p1))):
                continue
            f0, f1 = p0 * [1, 1, 0], p1 * [1, 1, 0]
            _capsule(m, c, p0, p1, r); _capsule(m, c, f0, f1, r)  # body and its footprint (legs/paws/shadow)
            _capsule(m, c, p0, f0, r); _capsule(m, c, p1, f1, r)
        for k, r in HEAD_PTS:
            p = pts.get(k)
            if p is not None and np.all(np.isfinite(p)):
                _capsule(m, c, p, p * [1, 1, 0], r)
        for p0, p1 in toy_pts:
            _capsule(m, c, p0, p1, 45)
        out[c.serial] = m
    return out


class ToyHull:
    def __init__(self, cams, clean, half=50.0, vox=1.25, thresh=25):
        self.cams, self.clean, self.half, self.vox, self.thresh = cams, clean, half, vox, thresh
        g = np.arange(-half, half, vox) + vox / 2
        self.offs = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
        self.shape = (len(g),) * 3

    def _fg(self, c, frame, uv):
        """foreground (live vs clean) silhouette in the ROI around the projected grid."""
        W, H = c.size
        x0, y0 = np.clip(np.floor(uv.min(0)).astype(int) - 5, 0, [W - 1, H - 1])
        x1, y1 = np.clip(np.ceil(uv.max(0)).astype(int) + 5, 0, [W - 1, H - 1])
        roi = np.zeros((H, W), np.uint8)
        if x1 <= x0 or y1 <= y0:
            return roi
        d = cv2.absdiff(frame[y0:y1, x0:x1], self.clean[c.serial][y0:y1, x0:x1]) > self.thresh
        d = cv2.morphologyEx(d.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        filled = d.copy()  # fill holes: flood background from border
        ff = np.zeros((filled.shape[0] + 2, filled.shape[1] + 2), np.uint8)
        inv = (1 - filled).astype(np.uint8)
        cv2.floodFill(inv, ff, (0, 0), 2)
        filled[inv == 1] = 1
        roi[y0:y1, x0:x1] = cv2.dilate(filled, np.ones((3, 3), np.uint8))
        return roi

    def build(self, center, frames, exclude=(), zmax=None):
        """center (3,), frames {serial: float32}, exclude [(p0,p1,r)] capsules (e.g. ferret head),
        zmax: height cap (cameras all look down steeply, so silhouettes barely constrain height) ->
        (surface voxel centers (N,3), gray values (N,)) or None."""
        P = center + self.offs
        keep = P[:, 2] > 3.0  # drop floor/shadow layer
        if zmax is not None:
            keep &= P[:, 2] < zmax
        nvis = np.zeros(len(P), int); nfg = np.zeros(len(P), int)
        proj = {}
        for c in self.cams:
            uv, d = c.project(P)
            W, H = c.size
            vis = (d > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < W - 1) & (uv[:, 1] >= 0) & (uv[:, 1] < H - 1)
            fg = self._fg(c, frames[c.serial], uv[vis]) if vis.any() else None
            if fg is None:
                continue
            ui = np.clip(uv[:, 0].astype(int), 0, W - 1); vi = np.clip(uv[:, 1].astype(int), 0, H - 1)
            nvis += vis; nfg += vis & (fg[vi, ui] > 0)
            proj[c.serial] = (uv, d, vis)
        keep &= (nvis >= 3) & (nfg >= nvis - 1)
        for p0, p1, r in exclude:
            seg = p1 - p0; t = np.clip(((P - p0) @ seg) / (seg @ seg), 0, 1)
            keep &= np.linalg.norm(P - (p0 + t[:, None] * seg), axis=1) > r
        occ = keep.reshape(self.shape)
        lab, n = ndimage.label(occ)
        if n == 0:
            return None
        sizes = ndimage.sum(occ, lab, range(1, n + 1))
        occ = lab == (1 + int(np.argmax(sizes)))
        surf = (occ & ~ndimage.binary_erosion(occ)).ravel()
        idx = np.nonzero(surf)[0]
        S = P[idx]
        # colour: per camera z-buffer on 2px bins -> voxels visible in that camera; median across cameras
        vals = np.full((len(self.cams), len(idx)), np.nan, np.float32)
        for i, c in enumerate(self.cams):
            if c.serial not in proj:
                continue
            uv, d, vis = proj[c.serial]
            uv, d, vis = uv[idx], d[idx], vis[idx]
            if not vis.any():
                continue
            b = (uv[vis, 1] // 2).astype(int) * 100000 + (uv[vis, 0] // 2).astype(int)
            _, inv = np.unique(b, return_inverse=True)
            zmin = np.full(inv.max() + 1, np.inf); np.minimum.at(zmin, inv, d[vis])
            front = d[vis] <= zmin[inv] + 2 * self.vox
            j = np.nonzero(vis)[0][front]
            vals[i, j] = bilinear(frames[c.serial], uv[j, 0], uv[j, 1])
        g = np.nanmedian(vals, 0)
        ok = np.isfinite(g)
        return S[ok], g[ok]


class ToyProxy:
    """Toy as a ball (radius r, resting on the floor) + tail capsule, textured per frame from the live frames.

    Ball x,y: centroid of a strict multi-camera visual hull near the tracked toy (top-down silhouettes pin
    x,y well; height is fixed by the floor contact). Tail: to the tracked tail tip.
    Colour of each visible surface point: weighted mean over cameras of the live frame at its projection,
    weight = (facing the camera)^2 * (camera direction similar to the viewer's)^2, skipping ferret pixels.
    """

    def __init__(self, cams, clean, r=20.0, tail_r=3.0, thresh=25):
        self.cams, self.clean, self.r, self.tail_r = cams, clean, r, tail_r
        self.hull = ToyHull(cams, clean, half=45.0, vox=2.5, thresh=thresh)
        self.center = None

    def update(self, face, tail, frames, ferret_fg, exclude=()):
        self.frames, self.ferret_fg = frames, ferret_fg
        self.center = None
        if not np.all(np.isfinite(face)):
            return
        h = self.hull
        P = face + h.offs
        nvis = np.zeros(len(P), int); nfg = np.zeros(len(P), int)
        for c in self.cams:
            uv, d = c.project(P)
            W, H = c.size
            vis = (d > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < W - 1) & (uv[:, 1] >= 0) & (uv[:, 1] < H - 1)
            if not vis.any():
                continue
            fg = h._fg(c, frames[c.serial], uv[vis])
            ui = np.clip(uv[:, 0].astype(int), 0, W - 1); vi = np.clip(uv[:, 1].astype(int), 0, H - 1)
            nvis += vis; nfg += vis & (fg[vi, ui] > 0)
        keep = (nvis >= 4) & (nfg == nvis) & (P[:, 2] > 3) & (P[:, 2] < 2 * self.r)
        keep &= np.linalg.norm(P[:, :2] - face[:2], axis=1) < 30
        for p0, p1, rr in exclude:
            seg = p1 - p0; t = np.clip(((P - p0) @ seg) / max(seg @ seg, 1e-9), 0, 1)
            keep &= np.linalg.norm(P - (p0 + t[:, None] * seg), axis=1) > rr
        xy = P[keep, :2].mean(0) if keep.sum() >= 30 else face[:2]
        self.center = np.array([xy[0], xy[1], self.r])
        self.tail = None
        if np.all(np.isfinite(tail)):
            tip = tail.copy(); tip[2] = np.clip(tip[2], self.tail_r, 2 * self.r)
            v = tip - self.center; L = np.linalg.norm(v)
            if L > self.r + 5:
                self.tail = (self.center + self.r * v / L, tip)

    def capsules(self):
        """for masking the toy out of the arena textures."""
        if self.center is None:
            return []
        out = [(self.center, self.center)]
        if self.tail is not None:
            out.append(self.tail)
        return out

    def _spheres(self):
        C = [self.center]; R = [self.r]
        if self.tail is not None:
            a, b = self.tail
            n = max(2, int(np.linalg.norm(b - a) / 1.5))
            C += list(a + np.linspace(0, 1, n)[:, None] * (b - a)); R += [self.tail_r] * n
        return np.array(C), np.array(R)

    def render(self, O, D, img, t_scene):
        """overwrite img (flat, len(D)) where a toy surface is nearer than t_scene."""
        if self.center is None:
            return None
        C, R = self._spheres()
        bc = C.mean(0); br = np.max(np.linalg.norm(C - bc, axis=1) + R)
        oc = O - bc
        b = D @ oc; disc = b * b - (oc @ oc - br * br)
        cand = np.nonzero(disc > 0)[0]
        if len(cand) == 0:
            return None
        Dc = D[cand]
        best = np.full(len(cand), np.inf); nrm = np.zeros((len(cand), 3))
        for c, r in zip(C, R):
            oc = O - c
            b = Dc @ oc; disc = b * b - (oc @ oc - r * r)
            t = -b - np.sqrt(np.maximum(disc, 0))
            m = (disc > 0) & (t > 1e-3) & (t < best)
            if m.any():
                best[m] = t[m]
                nrm[m] = (O + Dc[m] * t[m, None] - c) / r
        hit = np.isfinite(best) & (best < t_scene[cand])
        if not hit.any():
            return None
        idx = cand[hit]
        t_scene[idx] = best[hit]; Ph = O + Dc[hit] * best[hit, None]; Nh = nrm[hit]; Vd = Dc[hit]
        acc = np.zeros(len(idx)); ws = np.zeros(len(idx))
        for c in self.cams:
            toc = c.center - Ph
            dist = np.linalg.norm(toc, axis=1); toc /= dist[:, None]
            facing = np.sum(Nh * toc, 1)
            sim = (1 - np.sum(Vd * toc, 1)) / 2  # 1 when camera looks along the viewer's ray
            uv, d = c.project(Ph)
            W, H = c.size
            ok = (facing > 0.1) & (d > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < W - 1) & (uv[:, 1] >= 0) & (uv[:, 1] < H - 1)
            if not ok.any():
                continue
            ui = uv[ok, 0].astype(int); vi = uv[ok, 1].astype(int)
            ok2 = np.zeros(len(idx), bool); ok2[np.nonzero(ok)[0][self.ferret_fg[c.serial][vi, ui] == 0]] = True
            if not ok2.any():
                continue
            w = np.where(ok2, facing ** 2 * sim ** 2, 0)
            val = np.zeros(len(idx)); val[ok2] = bilinear(self.frames[c.serial], uv[ok2, 0], uv[ok2, 1])
            acc += w * val; ws += w
        seen = ws > 0
        vals = np.where(seen, acc / np.maximum(ws, 1e-12), 0.0)
        fill = 0.8 * np.median(vals[seen]) if seen.any() else 150.0  # unseen underside: toy's mean, a bit darker
        img[idx] = np.where(seen, vals, fill)
        return idx
