"""Fit the arena box (floor at z=0 + 4 vertical walls, axis-aligned) for one session -> SESSION/arena_fit.json.

The arena is the same physical box in every session, but the floor painting, the content of the wall monitors and
a rolled-up cloth along the floor edge change between sessions. The fit therefore does not rely on what the surfaces
look like:
  1. start: the reference box (arena_reference.json, from a hand-checked session) carried into this session's
     calibration frame by aligning the camera positions (cameras are mounted on the box; similarity transform,
     so the calibration's scale may differ).
  2. refine: wall offsets that minimise the leave-one-camera-out error on the clean plates (each camera's plate is
     predicted from the other cameras through the box, weighted by view direction as in the renderer).
     Coarse scan of each wall over +-SPAN mm, then a local search.
  3. checks: floor plane at z=0, box size, fit not at the edge of the search range, ferret tracks inside the box,
     box rotation relative to the calibration axes. If a check fails, nothing is written to arena_fit.json: the
     result goes to arena_fit_failed.json and the script exits 1 (prepare_session.sh stops).

usage: python fit_arena.py SESSION [--wall xmin=-500 ...] [--no_refine] [--force]
       python fit_arena.py SESSION --save_reference     # make this session's (checked) arena_fit.json the reference
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
import cv2
from cams import load_cams, bilinear

REF_FILE = Path(__file__).with_name("arena_reference.json")
WALLS = ("xmin", "xmax", "ymin", "ymax")
SPAN = 100.0          # mm, coarse search range around the start for each wall
ZMAX = 300.0          # mm, compare wall points only up to this height (monitors; above can be open room)
VIEW_POWER = 32       # view-direction weighting, as the renderer default
PIX_STEP = 4          # held-out camera pixel subsampling
SIZE_RANGE = (880.0, 1020.0)   # mm, plausible inner size (nominal 1 m box, 80/20 frame, calibration scale)
MAX_YAW = 3.0         # deg, box rotation vs calibration axes beyond which the axis-aligned model is wrong
MAX_CAM_RESID = 150.0  # mm, camera alignment residual beyond which the reference does not apply


# ---------------------------------------------------------------------------------------------- objective
class PlateLOO:
    """Leave-one-camera-out error (grey levels) of the clean plates for a given box (X0, X1, Y0, Y1)."""

    def __init__(self, cams, plates):
        self.cams, self.plates, self.rays = cams, plates, {}
        for c in cams:
            w, h = c.size
            u, v = np.meshgrid(np.arange(PIX_STEP / 2, w, PIX_STEP), np.arange(PIX_STEP / 2, h, PIX_STEP))
            pix = np.stack([u.ravel(), v.ravel()], 1).astype(np.float64)
            n = cv2.undistortPoints(pix.reshape(-1, 1, 2), c.K, c.dist).reshape(-1, 2)
            d = np.c_[n, np.ones(len(n))] @ c.R  # camera -> world ray directions
            self.rays[c.serial] = (pix, d / np.linalg.norm(d, axis=1, keepdims=True))

    @staticmethod
    def _hit(C, d, box):
        """first surface of the open-top box hit by rays from C (camera inside the box footprint)."""
        X0, X1, Y0, Y1 = box
        with np.errstate(divide="ignore", invalid="ignore"):
            T = np.stack([np.where(d[:, 0] > 0, (X1 - C[0]) / d[:, 0], (X0 - C[0]) / d[:, 0]),
                          np.where(d[:, 1] > 0, (Y1 - C[1]) / d[:, 1], (Y0 - C[1]) / d[:, 1]),
                          np.where(d[:, 2] < 0, -C[2] / d[:, 2], np.inf)], 1)
        T[~np.isfinite(T) | (T <= 0)] = np.inf
        k = np.argmin(T, 1)
        t = T[np.arange(len(T)), k]
        P = C + np.where(np.isfinite(t), t, 0)[:, None] * d
        nrm = np.zeros_like(P)
        for a in (0, 1):
            nrm[k == a, a] = -np.sign(d[k == a, a])
        nrm[k == 2, 2] = 1
        return P, nrm, np.isfinite(t) & (P[:, 2] <= ZMAX)

    def error(self, box, per_cam=False):
        errs = {}
        for held in self.cams:
            pix, d = self.rays[held.serial]
            P, nrm, ok = self._hit(held.center, d, box)
            P, nrm, pix = P[ok], nrm[ok], pix[ok]
            vh = P - held.center
            vh /= np.linalg.norm(vh, axis=1, keepdims=True)
            acc = np.zeros(len(P)); ws = np.zeros(len(P))
            for c in self.cams:
                if c is held:
                    continue
                ray = c.center - P
                dist = np.linalg.norm(ray, axis=1)
                cos = np.einsum("ij,ij->i", ray, nrm) / dist
                uv, dep = c.project(P)
                w, h = c.size
                good = (cos > 0.05) & (dep > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < w - 1) & (uv[:, 1] >= 0) & (uv[:, 1] < h - 1)
                same_dir = (1 - np.einsum("ij,ij->i", ray / dist[:, None], vh)) / 2
                wt = np.where(good, (cos ** 2 / (dist / 1000) ** 2) ** 2 * same_dir ** VIEW_POWER, 0)
                val = np.zeros(len(P))
                val[good] = bilinear(self.plates[c.serial], uv[good, 0], uv[good, 1])
                acc += wt * val; ws += wt
            m = ws > 0
            real = bilinear(self.plates[held.serial], pix[m, 0], pix[m, 1])
            errs[held.serial] = float(np.mean(np.abs(acc[m] / ws[m] - real)))
        tot = float(np.mean(list(errs.values())))
        return (tot, errs) if per_cam else tot


# ---------------------------------------------------------------------------------------------- start box
def similarity(X, Y):
    """s, R, t with Y ~ s R X + t (Umeyama)."""
    mx, my = X.mean(0), Y.mean(0)
    Xc, Yc = X - mx, Y - my
    U, S, Vt = np.linalg.svd(Yc.T @ Xc / len(X))
    D = np.eye(3); D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ D @ Vt
    s = (S * np.diag(D)).sum() / Xc.var(0).sum()
    return s, R, my - s * R @ mx


def transfer_box(ref, cams):
    cur = {c.serial: c.center for c in cams}
    ks = sorted(set(ref["camera_centers"]) & set(cur))
    if len(ks) < 3:
        sys.exit(f"fit_arena: only {len(ks)} cameras shared with the reference ({ref['source']}); need >= 3")
    X = np.array([ref["camera_centers"][k] for k in ks]); Y = np.array([cur[k] for k in ks])
    s, R, t = similarity(X, Y)
    resid = np.linalg.norm((s * (R @ X.T)).T + t - Y, axis=1)
    w = ref["walls"]
    corners = np.array([[x, y, 0.0] for x in (w["xmin"], w["xmax"]) for y in (w["ymin"], w["ymax"])])
    c = (s * (R @ corners.T)).T + t  # order: (x0,y0) (x0,y1) (x1,y0) (x1,y1)
    box = [c[[0, 1], 0].mean(), c[[2, 3], 0].mean(), c[[0, 2], 1].mean(), c[[1, 3], 1].mean()]
    info = dict(reference=ref["source"], cameras=ks, scale=round(float(s), 4),
                yaw_deg=round(float(np.degrees(np.arctan2(R[1, 0], R[0, 0]))), 2),
                tilt_deg=round(float(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1)))), 2),
                camera_residual_mm={k: round(float(r), 1) for k, r in zip(ks, resid)})
    return [round(float(v)) for v in box], info


# ---------------------------------------------------------------------------------------------- search
def refine(L, box, free):
    box = list(map(float, box))
    best = L.error(box)
    start = list(box)
    for span, step in ((SPAN, 10.0), (20.0, 4.0)):        # coarse scan per wall, then a finer one
        for i in free:
            sgn = 1 if i % 2 else -1
            c0 = box[i]
            for d in np.arange(-span, span + step / 2, step):
                b = list(box); b[i] = c0 + sgn * d
                if abs(b[i] - start[i]) > SPAN:
                    continue
                e = L.error(b)
                if e < best - 1e-4:
                    best, box = e, b
        print(f"  scan +-{span:.0f} mm / {step:.0f} mm: {[round(v) for v in box]}  error {best:.2f}")
    improved = True                                       # final 2 mm local search
    while improved:
        improved = False
        for i in free:
            for dl in (-2.0, 2.0):
                b = list(box); b[i] += dl
                if abs(b[i] - start[i]) > SPAN:
                    continue
                e = L.error(b)
                if e < best - 1e-4:
                    box, best, improved = b, e, True
    return box, best


def wall_profiles(L, box, free):
    """error vs outward offset of each wall (others fixed), for the record and the edge check."""
    prof = {}
    for i in free:
        sgn = 1 if i % 2 else -1
        ds = np.arange(-40, 41, 10)
        prof[WALLS[i]] = {int(d): round(L.error([*box[:i], box[i] + sgn * d, *box[i + 1:]]), 2) for d in ds}
    return prof


# ---------------------------------------------------------------------------------------------- checks
def floor_check(cams, plates, box):
    """cross-camera spread of the plates on the floor plane at z=0 vs +-30 mm (central 500 x 500 mm).
    Judged relative to +-30 mm: the absolute spread depends on the floor painting (high-contrast stripes)."""
    X0, X1, Y0, Y1 = box
    cx, cy = (X0 + X1) / 2, (Y0 + Y1) / 2   # fixed +-250 mm around the centre: independent of a wrong wall
    g = np.meshgrid(np.arange(cx - 250, cx + 250, 4.0), np.arange(cy - 250, cy + 250, 4.0))
    out = {}
    for z in (-30, 0, 30):
        P = np.stack([g[0].ravel(), g[1].ravel(), np.full(g[0].size, float(z))], 1)
        S = np.full((len(cams), len(P)), np.nan, np.float32)
        for i, c in enumerate(cams):
            uv, d = c.project(P); w, h = c.size
            ok = (d > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < w - 1) & (uv[:, 1] >= 0) & (uv[:, 1] < h - 1)
            S[i, ok] = bilinear(plates[c.serial], uv[ok, 0], uv[ok, 1])
        n = np.sum(~np.isnan(S), 0)
        with np.errstate(all="ignore"):
            sd = np.nanstd(S[:, n >= 3], 0)
        out[z] = float(np.nanmedian(sd)) if sd.size else float("nan")
    return out


def track_check(sess, box, margin=25.0):
    try:
        import kinematics as K
        pts = K.load_points(sess)
    except Exception as e:  # tracks are a check only
        return None, f"no tracks ({type(e).__name__})"
    P = np.concatenate([v.reshape(-1, 3) for v in pts.values()])
    P = P[np.isfinite(P).all(1) & (P[:, 2] < 250)]
    X0, X1, Y0, Y1 = box
    out = (P[:, 0] < X0 - margin) | (P[:, 0] > X1 + margin) | (P[:, 1] < Y0 - margin) | (P[:, 1] > Y1 + margin)
    return float(out.mean()), f"{len(P)} tracked points below 250 mm"


# ---------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sess")
    ap.add_argument("--wall", nargs="+", default=[], metavar="NAME=MM", help="fix walls by hand, e.g. ymax=564")
    ap.add_argument("--no_refine", action="store_true", help="use the transferred reference box as is")
    ap.add_argument("--force", action="store_true", help="write arena_fit.json even if a check fails")
    ap.add_argument("--save_reference", action="store_true",
                    help="store this session's arena_fit.json walls + camera positions as the reference box")
    a = ap.parse_args()
    sess = Path(a.sess)
    cams = load_cams(next(sess.glob("*calibration.toml")))

    if a.save_reference:
        fit = json.load(open(sess / "arena_fit.json"))
        ref = dict(source=sess.name, walls={k: fit["walls"][k]["offset"] for k in WALLS},
                   camera_centers={c.serial: [round(float(v), 2) for v in c.center] for c in cams})
        json.dump(ref, open(REF_FILE, "w"), indent=2)
        print(f"reference box from {sess.name} -> {REF_FILE}")
        return

    plates = {c.serial: cv2.imread(str(sess / "clean_plates" / f"{c.serial}.png"), 0).astype(np.float32) for c in cams}
    ref = json.load(open(REF_FILE))
    box, info = transfer_box(ref, cams)
    print(f"start: reference box from {ref['source']} via camera alignment: {box}")
    print(f"  scale {info['scale']}, yaw {info['yaw_deg']} deg, tilt {info['tilt_deg']} deg, "
          f"camera residuals {info['camera_residual_mm']} mm")

    manual = {}
    for kv in a.wall:
        k, v = kv.split("=")
        if k not in WALLS:
            sys.exit(f"fit_arena: unknown wall {k!r} (use {', '.join(WALLS)})")
        manual[k] = float(v); box[WALLS.index(k)] = float(v)
    free = [i for i, k in enumerate(WALLS) if k not in manual and not a.no_refine]

    L = PlateLOO(cams, plates)
    err0 = L.error(box)
    print(f"  leave-one-camera-out error on clean plates at start: {err0:.2f}")
    if free:
        print(f"refine walls {[WALLS[i] for i in free]} (+-{SPAN:.0f} mm):")
        box, err = refine(L, box, free)
    else:
        err = err0
    err, per_cam = L.error(box, per_cam=True)
    prof = wall_profiles(L, box, free) if free else {}
    print(f"box: x [{box[0]:.0f}, {box[1]:.0f}]  y [{box[2]:.0f}, {box[3]:.0f}]  "
          f"size {box[1] - box[0]:.0f} x {box[3] - box[2]:.0f} mm")
    print(f"  error {err:.2f} (start {err0:.2f}); per held-out camera {({k: round(v, 1) for k, v in per_cam.items()})}")
    for k, p in prof.items():
        print(f"  {k} profile (outward offset: error): " + " ".join(f"{d:+d}:{e:.1f}" for d, e in p.items()))

    # ---- checks
    fails, warns = [], []
    fl = floor_check(cams, plates, box)
    if not (fl[0] < 40 and fl[0] < 0.9 * min(fl[-30], fl[30])):
        fails.append(f"floor plane: cameras do not agree best at z=0 (spread {fl})")
    for nm, size in (("x", box[1] - box[0]), ("y", box[3] - box[2])):
        if not SIZE_RANGE[0] <= size <= SIZE_RANGE[1]:
            fails.append(f"box {nm} size {size:.0f} mm outside {SIZE_RANGE}")
    start_box, _ = transfer_box(ref, cams)
    for i in free:
        if abs(box[i] - start_box[i]) > SPAN - 5:
            fails.append(f"{WALLS[i]}: fit at the edge of the search range ({box[i]:.0f}, start {start_box[i]})")
    if abs(info["yaw_deg"]) > MAX_YAW:
        fails.append(f"box rotated {info['yaw_deg']} deg vs calibration axes (model is axis-aligned)")
    rmax = max(info["camera_residual_mm"].values())
    if rmax > MAX_CAM_RESID:
        fails.append(f"cameras do not match the reference rig (max residual {rmax:.0f} mm)")
    elif rmax > 60:
        warns.append(f"cameras moved vs the reference rig (max residual {rmax:.0f} mm); start box is approximate")
    frac, note = track_check(sess, box)
    if frac is None:
        warns.append(f"ferret-track check skipped: {note}")
    elif frac > 0.01:
        fails.append(f"{100 * frac:.1f}% of ferret track points lie > 25 mm outside the box ({note})")
    print(f"checks: floor spread z=-30/0/+30: {fl[-30]:.1f}/{fl[0]:.1f}/{fl[30]:.1f}; "
          f"tracks outside box: {'n/a' if frac is None else f'{100 * frac:.2f}%'}")
    for w_ in warns:
        print("WARNING:", w_)

    out = dict(
        floor=dict(x0=box[0], x1=box[1], y0=box[2], y1=box[3]),
        walls={k: dict(offset=round(box[i], 1), source="manual" if k in manual else ("transfer" if a.no_refine else "fit"))
               for i, k in enumerate(WALLS)},
        fit_info=dict(start=start_box, transfer=info, loo_error=round(err, 2), loo_error_start=round(err0, 2),
                      loo_error_per_camera={k: round(v, 2) for k, v in per_cam.items()}, profiles=prof,
                      floor_spread=fl, tracks_outside=frac, warnings=warns, failed_checks=fails))
    if fails and not a.force:
        json.dump(out, open(sess / "arena_fit_failed.json", "w"), indent=2)
        for f in fails:
            print("CHECK FAILED:", f)
        print(f"nothing written to arena_fit.json; result in {sess / 'arena_fit_failed.json'}. Fix the cause, set "
              f"walls by hand with --wall, or rerun with --force.")
        sys.exit(1)
    json.dump(out, open(sess / "arena_fit.json", "w"), indent=2)
    (sess / "arena_fit_failed.json").unlink(missing_ok=True)
    print(f"-> {sess / 'arena_fit.json'}" + (" (checks failed, --force)" if fails else ""))


if __name__ == "__main__":
    main()
