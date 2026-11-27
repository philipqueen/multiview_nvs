"""Leave-one-camera-out accuracy of the per-frame scene.

For each camera k: rebuild the live scene from the other 4 cameras, render from camera k's pose/intrinsics
(undistorted), compare with camera k's real (undistorted) frame, excluding the ferret (and scoring the toy
separately). Repeated for several --view_power values to tune the camera/viewer direction weighting.

Note: the held-out views are from ~0.7-1 m above the arena, so this measures geometry / calibration / texture
fidelity, not specifically the near field at eye level.

usage: python validate_loo.py SESSION [--frames 12] [--powers 0 8 16 32] [--workers 5]
outputs: SESSION/validation/loo_metrics.csv, loo_summary.csv, loo_<serial>.jpg (real | render | |diff| x3)
"""
import argparse, csv
from multiprocessing import get_context
from pathlib import Path
import numpy as np
import cv2
import kinematics as K
from cams import load_cams
from live_scene import LiveArena, ToyProxy, foreground_masks
from scene import pinhole_rays


def pick_frames(sess, n):
    kin = K.load(sess)
    tv = np.load(next((sess / "videos").glob("*_synchronized_timestamps_utc.npy"))) / 1e9
    ok = np.isfinite(kin["skull_pos"]).all(1) & (kin["left_center"][:, 2] < 120)
    cand = np.nonzero(ok)[0]
    kf = cand[np.linspace(0, len(cand) - 1, n + 2).astype(int)[1:-1]]
    vf = np.array([int(np.argmin(np.abs(tv - kin["t_utc"][k]))) for k in kf])
    return vf, kf


def run_camera(job):
    cv2.setNumThreads(1)
    sess, serial, powers, vframes, kframes, out = job
    sess = Path(sess)
    cams = load_cams(next(sess.glob("*calibration.toml")))
    held = next(c for c in cams if c.serial == serial)
    others = [c for c in cams if c.serial != serial]
    kin = K.load(sess); pts = K.load_points(sess)
    clean = {c.serial: cv2.imread(str(sess / "clean_plates" / f"{c.serial}.png"), 0).astype(np.float32) for c in cams}
    caps = {c.serial: cv2.VideoCapture(str(sess / "videos" / f"{c.serial}_synchronized_corrected.mp4")) for c in cams}
    W, H = held.size
    rays = pinhole_rays(held)
    arenas = {p: LiveArena(sess, others, view_power=p) for p in powers}
    toy = ToyProxy(others, clean)
    rows, montage = [], None
    for fi, (vf, kf) in enumerate(zip(vframes, kframes)):
        frames = {}
        for sn, cp in caps.items():
            cp.set(cv2.CAP_PROP_POS_FRAMES, int(vf)); frames[sn] = cp.read()[1][..., 0].astype(np.float32)
        P = {k: v[kf] for k, v in pts.items()}
        face, tail = kin["toy_face"][kf], kin["toy_tail"][kf]
        ferret_fg = foreground_masks(others, P, [])
        toy.update(face, tail, frames, ferret_fg)
        fg = foreground_masks(others, P, toy.capsules())
        # held-out camera: ferret mask (no toy), undistorted, slightly dilated
        mk = foreground_masks([held], P, [])[serial]
        mk = cv2.dilate(cv2.undistort(mk * 255, held.K, held.dist), np.ones((9, 9), np.uint8)) > 0
        real = cv2.undistort(frames[serial], held.K, held.dist)
        for p in powers:
            ar = arenas[p]
            ar.update({s: frames[s] for s in frames if s != serial}, fg)
            ar.view(held.center)
            img, t = ar.trace(held.center, rays, return_t=True)
            tidx = toy.render(held.center, rays, img, t)
            img = img.reshape(H, W)
            istoy = np.zeros(H * W, bool)
            if tidx is not None:
                istoy[tidx] = True
            istoy = istoy.reshape(H, W)
            valid = (img > 0) & (real > 3) & ~mk
            err = np.abs(img - real)
            for region, m in (("surfaces", valid & ~istoy), ("toy", valid & istoy)):
                if m.sum() < 50:
                    continue
                e = err[m]
                rows.append(dict(camera=serial, view_power=p, video_frame=int(vf), region=region, n_px=int(m.sum()),
                                 mae=float(e.mean()), median=float(np.median(e)), p90=float(np.percentile(e, 90)),
                                 bias=float((img - real)[m].mean())))
            if fi == 0 and p == powers[len(powers) // 2]:
                d = np.clip(np.where(valid, err * 3, 0), 0, 255)
                montage = np.hstack([real, np.where(valid | istoy, img, 0), d]).clip(0, 255).astype(np.uint8)
                montage = cv2.resize(montage, (1500, int(1500 * H / (3 * W))))
                cv2.putText(montage, f"{serial} held out (view_power {p}): real | rendered from other 4 | |diff| x3",
                            (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 255, 1)
    if montage is not None:
        cv2.imwrite(str(out / f"loo_{serial}.jpg"), montage)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sess"); ap.add_argument("--frames", type=int, default=12)
    ap.add_argument("--powers", type=float, nargs="+", default=[0, 8, 16, 32])
    ap.add_argument("--workers", type=int, default=5)
    a = ap.parse_args()
    sess = Path(a.sess)
    out = sess / "validation"; out.mkdir(exist_ok=True)
    vf, kf = pick_frames(sess, a.frames)
    serials = [c.serial for c in load_cams(next(sess.glob("*calibration.toml")))]
    jobs = [(str(sess), s, a.powers, vf, kf, out) for s in serials]
    with get_context("spawn").Pool(min(a.workers, len(jobs))) as pool:
        rows = [r for res in pool.map(run_camera, jobs) for r in res]
    with open(out / "loo_metrics.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    # summary: pixel-weighted MAE per camera / power / region
    summ = []
    for region in ("surfaces", "toy"):
        for p in a.powers:
            line = dict(region=region, view_power=p)
            for s in serials + ["all"]:
                rr = [r for r in rows if r["region"] == region and r["view_power"] == p and (s == "all" or r["camera"] == s)]
                n = sum(r["n_px"] for r in rr)
                line[s] = round(sum(r["mae"] * r["n_px"] for r in rr) / n, 2) if n else None
            summ.append(line)
    with open(out / "loo_summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summ[0])); w.writeheader(); w.writerows(summ)
    print("mean abs error (grey levels, 0-255), pixel-weighted over frames:")
    for line in summ:
        print("  ", line)


if __name__ == "__main__":
    main()
