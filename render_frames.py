"""Frame-by-frame head-centric and eye-centric rendering (one output frame per synchronized video frame).

Head view: pinhole (rectilinear) camera at the skull origin (midpoint between eyes), looking along the skull
nose axis pitched up by --pitch (default: session median binocular gaze elevation), up = dorsal.
Eye views: pinhole camera at the eye origin, centred on the eye's axis (tracked optical axis + optional
visual-axis offset), no roll relative to the head camera, circular aperture. All eye-geometry assumptions come
from the --eye_model JSON (copied into the output folder).

Per frame: arena surfaces re-textured from the 5 live frames (ferret/toy masked), blended per view by how closely
each camera's line of sight matches the viewer's; toy = ball + tail proxy textured the same way.

Outputs (see OUTPUTS.md):
  frames.csv                      per-frame data (poses, gaze, toy in each eye's view, vergence, quality, ...)
  {head,eyeL,eyeR}_frames.mkv     every rendered frame, lossless (FFV1, grey, no overlays)   [--frames_out lossless]
  {head,eyeL,eyeR,preview}.mp4    viewing movies with overlays (use for sample windows)      [--movies on]
  res_{left,right}.npy            per-pixel source resolution (deg), subsampled by --data_ds
  {eye,head}_pixel_angles.npy     angular coordinates (deg) of every pixel of the views
  flow_{left,right}_{method}.npy  optic flow (px/frame), only with --flow

Optic flow per eye (frame k-1 -> k, on frame k-1's pixel grid): geo (exact, from geometry), dis (OpenCV DIS on
the rendered images), raft (torchvision RAFT; needs a torch device).

--device: cpu (numpy, multi-process) | gpu (CUDA, or Apple MPS if no CUDA) | auto (CUDA if present, else cpu).

usage: python render_frames.py SESSION START_S DUR_S [--workers 8] [--eye_model eye_models/default.json]
"""
import argparse, json, subprocess, csv, time, shutil
from multiprocessing import get_context
from pathlib import Path
import numpy as np
import cv2
from scipy.spatial.transform import Rotation as Rot
import kinematics as K
from cams import load_cams
from live_scene import LiveArena, ToyProxy, foreground_masks
from backends import NumpyBackend, pick_device
from occluders import OccluderMask, load_mesh, mesh_mask
from quality import source_resolution, angles

HERE = Path(__file__).parent
COL = {"left": (255, 160, 0), "right": (0, 0, 255)}  # BGR: left = blue, right = red
FONT = cv2.FONT_HERSHEY_SIMPLEX
EYES = ("left", "right")


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("sess"); ap.add_argument("start", type=float); ap.add_argument("dur", type=float)
    ap.add_argument("--eye_model", default=str(HERE / "eye_models" / "default.json"),
                    help="JSON with all eye-geometry assumptions (aperture, origin, visual-axis offset, snout)")
    ap.add_argument("--step", type=int, default=1, help="render every Nth video frame")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--head_hfov", type=float, default=120); ap.add_argument("--head_size", type=int, nargs=2, default=[1080, 1080])
    ap.add_argument("--eye_size", type=int, default=720)
    ap.add_argument("--pitch", default="auto", help="head camera pitch up from nose axis (deg) or 'auto'")
    ap.add_argument("--topcam", default="auto", help="serial of the overview camera; auto = highest camera")
    ap.add_argument("--view_power", type=float, default=32, help="camera/viewer direction weighting exponent (0 = off)")
    ap.add_argument("--movies", default="on", choices=["on", "off"], help="H.264 viewing movies with overlays")
    ap.add_argument("--frames_out", default="lossless", choices=["lossless", "none"], help="every rendered frame, lossless")
    ap.add_argument("--data_ds", type=int, default=8, help="subsampling of per-pixel arrays (resolution, flow); 0 = none saved")
    ap.add_argument("--flow", default="", help="optic flow, off by default; comma list of geo,dis,raft")
    ap.add_argument("--flow_max_degs", type=float, default=300, help="flow colour saturation (deg/s at image centre)")
    ap.add_argument("--raft_model", default="large", choices=["large", "small"])
    ap.add_argument("--raft_iters", type=int, default=12)
    ap.add_argument("--device", default="auto",
                    help="cpu | gpu | auto (default: NVIDIA GPU if present, else CPU). Also: cuda, mps, torch-cpu")
    ap.add_argument("--out")
    return ap.parse_args()


def load_eye_model(path):
    m = json.load(open(path))
    base = Path(path).parent
    sn = m.get("snout") or {}
    for k in ("primitives", "mesh"):
        if sn.get(k):
            sn[k] = str((base / sn[k]).resolve())
    m["snout"] = sn
    return m


class View:
    def __init__(self, hfov, W, H, aperture=False):
        self.W, self.H = W, H
        self.f = (W / 2) / np.tan(np.deg2rad(hfov) / 2)
        self.cx, self.cy = W / 2, H / 2
        u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
        d = np.stack([(u - self.cx) / self.f, (v - self.cy) / self.f, np.ones_like(u)], -1).reshape(-1, 3)
        self.dirs = d / np.linalg.norm(d, axis=1, keepdims=True)
        self.inside = (np.hypot(u - self.cx, v - self.cy) <= min(W, H) / 2).ravel() if aperture else np.ones(W * H, bool)
        self.pix = np.stack([u.ravel(), v.ravel()], 1)
        self.ang = angles(self.dirs).reshape(H, W, 2).astype(np.float32)  # [x right +, y up +] deg

    def project_dir(self, Rc, d):
        """world direction(s) -> pixel(s) (nan if behind)."""
        c = np.atleast_2d(d) @ Rc.T
        with np.errstate(divide="ignore", invalid="ignore"):
            px = np.stack([self.f * c[:, 0] / c[:, 2] + self.cx, self.f * c[:, 1] / c[:, 2] + self.cy], 1)
        px[c[:, 2] <= 1e-3] = np.nan
        return px

    def ruler(self, img):
        """degree ticks along the centre lines (exact for a pinhole: x = f*tan(theta)) + 10 deg bar."""
        col = (0, 255, 0)
        cx, cy = int(self.cx), int(self.cy)
        for th in range(-80, 81, 5):
            if th == 0:
                continue
            x = self.f * np.tan(np.deg2rad(th))
            L = 10 if th % 10 == 0 else 5
            if abs(x) < self.W / 2:
                cv2.line(img, (int(cx + x), cy - L), (int(cx + x), cy + L), col, 1)
                if th % 30 == 0:
                    cv2.putText(img, f"{th}", (int(cx + x) - 10, cy + 24), FONT, 0.4, col, 1)
            if abs(x) < self.H / 2:
                cv2.line(img, (cx - L, int(cy + x)), (cx + L, int(cy + x)), col, 1)
                if th % 30 == 0:
                    cv2.putText(img, f"{-th}", (cx + 12, int(cy + x) + 4), FONT, 0.4, col, 1)
        x10 = int(self.f * np.tan(np.deg2rad(10)))
        y0 = self.H - 15
        cv2.line(img, (15, y0), (15 + x10, y0), col, 2)
        cv2.putText(img, "10 deg (centre)", (15, y0 - 6), FONT, 0.45, col, 1)


def dashed(img, pts, col, on=8, off=6, thick=2):
    """dashed polyline through pts (N,2), skipping nan/huge points."""
    acc, draw = 0.0, True
    for p, q in zip(pts[:-1], pts[1:]):
        if not (np.all(np.isfinite(p)) and np.all(np.isfinite(q))) or np.abs(p).max() > 1e4 or np.abs(q).max() > 1e4:
            continue
        L = np.linalg.norm(q - p); s = 0.0
        while s < L:
            seg = min((on if draw else off) - acc, L - s)
            if draw:
                a, b = p + (q - p) * s / L, p + (q - p) * (s + seg) / L
                cv2.line(img, tuple(a.astype(int)), tuple(b.astype(int)), col, thick)
            s += seg; acc += seg
            if acc >= (on if draw else off):
                acc, draw = 0.0, not draw


def snout_outlines(snout_cfg, skull_ref, ppd=4.0):
    """per eye: snout silhouette as seen from that eye, as unit directions in the skull frame (closed loop)."""
    out = {}
    mesh = None
    if snout_cfg.get("mesh"):
        V, F = load_mesh(snout_cfg["mesh"])
        T = snout_cfg.get("mesh_transform")
        if T is not None:
            T = np.array(T, float); V = V @ T[:3, :3].T + T[:3, 3]
        mesh = (V, F)
    for e in EYES:
        origin = [skull_ref[f"{e}_eye"][c] for c in "xyz"]
        if mesh is not None:
            mask = mesh_mask(*mesh, origin, ppd).astype(np.uint8)
        elif snout_cfg.get("primitives"):
            m = OccluderMask(snout_cfg["primitives"], origin, ppd).masks
            mask = np.any(np.stack(list(m.values())), 0).astype(np.uint8)
        else:
            out[e] = None; continue
        cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cs:
            out[e] = None; continue
        c = max(cs, key=len)[:, 0, :].astype(float)
        c = np.vstack([c, c[:1]])
        az = np.deg2rad(180 - (c[:, 0] + 0.5) / ppd); el = np.deg2rad(90 - (c[:, 1] + 0.5) / ppd)
        out[e] = np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], 1)
    return out


def eye_frame(fwd, hu):
    """camera rows [right, down, forward] for a view along fwd with no roll relative to the head camera."""
    r = np.cross(fwd, hu); r /= np.linalg.norm(r)
    u = np.cross(r, fwd)
    return np.stack([r, -u, fwd])


def ang_in(Rc, v):
    """world vector -> [x_deg right+, y_deg up+] in a camera frame."""
    c = Rc @ v
    return float(np.degrees(np.arctan2(c[0], c[2]))), float(np.degrees(np.arcsin(np.clip(-c[1] / np.linalg.norm(c), -1, 1))))


def frame_setup(a):
    sess = Path(a.sess)
    if a.topcam == "auto":
        a.topcam = max(load_cams(next(sess.glob("*calibration.toml"))), key=lambda c: c.center[2]).serial
    kin = K.load(sess)
    tv = np.load(sess / "videos" / f"{a.topcam}_synchronized_timestamps_utc.npy") / 1e9
    v0 = int(np.searchsorted(tv - tv[0], a.start)); v1 = min(len(tv), int(np.searchsorted(tv - tv[0], a.start + a.dur)))
    first = 1 if (a.flow and v0 - a.step >= 0) else 0  # flow: one warm-up frame so the first frame has flow
    vframes = np.arange(v0 - first * a.step, v1, a.step)
    i = np.clip(np.searchsorted(kin["t_utc"], tv[vframes]), 1, len(kin["t_utc"]) - 1)
    kframes = np.where(np.abs(kin["t_utc"][i - 1] - tv[vframes]) < np.abs(kin["t_utc"][i] - tv[vframes]), i - 1, i)
    if a.pitch == "auto":
        R = Rot.from_quat(kin["skull_quat"][:, [1, 2, 3, 0]]).as_matrix()
        els = []
        for e in EYES:
            g = kin[f"{e}_target"] - kin[f"{e}_center"]; g /= np.linalg.norm(g, axis=1, keepdims=True)
            els.append(np.degrees(np.arcsin(np.einsum("nji,nj->ni", R, g)[:, 2])))
        pitch = float(np.nanmedian((els[0] + els[1]) / 2))
    else:
        pitch = float(a.pitch)
    return sess, vframes, kframes, pitch, first


def flow_vis(flow, maxpx):
    """HSV colour coding: hue = direction, brightness = speed (saturates at maxpx); nan -> black."""
    bad = ~np.all(np.isfinite(flow), -1)
    f = np.nan_to_num(flow)
    mag, ang = cv2.cartToPolar(f[..., 0].astype(np.float32), f[..., 1].astype(np.float32))
    hsv = np.zeros(flow.shape[:2] + (3,), np.uint8)
    hsv[..., 0] = (ang * 90 / np.pi).astype(np.uint8)
    hsv[..., 1] = 255
    hsv[..., 2] = np.clip(mag / maxpx * 255, 0, 255).astype(np.uint8)
    out = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    out[bad] = 0
    return out


def color_wheel(r=40):
    y, x = np.mgrid[-r:r, -r:r].astype(np.float32)
    w = flow_vis(np.stack([x, y], -1), r)
    w[np.hypot(x, y) > r] = 0
    return w


def _np(x, idx=None):
    """torch or numpy -> numpy (optionally indexed)."""
    if hasattr(x, "cpu"):
        if idx is not None:
            import torch
            x = x[torch.as_tensor(idx, device=x.device)]
        return x.cpu().numpy()
    return np.asarray(x if idx is None else x[idx])


def render_chunk(job):
    cv2.setNumThreads(1)  # avoid thread oversubscription across worker processes
    a, chunk_id, vsel, ksel, pitch, odir, warm, device = job
    em = load_eye_model(a.eye_model)
    tm = dict(io=0.0, masks_toy=0.0, tex_update=0.0, head=0.0, eyes=0.0, flow=0.0, data=0.0, overlay_encode=0.0)
    sess = Path(a.sess)
    kin = K.load(sess); pts = K.load_points(sess)
    origin_src = {e: (K.load_pupil(sess, e) if em.get("origin", "pupil_center") == "pupil_center" else kin[f"{e}_center"]) for e in EYES}
    R_all = Rot.from_quat(kin["skull_quat"][:, [1, 2, 3, 0]]).as_matrix()
    tv = np.load(sess / "videos" / f"{a.topcam}_synchronized_timestamps_utc.npy") / 1e9
    cams = load_cams(next(sess.glob("*calibration.toml")))
    camd = {c.serial: c for c in cams}
    clean = {c.serial: cv2.imread(str(sess / "clean_plates" / f"{c.serial}.png"), 0).astype(np.float32) for c in cams}
    arena = LiveArena(sess, cams, view_power=a.view_power)
    toy = ToyProxy(cams, clean)
    skull_ref = json.load(open(sess / "analyzable_output/skull_kinematics/skull_reference_geometry.json"))["keypoints"]
    snout = snout_outlines(em["snout"], skull_ref) if a.movies == "on" else None
    aperture = float(em.get("aperture_deg", 90))
    offs = em.get("visual_axis_offset_deg", {})
    hv = View(a.head_hfov, *a.head_size); ev = View(aperture, a.eye_size, a.eye_size, aperture=True)
    methods = [m for m in a.flow.split(",") if m]
    if device == "numpy":
        be = NumpyBackend(arena, toy, cams)
        methods = [m for m in methods if m != "raft"]
    else:
        from backends import TorchBackend, RaftFlow
        be = TorchBackend(arena, toy, cams, device)
        raft = RaftFlow(device, a.raft_model, a.raft_iters) if "raft" in methods else None
    s = arena.surf
    X0, X1 = s["wall_xmin"]["origin"][0], s["wall_xmax"]["origin"][0]
    Y0, Y1 = s["wall_ymin"]["origin"][1], s["wall_ymax"]["origin"][1]

    fps = 90.0 / a.step
    def mp4(name, W, H):
        return subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
                                 "-r", f"{fps}", "-i", "-", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
                                 str(odir / f"{name}__c{chunk_id:03d}.mp4")], stdin=subprocess.PIPE)
    def mkv(name, W, H):
        return subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{W}x{H}",
                                 "-r", f"{fps}", "-i", "-", "-c:v", "ffv1", "-level", "3",
                                 str(odir / f"{name}__c{chunk_id:03d}.mkv")], stdin=subprocess.PIPE)
    top = camd[a.topcam]
    PH = 540; PHW = int(hv.W * PH / hv.H) // 2 * 2; TW = int(PH * top.size[0] / top.size[1]) // 2 * 2
    PVW = max(PHW + TW, 2 * PH)
    FS = 480
    NP = 1 + len(methods)
    outs = {}
    if a.movies == "on":
        outs.update(head=mp4("head", hv.W, hv.H), eyeL=mp4("eyeL", ev.W, ev.H), eyeR=mp4("eyeR", ev.W, ev.H),
                    preview=mp4("preview", PVW, 2 * PH))
        if methods:
            outs.update(flowL=mp4("flowL", NP * FS, FS), flowR=mp4("flowR", NP * FS, FS))
    if a.frames_out == "lossless":
        outs.update(head_frames=mkv("head_frames", hv.W, hv.H), eyeL_frames=mkv("eyeL_frames", ev.W, ev.H),
                    eyeR_frames=mkv("eyeR_frames", ev.W, ev.H))
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    maxpx = a.flow_max_degs * (a.step / 90.0) * np.pi / 180 * ev.f
    wheel = color_wheel(40)
    prev = {e: None for e in EYES}
    n_out = len(vsel) - (1 if warm else 0)
    LABEL = {"geo": "geometric (exact)", "dis": "DIS (from images)", "raft": f"RAFT-{a.raft_model} (from images)"}
    inside2d = ev.inside.reshape(ev.H, ev.W)
    ds = a.data_ds
    mm = {}
    if ds > 0:  # per-pixel arrays streamed to disk, subsampled by ds
        gy, gx = np.meshgrid(np.arange(0, ev.H, ds), np.arange(0, ev.W, ds), indexing="ij")
        sub_idx = (gy * ev.W + gx).ravel()
        hs, ws_ = gy.shape
        for e in EYES:
            mm[f"res_{e}"] = np.lib.format.open_memmap(odir / f"res_{e}__c{chunk_id:03d}.npy", mode="w+",
                                                       dtype=np.float16, shape=(n_out, hs, ws_))
            for m in methods:
                mm[f"flow_{e}_{m}"] = np.lib.format.open_memmap(odir / f"flow_{e}_{m}__c{chunk_id:03d}.npy", mode="w+",
                                                                dtype=np.float16, shape=(n_out, hs, ws_, 2))
    centre10 = (np.hypot(ev.ang[..., 0], ev.ang[..., 1]) <= 10).ravel()
    oi = 0
    caps = {c.serial: cv2.VideoCapture(str(sess / "videos" / f"{c.serial}_synchronized_corrected.mp4")) for c in cams}
    for cp in caps.values():
        cp.set(cv2.CAP_PROP_POS_FRAMES, int(vsel[0]))
    cur = int(vsel[0]) - 1
    trail = {e: [] for e in EYES}
    last_img = {e: None for e in EYES}
    rows = []
    for fi, (vf, kf) in enumerate(zip(vsel, ksel)):
        is_warm = warm and fi == 0
        t0 = time.perf_counter()
        frames, top_img = {}, None
        while cur < vf:
            for sn, cp in caps.items():
                ok, im = cp.read()
                if sn == a.topcam: top_img = im
                frames[sn] = im[..., 0].astype(np.float32)
            cur += 1
        t1 = time.perf_counter(); tm["io"] += t1 - t0
        P = {k: v[kf] for k, v in pts.items()}
        Rw = R_all[kf]; O = kin["skull_pos"][kf]
        valid = np.all(np.isfinite(Rw)) and np.all(np.isfinite(O))
        # toy
        face, tail = kin["toy_face"][kf], kin["toy_tail"][kf]
        toy_ok = np.all(np.isfinite(face)) and X0 < face[0] < X1 and Y0 < face[1] < Y1 and -5 < face[2] < 200
        ferret_fg = foreground_masks(cams, P, [])
        head_excl = [(O, P["nose"], 15.0)] if valid and np.all(np.isfinite(P["nose"])) else []
        toy.update(face if toy_ok else np.full(3, np.nan), tail, frames, ferret_fg, exclude=head_excl)
        fg = foreground_masks(cams, P, toy.capsules())
        t2 = time.perf_counter(); tm["masks_toy"] += t2 - t1
        be.set_frame(frames, fg)
        t3 = time.perf_counter(); tm["tex_update"] += t3 - t2

        X, Z = (Rw[:, 0], Rw[:, 2]) if valid else (np.array([1.0, 0, 0]), np.array([0, 0, 1.0]))
        p = np.deg2rad(pitch)
        hf = np.cos(p) * X + np.sin(p) * Z; hu = -np.sin(p) * X + np.cos(p) * Z
        Rh = np.stack([np.cross(hf, hu), -hu, hf])
        # head view
        if is_warm:
            pass
        elif valid:
            himg = be.render(O, Rh, hv)[0].reshape(hv.H, hv.W)
        else:
            himg = np.zeros((hv.H, hv.W), np.float32)
        if not is_warm:
            head_raw = himg.clip(0, 255).astype(np.uint8)
        t4 = time.perf_counter(); tm["head"] += t4 - t3
        # eye views: camera at the eye origin, along the eye axis, no roll relative to the head camera
        raws, eyes, gaze, flows, eye_rows = {}, {}, {}, {}, {}
        for e in EYES:
            c, t, Oe = kin[f"{e}_center"][kf], kin[f"{e}_target"][kf], origin_src[e][kf]
            if not np.all(np.isfinite(Oe)):
                Oe = c
            if not (valid and np.all(np.isfinite(Oe)) and np.all(np.isfinite(t)) and np.all(np.isfinite(c))):
                raws[e] = np.zeros((ev.H, ev.W), np.uint8); eyes[e] = cv2.cvtColor(raws[e], cv2.COLOR_GRAY2BGR)
                gaze[e] = None; flows[e] = None; prev[e] = None; continue
            gf = (t - c) / np.linalg.norm(t - c)  # tracked optical axis
            nas, up = (np.deg2rad(v) for v in offs.get(e, [0.0, 0.0]))
            if nas or up:  # rotate to the view axis: nasal = toward the nose (right in the left eye's view)
                R0 = eye_frame(gf, hu)
                sgn = 1.0 if e == "left" else -1.0
                fa = np.cos(up) * (np.cos(nas) * gf + np.sin(nas) * sgn * R0[0]) + np.sin(up) * (-R0[1])
                fa /= np.linalg.norm(fa)
            else:
                fa = gf
            Re = eye_frame(fa, hu)
            gaze[e] = (gf, fa, Re, Oe)
            te0 = time.perf_counter()
            eimg, st = be.render(Oe, Re, ev)
            eimg[~ev.inside] = 0
            raw = eimg.reshape(ev.H, ev.W).clip(0, 255).astype(np.uint8)
            st["img"] = raw
            raws[e] = raw
            te1 = time.perf_counter(); tm["eyes"] += te1 - te0
            # per-pixel source resolution + data coverage (subsampled grid)
            if not is_warm:
                er = {}
                flat = eimg
                has = (flat > 0) & ev.inside
                if ds > 0:
                    Xs = _np(st["X"], sub_idx); fin = _np(st["fin"], sub_idx) & ~_np(st["toy"], sub_idx) & has[sub_idx]
                    res = source_resolution(Xs, fin, Oe, cams, arena.surf, a.view_power)
                    mm[f"res_{e}"][oi] = res.reshape(hs, ws_).astype(np.float16)
                    cmask = centre10[sub_idx] & np.isfinite(res)
                    er["res_centre10_deg"] = float(np.median(res[cmask])) if cmask.any() else None
                er["data_frac"] = float(has[ev.inside].mean())
                eye_rows[e] = er
            tm["data"] += time.perf_counter() - te1
            te2 = time.perf_counter()
            # optic flow prev -> current, on prev's pixel grid
            flows[e] = None
            if methods and prev[e] is not None:
                fl = {}
                if "geo" in methods:
                    fl["geo"] = be.geo_flow(prev[e], Oe, Re, ev)
                if "dis" in methods:
                    d_ = dis.calc(prev[e]["img"], raw, None); d_[~inside2d] = np.nan
                    fl["dis"] = d_
                flows[e] = fl
            prev[e] = st if methods else None
            tm["flow"] += time.perf_counter() - te2
        if "raft" in methods:  # both eyes in one batch
            tr = time.perf_counter()
            pairs = [e for e in EYES if flows.get(e) is not None and last_img[e] is not None]
            if pairs:
                res_ = raft([last_img[e] for e in pairs], [raws[e] for e in pairs])
                for e, r_ in zip(pairs, res_):
                    r_[~inside2d] = np.nan
                    flows[e]["raft"] = r_
            tm["flow"] += time.perf_counter() - tr
        last_img = {e: raws.get(e) for e in EYES}
        if is_warm:
            continue
        t5 = time.perf_counter()
        tsec = tv[vf] - tv[0]
        if a.frames_out == "lossless":
            outs["head_frames"].stdin.write(head_raw.tobytes())
            outs["eyeL_frames"].stdin.write(raws["left"].tobytes()); outs["eyeR_frames"].stdin.write(raws["right"].tobytes())
        if a.movies == "on":
            head = cv2.cvtColor(head_raw, cv2.COLOR_GRAY2BGR)
            for e in EYES:
                eb = cv2.cvtColor(raws[e], cv2.COLOR_GRAY2BGR)
                cv2.circle(eb, (ev.W // 2, ev.H // 2), ev.W // 2 - 1, COL[e], 2)
                ev.ruler(eb)
                cv2.putText(eb, f"{e} eye", (10, 26), FONT, 0.7, COL[e], 2)
                cv2.putText(eb, f"{aperture:.0f} deg aperture", (ev.W - 190, 26), FONT, 0.5, COL[e], 1)
                eyes[e] = eb
            hv.ruler(head)
            nose = hv.project_dir(Rh, X)[0]
            if np.all(np.isfinite(nose)) and 0 <= nose[0] < hv.W and 0 <= nose[1] < hv.H:
                cv2.drawMarker(head, tuple(nose.astype(int)), (0, 255, 0), cv2.MARKER_TILTED_CROSS, 16, 2)
            if valid:
                for e in EYES:
                    if snout[e] is not None:
                        dashed(head, hv.project_dir(Rh, snout[e] @ Rw.T), COL[e])
            for e in EYES:
                if gaze[e] is None:
                    continue
                gp = hv.project_dir(Rh, gaze[e][1])[0]
                if np.all(np.isfinite(gp)) and np.abs(gp).max() < 1e4:
                    trail[e] = (trail[e] + [tuple(gp.astype(int))])[-int(fps / 2):]
                    for q0, q1 in zip(trail[e][:-1], trail[e][1:]):
                        cv2.line(head, q0, q1, COL[e], 1)
                    cv2.circle(head, trail[e][-1], 9, COL[e], 2)
            cv2.putText(head, f"head-centric  {a.head_hfov:.0f} deg  pitch +{pitch:.0f}  t={tsec:.3f}s  vframe {vf}",
                        (10, 28), FONT, 0.7, (0, 255, 255), 2)
            cv2.putText(head, "dashed: snout edge seen by L (blue) / R (red) eye", (10, 54), FONT, 0.5, (200, 200, 200), 1)
            for e in EYES:
                c, t = kin[f"{e}_center"][kf], kin[f"{e}_target"][kf]
                if np.all(np.isfinite(c)) and np.all(np.isfinite(t)):
                    q, _ = top.project(np.array([c, c + 150 * (t - c) / np.linalg.norm(t - c)]))
                    cv2.line(top_img, tuple(q[0].astype(int)), tuple(q[1].astype(int)), COL[e], 3)
            if toy.center is not None:
                ang = np.linspace(0, 2 * np.pi, 40)
                ring = toy.center + toy.r * np.stack([np.cos(ang), np.sin(ang), 0 * ang], 1)
                q, _ = top.project(ring)
                cv2.polylines(top_img, [q.astype(np.int32)], True, (0, 255, 255), 2)
                if toy.tail is not None:
                    q, _ = top.project(np.array(toy.tail))
                    cv2.line(top_img, tuple(q[0].astype(int)), tuple(q[1].astype(int)), (0, 255, 255), 2)
            outs["head"].stdin.write(head.tobytes())
            outs["eyeL"].stdin.write(eyes["left"].tobytes()); outs["eyeR"].stdin.write(eyes["right"].tobytes())
            pv = np.zeros((2 * PH, PVW, 3), np.uint8)
            pv[:PH, :PHW] = cv2.resize(head, (PHW, PH)); pv[:PH, PHW:PHW + TW] = cv2.resize(top_img, (TW, PH))
            pv[PH:, :PH] = cv2.resize(eyes["left"], (PH, PH)); pv[PH:, PH:2 * PH] = cv2.resize(eyes["right"], (PH, PH))
            outs["preview"].stdin.write(pv.tobytes())
            for e, key in (((("left", "flowL"), ("right", "flowR"))) if methods else ()):
                panel = np.zeros((FS, NP * FS, 3), np.uint8)
                panel[:, :FS] = cv2.resize(eyes[e], (FS, FS))
                fl = flows.get(e)
                for j, m in enumerate(methods, 1):
                    if fl is not None and m in fl:
                        panel[:, j * FS:(j + 1) * FS] = cv2.resize(flow_vis(fl[m], maxpx), (FS, FS), interpolation=cv2.INTER_AREA)
                    cv2.putText(panel, LABEL[m], (j * FS + 10, 24), FONT, 0.6, (255, 255, 255), 1)
                    panel[FS - 90:FS - 10, (j + 1) * FS - 90:(j + 1) * FS - 10] = np.maximum(
                        panel[FS - 90:FS - 10, (j + 1) * FS - 90:(j + 1) * FS - 10], wheel)
                cv2.putText(panel, f"full brightness = {a.flow_max_degs:.0f} deg/s (centre)", (FS + 10, FS - 100), FONT, 0.45, (255, 255, 255), 1)
                outs[key].stdin.write(panel.tobytes())
        if ds > 0:
            for e in EYES:
                fl = flows.get(e)
                for m in methods:
                    mm[f"flow_{e}_{m}"][oi] = (fl[m][::ds, ::ds] if fl is not None and m in fl else np.nan)
        # ---- per-frame data row
        r = lambda v, n=3: None if v is None or not np.isfinite(v) else round(float(v), n)
        q = Rot.from_matrix(Rw).as_quat() if valid else np.full(4, np.nan)  # x,y,z,w
        row = dict(video_frame=int(vf), kin_frame=int(kf), t_s=r(tsec, 5), head_pitch_deg=r(pitch),
                   head_x=r(O[0], 2), head_y=r(O[1], 2), head_z=r(O[2], 2),
                   head_qw=r(q[3], 6), head_qx=r(q[0], 6), head_qy=r(q[1], 6), head_qz=r(q[2], 6))
        tc = toy.center
        row.update(toy_x=r(tc[0], 2) if tc is not None else None, toy_y=r(tc[1], 2) if tc is not None else None,
                   toy_z=r(tc[2], 2) if tc is not None else None)
        if tc is not None and valid:
            hx, hy = ang_in(Rh, tc - O); row.update(toy_head_x_deg=r(hx), toy_head_y_deg=r(hy))
        in_ap = {}
        for e in EYES:
            qual = kin[f"{e}_quality"][kf]  # columns: high, low, medium threshold
            row.update({f"{e}_quality_low": int(qual[1]), f"{e}_quality_medium": int(qual[2]), f"{e}_quality_high": int(qual[0])})
            if gaze[e] is None:
                continue
            gf, fa, Re, Oe = gaze[e]
            gh, ah = Rw.T @ gf, Rw.T @ fa
            row.update({f"{e}_origin_x": r(Oe[0], 2), f"{e}_origin_y": r(Oe[1], 2), f"{e}_origin_z": r(Oe[2], 2),
                        f"{e}_gaze_x": r(gf[0], 5), f"{e}_gaze_y": r(gf[1], 5), f"{e}_gaze_z": r(gf[2], 5),
                        f"{e}_az_in_head": r(np.degrees(np.arctan2(gh[1], gh[0]))),
                        f"{e}_el_in_head": r(np.degrees(np.arcsin(gh[2]))),
                        f"{e}_axis_az_in_head": r(np.degrees(np.arctan2(ah[1], ah[0]))),
                        f"{e}_axis_el_in_head": r(np.degrees(np.arcsin(ah[2])))})
            if tc is not None:
                v = tc - Oe; dist = np.linalg.norm(v)
                tx, ty = ang_in(Re, v)
                ecc = np.degrees(np.arccos(np.clip(v @ fa / dist, -1, 1)))
                in_ap[e] = ecc <= aperture / 2
                row.update({f"{e}_toy_x_deg": r(tx), f"{e}_toy_y_deg": r(ty), f"{e}_toy_ecc_deg": r(ecc),
                            f"{e}_toy_in_aperture": int(in_ap[e]), f"{e}_toy_dist_mm": r(dist, 1),
                            f"{e}_toy_radius_deg": r(np.degrees(np.arcsin(min(1.0, toy.r / dist))))})
            row.update({f"{e}_{k}": (r(v) if v is not None else None) for k, v in eye_rows.get(e, {}).items()})
        if gaze["left"] is not None and gaze["right"] is not None:
            sep_opt = np.degrees(np.arccos(np.clip(gaze["left"][0] @ gaze["right"][0], -1, 1)))
            sep_ax = np.degrees(np.arccos(np.clip(gaze["left"][1] @ gaze["right"][1], -1, 1)))
            row.update(vergence_deg=r(sep_opt), axis_sep_deg=r(sep_ax), overlap_width_deg=r(aperture - sep_ax))
            if len(in_ap) == 2:
                row["toy_in_both"] = int(in_ap["left"] and in_ap["right"])
        rows.append(row)
        oi += 1
        tm["overlay_encode"] += time.perf_counter() - t5
    for o in outs.values():
        o.stdin.close(); o.wait()
    for v in mm.values():
        v.flush()
    del mm
    n = max(1, len(rows))
    print(f"chunk {chunk_id}: {n} frames, s/frame: " + ", ".join(f"{k} {v / n:.3f}" for k, v in tm.items()), flush=True)
    return rows


def _concat_videos(odir, n_jobs):
    for f0 in sorted(list(odir.glob("*__c000.mp4")) + list(odir.glob("*__c000.mkv"))):
        name, ext = f0.name[:-len("__c000" + f0.suffix)], f0.suffix
        parts = [odir / f"{name}__c{i:03d}{ext}" for i in range(n_jobs)]
        lst = odir / f"{name}_list.txt"
        lst.write_text("".join(f"file '{p.name}'\n" for p in parts))
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy",
                        str(odir / f"{name}{ext}")], check=True)
        for p in parts:
            p.unlink()
        lst.unlink()


def _concat_arrays(odir, n_jobs):
    for f0 in sorted(odir.glob("*__c000.npy")):
        key = f0.name[:-len("__c000.npy")]
        parts = [odir / f"{key}__c{i:03d}.npy" for i in range(n_jobs)]
        arrs = [np.load(p, mmap_mode="r") for p in parts]
        out = np.lib.format.open_memmap(odir / f"{key}.npy", mode="w+", dtype=arrs[0].dtype,
                                        shape=(sum(len(x) for x in arrs),) + arrs[0].shape[1:])
        i0 = 0
        for x in arrs:
            out[i0:i0 + len(x)] = x; i0 += len(x)
        out.flush(); del out, arrs
        for p in parts:
            p.unlink()


def main():
    a = parse()
    sess, vframes, kframes, pitch, first = frame_setup(a)
    device = pick_device(a.device)
    odir = Path(a.out) if a.out else sess / "renders" / f"frames_{a.start:g}s_{a.dur:g}s"
    odir.mkdir(parents=True, exist_ok=True)
    print(f"{len(vframes) - first} frames, pitch {pitch:.1f} deg, device {device}, workers {a.workers} -> {odir}")
    n = max(1, a.workers)
    chunks = [c for c in np.array_split(np.arange(first, len(vframes)), n) if len(c)]
    jobs = []
    for i, c in enumerate(chunks):
        w = bool(a.flow) and c[0] > 0  # with flow: prepend the previous frame as warm-up (not written)
        idx = np.concatenate([[c[0] - 1], c]) if w else c
        jobs.append((a, i, vframes[idx], kframes[idx], pitch, odir, w, device))
    if len(jobs) == 1:
        results = [render_chunk(jobs[0])]
    else:
        with get_context("spawn").Pool(len(jobs)) as pool:  # spawn: safe with CUDA in workers
            results = pool.map(render_chunk, jobs)
    _concat_videos(odir, len(jobs))
    _concat_arrays(odir, len(jobs))
    rows = [r for res in results for r in res]
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(odir / "frames.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)
    # angular coordinates of every view pixel (deg; x right +, y up +), for the lossless frames and arrays
    em = load_eye_model(a.eye_model)
    np.save(odir / "eye_pixel_angles.npy", View(float(em.get("aperture_deg", 90)), a.eye_size, a.eye_size).ang)
    np.save(odir / "head_pixel_angles.npy", View(a.head_hfov, *a.head_size).ang)
    shutil.copy(a.eye_model, odir / "eye_model_used.json")
    json.dump(dict(vars(a), pitch_used=pitch, device_used=device, sess=str(sess), out=str(odir), data_ds=a.data_ds),
              open(odir / "render_params.json", "w"), indent=2, default=str)
    print(odir)


if __name__ == "__main__":
    main()
