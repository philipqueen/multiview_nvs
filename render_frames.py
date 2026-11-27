"""Frame-by-frame head-centric and eye-centric rendering (one output frame per synchronized video frame).

Head view: pinhole (rectilinear) camera at the skull origin (midpoint between eyes), looking along the skull
nose axis pitched up by --pitch (default: session median binocular gaze elevation), up = dorsal.
Overlays: L/R gaze (head+eye) with 0.5 s trails, nose axis, guessed snout silhouette per eye (dashed).
Eye views: pinhole camera at the tracked pupil centre ("on the cornea") pointing along that eye's gaze,
with no roll: its horizontal axis stays in the head camera's horizontal plane. Circular aperture.

Per frame: arena surfaces re-textured from the 5 live frames (ferret/toy masked), blended per view by how closely
each camera's line of sight matches the viewer's; toy = ball + tail proxy textured the same way.

Optic flow per eye (frame k-1 -> k, on frame k-1's pixel grid, px/frame):
  geo: exact flow from the rendered geometry (each pixel's 3D point re-projected into the next eye camera;
       toy points move with the toy)
  dis: OpenCV DIS optical flow computed from the rendered eye images
  raft: torchvision RAFT computed from the rendered eye images (needs torch)

--device: cpu (numpy, multi-process) | gpu (CUDA, or Apple MPS if no CUDA) | auto (CUDA if present, else cpu).
RAFT needs a torch device (gpu); on cpu the flow methods are geo + dis.

usage: python render_frames.py SESSION START_S DUR_S [--workers 8] [--step 1]
"""
import argparse, json, subprocess, csv, time
from multiprocessing import get_context
from pathlib import Path
import numpy as np
import cv2
from scipy.spatial.transform import Rotation as Rot
import kinematics as K
from cams import load_cams
from live_scene import LiveArena, ToyProxy, foreground_masks
from backends import NumpyBackend, pick_device
from occluders import OccluderMask

HERE = Path(__file__).parent
COL = {"left": (255, 160, 0), "right": (0, 0, 255)}  # BGR: left = blue, right = red
FONT = cv2.FONT_HERSHEY_SIMPLEX


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("sess"); ap.add_argument("start", type=float); ap.add_argument("dur", type=float)
    ap.add_argument("--step", type=int, default=1, help="render every Nth video frame")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--head_hfov", type=float, default=120); ap.add_argument("--head_size", type=int, nargs=2, default=[1080, 1080])
    ap.add_argument("--eye_fov", type=float, default=90, help="eye aperture diameter (deg)")
    ap.add_argument("--eye_size", type=int, default=720)
    ap.add_argument("--pitch", default="auto", help="head camera pitch up from nose axis (deg) or 'auto'")
    ap.add_argument("--topcam", default="auto", help="serial of the overview camera; auto = highest camera")
    ap.add_argument("--snout", default=str(HERE / "snout.json"))
    ap.add_argument("--view_power", type=float, default=16, help="camera/viewer direction weighting exponent (0 = off)")
    ap.add_argument("--flow_max_degs", type=float, default=300, help="flow colour saturation (deg/s at image centre)")
    ap.add_argument("--flow_save_ds", type=int, default=8, help="save raw flow subsampled by this factor (0 = don't save)")
    ap.add_argument("--flow", default="", help="optic flow, off by default; comma list of geo,dis,raft")
    ap.add_argument("--raft_model", default="large", choices=["large", "small"])
    ap.add_argument("--raft_iters", type=int, default=12)
    ap.add_argument("--device", default="auto",
                    help="cpu | gpu | auto (default: NVIDIA GPU if present, else CPU). Also: cuda, mps, torch-cpu")
    ap.add_argument("--out")
    return ap.parse_args()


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


def snout_outlines(snout_json, skull_ref, ppd=4.0):
    """per eye: snout silhouette as seen from that eye, as unit directions in the skull frame (closed loop)."""
    out = {}
    for e in ("left", "right"):
        m = OccluderMask(snout_json, [skull_ref[f"{e}_eye"][c] for c in "xyz"], ppd).masks
        mask = np.any(np.stack(list(m.values())), 0).astype(np.uint8)
        cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cs:
            out[e] = None; continue
        c = max(cs, key=len)[:, 0, :].astype(float)
        c = np.vstack([c, c[:1]])
        az = np.deg2rad(180 - (c[:, 0] + 0.5) / ppd); el = np.deg2rad(90 - (c[:, 1] + 0.5) / ppd)
        out[e] = np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], 1)
    return out


def frame_setup(a):
    sess = Path(a.sess)
    if a.topcam == "auto":
        a.topcam = max(load_cams(next(sess.glob("*calibration.toml"))), key=lambda c: c.center[2]).serial
    kin = K.load(sess)
    tv = np.load(sess / "videos" / f"{a.topcam}_synchronized_timestamps_utc.npy") / 1e9
    v0 = int(np.searchsorted(tv - tv[0], a.start)); v1 = min(len(tv), int(np.searchsorted(tv - tv[0], a.start + a.dur)))
    first = 1 if v0 - a.step >= 0 else 0  # one warm-up frame before the start so the first frame has flow
    vframes = np.arange(v0 - first * a.step, v1, a.step)
    i = np.clip(np.searchsorted(kin["t_utc"], tv[vframes]), 1, len(kin["t_utc"]) - 1)
    kframes = np.where(np.abs(kin["t_utc"][i - 1] - tv[vframes]) < np.abs(kin["t_utc"][i] - tv[vframes]), i - 1, i)
    if a.pitch == "auto":
        R = Rot.from_quat(kin["skull_quat"][:, [1, 2, 3, 0]]).as_matrix()
        els = []
        for e in ("left", "right"):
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


def render_chunk(job):
    cv2.setNumThreads(1)  # avoid thread oversubscription across worker processes
    a, chunk_id, vsel, ksel, pitch, odir, warm, device = job
    tm = dict(io=0.0, masks_toy=0.0, tex_update=0.0, head=0.0, eyes=0.0, flow=0.0, overlay_encode=0.0)
    sess = Path(a.sess)
    kin = K.load(sess); pts = K.load_points(sess)
    pupil = {e: K.load_pupil(sess, e) for e in ("left", "right")}
    R_all = Rot.from_quat(kin["skull_quat"][:, [1, 2, 3, 0]]).as_matrix()
    tv = np.load(sess / "videos" / f"{a.topcam}_synchronized_timestamps_utc.npy") / 1e9
    cams = load_cams(next(sess.glob("*calibration.toml")))
    camd = {c.serial: c for c in cams}
    clean = {c.serial: cv2.imread(str(sess / "clean_plates" / f"{c.serial}.png"), 0).astype(np.float32) for c in cams}
    arena = LiveArena(sess, cams, view_power=a.view_power)
    toy = ToyProxy(cams, clean)
    skull_ref = json.load(open(sess / "analyzable_output/skull_kinematics/skull_reference_geometry.json"))["keypoints"]
    snout = snout_outlines(a.snout, skull_ref)
    hv = View(a.head_hfov, *a.head_size); ev = View(a.eye_fov, a.eye_size, a.eye_size, aperture=True)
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
    def ff(name, W, H):
        return subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
                                 "-r", f"{fps}", "-i", "-", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
                                 str(odir / f"{name}_{chunk_id:03d}.mp4")], stdin=subprocess.PIPE)
    top = camd[a.topcam]
    PH = 540; PHW = int(hv.W * PH / hv.H) // 2 * 2; TW = int(PH * top.size[0] / top.size[1]) // 2 * 2
    PVW = max(PHW + TW, 2 * PH)
    FS = 480
    NP = 1 + len(methods)
    outs = {"head": ff("head", hv.W, hv.H), "eyeL": ff("eyeL", ev.W, ev.H), "eyeR": ff("eyeR", ev.W, ev.H),
            "preview": ff("preview", PVW, 2 * PH)}
    if methods:
        outs.update(flowL=ff("flowL", NP * FS, FS), flowR=ff("flowR", NP * FS, FS))
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    maxpx = a.flow_max_degs * (a.step / 90.0) * np.pi / 180 * ev.f
    wheel = color_wheel(40)
    prev = {"left": None, "right": None}
    n_out = len(vsel) - (1 if warm else 0)
    LABEL = {"geo": "geometric (exact)", "dis": "DIS (from images)", "raft": f"RAFT-{a.raft_model} (from images)"}
    inside2d = ev.inside.reshape(ev.H, ev.W)
    ds = a.flow_save_ds
    mm = {}
    if ds > 0:  # raw flow streamed to disk (float16, px/frame at full res, subsampled by ds)
        hs, ws_ = len(range(0, ev.H, ds)), len(range(0, ev.W, ds))
        mm = {(e, m): np.lib.format.open_memmap(odir / f"flow_{chunk_id:03d}_{e}_{m}.npy", mode="w+", dtype=np.float16,
                                                shape=(n_out, hs, ws_, 2)) for e in ("left", "right") for m in methods}
    oi = 0
    caps = {c.serial: cv2.VideoCapture(str(sess / "videos" / f"{c.serial}_synchronized_corrected.mp4")) for c in cams}
    for cp in caps.values():
        cp.set(cv2.CAP_PROP_POS_FRAMES, int(vsel[0]))
    cur = int(vsel[0]) - 1
    trail = {"left": [], "right": []}
    last_img = {"left": None, "right": None}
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
            head = cv2.cvtColor(himg.clip(0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
        t4 = time.perf_counter(); tm["head"] += t4 - t3
        # eye views: camera on the cornea, along gaze, no roll relative to the head camera
        eyes, gaze, flows = {}, {}, {}
        for e in ("left", "right"):
            c, t, pc = kin[f"{e}_center"][kf], kin[f"{e}_target"][kf], pupil[e][kf]
            Oe = pc if np.all(np.isfinite(pc)) else c
            if not (valid and np.all(np.isfinite(Oe)) and np.all(np.isfinite(t)) and np.all(np.isfinite(c))):
                eyes[e] = np.zeros((ev.H, ev.W, 3), np.uint8); gaze[e] = None
                flows[e] = None; prev[e] = None; continue
            gf = (t - c) / np.linalg.norm(t - c)
            gr = np.cross(gf, hu); gr /= np.linalg.norm(gr)  # horizontal axis in the head camera's horizontal plane
            gu = np.cross(gr, gf)
            Re = np.stack([gr, -gu, gf])
            gaze[e] = (gf, Re)
            te0 = time.perf_counter()
            eimg, st = be.render(Oe, Re, ev)
            eimg[~ev.inside] = 0
            raw = eimg.reshape(ev.H, ev.W).clip(0, 255).astype(np.uint8)
            st["img"] = raw
            te1 = time.perf_counter(); tm["eyes"] += te1 - te0
            # optic flow prev -> current, on prev's pixel grid
            flows[e] = None
            if prev[e] is not None:
                fl = {}
                if "geo" in methods:
                    fl["geo"] = be.geo_flow(prev[e], Oe, Re, ev)
                if "dis" in methods:
                    d_ = dis.calc(prev[e]["img"], raw, None); d_[~inside2d] = np.nan
                    fl["dis"] = d_
                flows[e] = fl
            prev[e] = st
            tm["flow"] += time.perf_counter() - te1
            if is_warm:
                continue
            eb = cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)
            cv2.circle(eb, (ev.W // 2, ev.H // 2), ev.W // 2 - 1, COL[e], 2)
            ev.ruler(eb)
            cv2.putText(eb, f"{e} eye", (10, 26), FONT, 0.7, COL[e], 2)
            cv2.putText(eb, f"{a.eye_fov:.0f} deg aperture", (ev.W - 190, 26), FONT, 0.5, COL[e], 1)
            eyes[e] = eb
        if "raft" in methods:  # both eyes in one batch
            tr = time.perf_counter()
            pairs = [e for e in ("left", "right") if flows.get(e) is not None and prev[e] is not None]
            if pairs:
                res_ = raft([last_img[e] for e in pairs], [prev[e]["img"] for e in pairs])
                for e, r_ in zip(pairs, res_):
                    r_[~inside2d] = np.nan
                    flows[e]["raft"] = r_
            tm["flow"] += time.perf_counter() - tr
        last_img = {e: (prev[e]["img"] if prev[e] is not None else None) for e in ("left", "right")}
        if is_warm:
            continue
        t5 = time.perf_counter()
        # head overlays
        hv.ruler(head)
        nose = hv.project_dir(Rh, X)[0]
        if np.all(np.isfinite(nose)) and 0 <= nose[0] < hv.W and 0 <= nose[1] < hv.H:
            cv2.drawMarker(head, tuple(nose.astype(int)), (0, 255, 0), cv2.MARKER_TILTED_CROSS, 16, 2)
        if valid:
            for e in ("left", "right"):
                if snout[e] is not None:
                    dashed(head, hv.project_dir(Rh, snout[e] @ Rw.T), COL[e])
        for e in ("left", "right"):
            if gaze[e] is None:
                continue
            gp = hv.project_dir(Rh, gaze[e][0])[0]
            if np.all(np.isfinite(gp)) and np.abs(gp).max() < 1e4:
                trail[e] = (trail[e] + [tuple(gp.astype(int))])[-int(fps / 2):]
                for q0, q1 in zip(trail[e][:-1], trail[e][1:]):
                    cv2.line(head, q0, q1, COL[e], 1)
                cv2.circle(head, trail[e][-1], 9, COL[e], 2)
        tsec = tv[vf] - tv[0]
        cv2.putText(head, f"head-centric  {a.head_hfov:.0f} deg  pitch +{pitch:.0f}  t={tsec:.3f}s  vframe {vf}",
                    (10, 28), FONT, 0.7, (0, 255, 255), 2)
        cv2.putText(head, "dashed: guessed snout edge seen by L (blue) / R (red) eye", (10, 54), FONT, 0.5, (200, 200, 200), 1)
        # top camera with gaze rays + toy outline
        for e in ("left", "right"):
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
        for e, key in ((("left", "flowL"), ("right", "flowR")) if methods else ()):
            panel = np.zeros((FS, NP * FS, 3), np.uint8)
            panel[:, :FS] = cv2.resize(eyes[e], (FS, FS))
            fl = flows.get(e)
            for j, m in enumerate(methods, 1):
                name = LABEL[m]
                if fl is not None and m in fl:
                    vis = flow_vis(fl[m], maxpx)
                    panel[:, j * FS:(j + 1) * FS] = cv2.resize(vis, (FS, FS), interpolation=cv2.INTER_AREA)
                cv2.putText(panel, name, (j * FS + 10, 24), FONT, 0.6, (255, 255, 255), 1)
                panel[FS - 90:FS - 10, (j + 1) * FS - 90:(j + 1) * FS - 10] = np.maximum(
                    panel[FS - 90:FS - 10, (j + 1) * FS - 90:(j + 1) * FS - 10], wheel)
            cv2.putText(panel, f"full brightness = {a.flow_max_degs:.0f} deg/s (centre)", (FS + 10, FS - 100), FONT, 0.45, (255, 255, 255), 1)
            outs[key].stdin.write(panel.tobytes())
            if ds > 0:
                for m in methods:
                    arr = fl[m][::ds, ::ds] if fl is not None and m in fl else np.full((len(range(0, ev.H, ds)), len(range(0, ev.W, ds)), 2), np.nan)
                    mm[(e, m)][oi] = arr.astype(np.float16)
        tm["overlay_encode"] += time.perf_counter() - t5
        row = dict(video_frame=int(vf), kin_frame=int(kf), t_s=round(float(tsec), 5), head_pitch_deg=round(pitch, 3),
                   toy_x=None if toy.center is None else round(float(toy.center[0]), 2),
                   toy_y=None if toy.center is None else round(float(toy.center[1]), 2))
        for e in ("left", "right"):
            if gaze[e] is not None:
                gh = Rw.T @ gaze[e][0]
                row[f"{e}_az_in_head"] = round(float(np.degrees(np.arctan2(gh[1], gh[0]))), 3)
                row[f"{e}_el_in_head"] = round(float(np.degrees(np.arcsin(gh[2]))), 3)
        rows.append(row)
        oi += 1
    for o in outs.values():
        o.stdin.close(); o.wait()
    for v in mm.values():
        v.flush()
    del mm
    n = max(1, len(rows))
    print(f"chunk {chunk_id}: {n} frames, s/frame: " + ", ".join(f"{k} {v / n:.3f}" for k, v in tm.items()), flush=True)
    return rows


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
        w = bool(a.flow) and c[0] > 0  # with flow: prepend the previous frame as warm-up (not written) so flow is continuous across chunks
        idx = np.concatenate([[c[0] - 1], c]) if w else c
        jobs.append((a, i, vframes[idx], kframes[idx], pitch, odir, w, device))
    if len(jobs) == 1:
        results = [render_chunk(jobs[0])]
    else:
        with get_context("spawn").Pool(len(jobs)) as pool:  # spawn: safe with CUDA/MPS in workers
            results = pool.map(render_chunk, jobs)

    for name in ("head", "eyeL", "eyeR", "preview", "flowL", "flowR"):
        if not (odir / f"{name}_000.mp4").exists():
            continue
        lst = odir / f"{name}_list.txt"
        lst.write_text("".join(f"file '{name}_{i:03d}.mp4'\n" for i in range(len(jobs))))
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy",
                        str(odir / f"{name}.mp4")], check=True)
        for i in range(len(jobs)):
            (odir / f"{name}_{i:03d}.mp4").unlink()
        lst.unlink()
    rows = [r for res in results for r in res]
    # merge per-chunk flow files -> flow_{eye}_{method}.npy (frames aligned with frames.csv / flow_video_frames.npy)
    for f0 in sorted(odir.glob("flow_000_*.npy")):
        key = f0.stem[len("flow_000_"):]
        parts = [odir / f"flow_{i:03d}_{key}.npy" for i in range(len(jobs))]
        arrs = [np.load(p, mmap_mode="r") for p in parts]
        out = np.lib.format.open_memmap(odir / f"flow_{key}.npy", mode="w+", dtype=np.float16,
                                        shape=(sum(len(x) for x in arrs),) + arrs[0].shape[1:])
        i0 = 0
        for x in arrs:
            out[i0:i0 + len(x)] = x; i0 += len(x)
        out.flush(); del out, arrs
        for p in parts:
            p.unlink()
    if a.flow:
        np.save(odir / "flow_video_frames.npy", np.array([r["video_frame"] for r in rows]))
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(odir / "frames.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)
    json.dump(dict(vars(a), pitch_used=pitch, sess=str(sess), out=str(odir)), open(odir / "render_params.json", "w"), indent=2, default=str)
    print(odir)


if __name__ == "__main__":
    main()
