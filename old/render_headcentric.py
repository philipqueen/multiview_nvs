"""Head-centric world view + eye-centric views derived from it.

1) Head view: one camera at the skull origin (midpoint between eyes), axes = skull frame
   (x nose/forward, y left, z dorsal). Rendered as a full equirectangular panorama:
   azimuth (+ = animal's left) on x, elevation on y.
2) Eye views: resampled from the head panorama, rotated so each eye's in-head gaze direction is at the center
   (up = head dorsal). Eye translation (~12 mm) is ignored by design: these are rotations of the head view.

usage: python render_headcentric.py SESSION START_S DUR_S [--fps 30] [--ppd 3]
outputs (in SESSION/renders/): head_*.mp4, eyeL_*.mp4, eyeR_*.mp4, preview_*.mp4
"""
import argparse, subprocess
from pathlib import Path
import numpy as np
import cv2
from scipy.spatial.transform import Rotation as Rot
import kinematics as K
from cams import load_cams
from scene import Arena

ap = argparse.ArgumentParser()
ap.add_argument("sess"); ap.add_argument("start", type=float); ap.add_argument("dur", type=float)
ap.add_argument("--fps", type=float, default=30)
ap.add_argument("--ppd", type=float, default=3, help="panorama pixels per degree")
ap.add_argument("--head_az", type=float, default=150, help="head view display half-width (deg)")
ap.add_argument("--head_el", type=float, nargs=2, default=[-60, 90], help="head view display elevation range")
ap.add_argument("--eye_az", type=float, default=60, help="eye view half-width (deg)")
ap.add_argument("--eye_el", type=float, default=45, help="eye view half-height (deg)")
ap.add_argument("--topcam", default="24676894")
a = ap.parse_args()
sess = Path(a.sess)
odir = sess / "renders"; odir.mkdir(exist_ok=True)
tag = f"{a.start:.0f}s_{a.dur:.0f}s"

kin = K.load(sess)
arena = Arena(sess)
top = {c.serial: c for c in load_cams(next(sess.glob("*calibration.toml")))}[a.topcam]
t_rel = kin["t_utc"] - kin["t_utc"][0]
frames = np.searchsorted(t_rel, np.arange(a.start, a.start + a.dur, 1 / a.fps))
vid_idx = K.video_index(sess, kin["t_utc"][frames], a.topcam)
toy = (kin["toy_face"] + kin["toy_top"]) / 2
s = arena.surf
X0, X1, Y0, Y1 = s["wall_xmin"]["origin"][0], s["wall_xmax"]["origin"][0], s["wall_ymin"]["origin"][1], s["wall_ymax"]["origin"][1]
R_skull = Rot.from_quat(kin["skull_quat"][:, [1, 2, 3, 0]]).as_matrix()  # columns = skull axes in world


def sph(az, el):
    """deg -> unit vectors in a frame with x fwd, y left, z up."""
    az, el = np.deg2rad(az), np.deg2rad(el)
    return np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], -1)


# full-sphere head panorama grid: column 0 = az +180 (left/behind) ... right edge = az -180; row 0 = el +90
p = a.ppd
PW, PH = int(360 * p), int(180 * p)
pan_az = 180 - (np.arange(PW) + 0.5) / p
pan_el = 90 - (np.arange(PH) + 0.5) / p
AZ, EL = np.meshgrid(pan_az, pan_el)
pan_dirs = sph(AZ, EL).reshape(-1, 3)


def pan_xy(az, el):
    return (180 - az) * p - 0.5, (90 - el) * p - 0.5


# head display crop
hx0, hx1 = [int(round(v)) for v in pan_xy(np.array([a.head_az, -a.head_az]), 0)[0]]
hy0, hy1 = [int(round(v)) for v in pan_xy(0, np.array([a.head_el[1], a.head_el[0]]))[1]]

# eye view grid (az/el relative to gaze; + = left / up), same pixel density
EW, EH = int(2 * a.eye_az * p), int(2 * a.eye_el * p)
eaz = a.eye_az - (np.arange(EW) + 0.5) / p
eel = a.eye_el - (np.arange(EH) + 0.5) / p
EAZ, EEL = np.meshgrid(eaz, eel)
eye_local = sph(EAZ, EEL)  # (EH,EW,3) in eye frame (fwd, left, up)


def eye_maps(g_head):
    f = g_head / np.linalg.norm(g_head)
    up = np.array([0, 0, 1.0]) - f[2] * f; up /= np.linalg.norm(up)
    left = np.cross(up, f)
    d = eye_local[..., :1] * f + eye_local[..., 1:2] * left + eye_local[..., 2:] * up
    az = np.degrees(np.arctan2(d[..., 1], d[..., 0])); el = np.degrees(np.arcsin(np.clip(d[..., 2], -1, 1)))
    mx, my = pan_xy(az, el)
    return mx.astype(np.float32), my.astype(np.float32), f, left, up


def to_eye_px(v, f, left, up):
    """head-frame direction -> pixel in eye view (or None if outside)."""
    v = v / np.linalg.norm(v)
    az = np.degrees(np.arctan2(v @ left, v @ f)); el = np.degrees(np.arcsin(np.clip(v @ up, -1, 1)))
    if abs(az) > a.eye_az or abs(el) > a.eye_el:
        return None
    return int((a.eye_az - az) * p), int((a.eye_el - el) * p)


def ffmpeg(path, w, h):
    return subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
                             "-r", str(a.fps), "-i", "-", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
                             str(path)], stdin=subprocess.PIPE)


HW, HH = hx1 - hx0, hy1 - hy0
TW = int(HH * top.size[0] / top.size[1])
out_head = ffmpeg(odir / f"head_{tag}.mp4", HW, HH)
out_L = ffmpeg(odir / f"eyeL_{tag}.mp4", EW, EH)
out_R = ffmpeg(odir / f"eyeR_{tag}.mp4", EW, EH)
PVW = max(TW + HW, 2 * EW)
out_pv = ffmpeg(odir / f"preview_{tag}.mp4", PVW, HH + EH)

cap = cv2.VideoCapture(str(sess / "videos" / f"{a.topcam}_synchronized_corrected.mp4"))
cap.set(cv2.CAP_PROP_POS_FRAMES, int(vid_idx[0])); cur = int(vid_idx[0]) - 1; img = None
COL = {"left": (255, 160, 0), "right": (0, 0, 255)}  # BGR
FONT = cv2.FONT_HERSHEY_SIMPLEX
trail = {"left": [], "right": []}

for f, vi in zip(frames, vid_idx):
    while cur < vi:
        ok, img = cap.read(); cur += 1
    Rw = R_skull[f]; O = kin["skull_pos"][f]
    tp = toy[f]
    if not (X0 < tp[0] < X1 and Y0 < tp[1] < Y1 and -5 < tp[2] < 200):
        tp = None
    if np.all(np.isfinite(Rw)) and np.all(np.isfinite(O)):
        pan = arena.trace(O, pan_dirs @ Rw.T, toy=tp).reshape(PH, PW).clip(0, 255).astype(np.uint8)
    else:
        pan = np.zeros((PH, PW), np.uint8)

    # head view + gaze markers
    head = cv2.cvtColor(pan[hy0:hy1, hx0:hx1], cv2.COLOR_GRAY2BGR)
    for az in range(-150, 151, 30):
        x = int(pan_xy(az, 0)[0]) - hx0
        if 0 <= x < HW: cv2.line(head, (x, 0), (x, HH - 1), (60, 60, 60), 1)
    for el in range(-60, 91, 30):
        y = int(pan_xy(0, el)[1]) - hy0
        if 0 <= y < HH: cv2.line(head, (0, y), (HW - 1, y), (60, 60, 60), 1)
    cv2.drawMarker(head, (int(pan_xy(0, 0)[0]) - hx0, int(pan_xy(0, 0)[1]) - hy0), (0, 255, 0), cv2.MARKER_TILTED_CROSS, 14, 2)
    cam_img = img.copy()
    eyes = {}
    for eye in ("left", "right"):
        c, gt = kin[f"{eye}_center"][f], kin[f"{eye}_target"][f]
        if not (np.all(np.isfinite(c)) and np.all(np.isfinite(gt)) and np.all(np.isfinite(Rw))):
            eyes[eye] = np.zeros((EH, EW, 3), np.uint8); continue
        g_head = Rw.T @ (gt - c)
        mx, my, ef, el_, eu = eye_maps(g_head)
        ev = cv2.remap(pan, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        ev = cv2.cvtColor(ev, cv2.COLOR_GRAY2BGR)
        cv2.drawMarker(ev, (EW // 2, EH // 2), COL[eye], cv2.MARKER_CROSS, 18, 2)
        hp = to_eye_px(np.array([1.0, 0, 0]), ef, el_, eu)  # head-forward (nose) direction
        if hp: cv2.drawMarker(ev, hp, (0, 255, 0), cv2.MARKER_TILTED_CROSS, 14, 2)
        other = "right" if eye == "left" else "left"
        oc, ot = kin[f"{other}_center"][f], kin[f"{other}_target"][f]
        if np.all(np.isfinite(ot)):
            op = to_eye_px(Rw.T @ (ot - oc), ef, el_, eu)
            if op: cv2.circle(ev, op, 7, COL[other], 2)
        cv2.putText(ev, f"{eye} eye-centric", (8, 22), FONT, 0.6, COL[eye], 2)
        eyes[eye] = ev
        gh = g_head / np.linalg.norm(g_head)
        az, elv = np.degrees(np.arctan2(gh[1], gh[0])), np.degrees(np.arcsin(gh[2]))
        x, y = pan_xy(az, elv)
        trail[eye] = (trail[eye] + [(int(x) - hx0, int(y) - hy0)])[-int(a.fps / 2):]
        for q0, q1 in zip(trail[eye][:-1], trail[eye][1:]):
            cv2.line(head, q0, q1, COL[eye], 1)
        cv2.circle(head, trail[eye][-1], 7, COL[eye], 2)
        pts, _ = top.project(np.array([c, c + 150 * (gt - c) / np.linalg.norm(gt - c)]))
        cv2.line(cam_img, tuple(pts[0].astype(int)), tuple(pts[1].astype(int)), COL[eye], 2)
    cv2.putText(head, "head-centric   L <- az -> R", (8, 22), FONT, 0.6, (0, 255, 255), 2)

    out_head.stdin.write(head.tobytes())
    out_L.stdin.write(eyes["left"].tobytes())
    out_R.stdin.write(eyes["right"].tobytes())
    cam_img = cv2.resize(cam_img, (TW, HH))
    cv2.putText(cam_img, f"t={t_rel[f]:.2f}s", (8, 22), FONT, 0.6, (0, 255, 255), 2)
    pv = np.zeros((HH + EH, PVW, 3), np.uint8)
    pv[:HH, :TW] = cam_img; pv[:HH, TW:TW + HW] = head
    pv[HH:, :EW] = eyes["left"]; pv[HH:, EW:2 * EW] = eyes["right"]
    out_pv.stdin.write(pv.tobytes())

for o in (out_head, out_L, out_R, out_pv):
    o.stdin.close(); o.wait()
print(odir)
