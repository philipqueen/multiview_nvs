"""Render each eye's view (equidistant fisheye, gaze at image center, dorsal up) next to the top camera.

usage: python render_eye.py SESSION START_S DUR_S [--fps 30] [--fov 180] [--size 480] [--out file.mp4]
"""
import argparse, subprocess
from pathlib import Path
import numpy as np
import cv2
import kinematics as K
from cams import load_cams
from scene import Arena, fisheye_rays

ap = argparse.ArgumentParser()
ap.add_argument("sess"); ap.add_argument("start", type=float); ap.add_argument("dur", type=float)
ap.add_argument("--fps", type=float, default=30); ap.add_argument("--fov", type=float, default=180)
ap.add_argument("--size", type=int, default=480); ap.add_argument("--out")
ap.add_argument("--topcam", default="24676894")
a = ap.parse_args()
sess = Path(a.sess)
out = a.out or str(sess / f"eyeview_{a.start:.0f}s_{a.dur:.0f}s.mp4")

kin = K.load(sess)
arena = Arena(sess)
cams = {c.serial: c for c in load_cams(next(sess.glob("*calibration.toml")))}
top = cams[a.topcam]
t_rel = kin["t_utc"] - kin["t_utc"][0]
frames = np.searchsorted(t_rel, np.arange(a.start, a.start + a.dur, 1 / a.fps))
vid_idx = K.video_index(sess, kin["t_utc"][frames], a.topcam)
toy = (kin["toy_face"] + kin["toy_top"]) / 2
X0, X1 = arena.surf["wall_xmin"]["origin"][0], arena.surf["wall_xmax"]["origin"][0]
Y0, Y1 = arena.surf["wall_ymin"]["origin"][1], arena.surf["wall_ymax"]["origin"][1]

S = a.size
th = int(S * top.size[0] / top.size[1])
W_out = th + 2 * S
proc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W_out}x{S}",
                         "-r", str(a.fps), "-i", "-", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", out],
                        stdin=subprocess.PIPE)
cap = cv2.VideoCapture(str(sess / "videos" / f"{a.topcam}_synchronized_corrected.mp4"))
cap.set(cv2.CAP_PROP_POS_FRAMES, int(vid_idx[0])); cur = int(vid_idx[0]) - 1; img = None
col = {"left": (255, 160, 0), "right": (0, 0, 255)}  # BGR: left eye blue, right eye red

for f, vi in zip(frames, vid_idx):
    while cur < vi:
        ok, img = cap.read(); cur += 1
    tp = toy[f]
    if not (X0 < tp[0] < X1 and Y0 < tp[1] < Y1 and -5 < tp[2] < 200):
        tp = None
    up = K.skull_up(kin["skull_quat"][f])[0]
    panels = []
    cam_img = img.copy()
    for eye in ("left", "right"):
        c, g = kin[f"{eye}_center"][f], kin[f"{eye}_target"][f]
        if not (np.all(np.isfinite(c)) and np.all(np.isfinite(g)) and np.all(np.isfinite(up))):
            panels.append(np.zeros((S, S, 3), np.uint8)); continue
        d, inside = fisheye_rays(g - c, up, a.fov, S)
        v = np.where(inside, arena.trace(c, d, toy=tp), 0).reshape(S, S).clip(0, 255).astype(np.uint8)
        p = cv2.cvtColor(v, cv2.COLOR_GRAY2BGR)
        cv2.drawMarker(p, (S // 2, S // 2), col[eye], cv2.MARKER_CROSS, 16, 1)
        cv2.putText(p, f"{eye} eye", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col[eye], 1)
        panels.append(p)
        # gaze ray overlay on top camera (150 mm)
        pts, _ = top.project(np.array([c, c + 150 * (g - c) / np.linalg.norm(g - c)]))
        pts = pts.astype(int)
        cv2.line(cam_img, tuple(pts[0]), tuple(pts[1]), col[eye], 2)
    cam_img = cv2.resize(cam_img, (th, S))
    cv2.putText(cam_img, f"t={t_rel[f]:.2f}s  frame {f}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
    proc.stdin.write(np.hstack([cam_img] + panels).tobytes())
proc.stdin.close(); proc.wait()
print(out)
