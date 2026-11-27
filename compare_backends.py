"""Check the GPU backend against the CPU reference on a short clip, and time both.

usage: python compare_backends.py SESSION [START_S] [DUR_S]
Pass: mean |GPU - CPU| below ~1 grey level for head/eyeL/eyeR (differences = float32 + video compression).
"""
import subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np

sess = sys.argv[1]
start = sys.argv[2] if len(sys.argv) > 2 else "161"
dur = sys.argv[3] if len(sys.argv) > 3 else "0.3"
here = Path(__file__).parent
tmp = Path(tempfile.mkdtemp(prefix="nvs_cmp_"))
for dev in ("cpu", "gpu"):
    t = time.perf_counter()
    subprocess.run([sys.executable, str(here / "render_frames.py"), sess, start, dur, "--device", dev,
                    "--out", str(tmp / dev)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print(f"{dev}: {time.perf_counter() - t:.1f} s (incl. setup)")


def frames(p):
    W, H = map(int, subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                    "stream=width,height", "-of", "csv=p=0", str(p)], capture_output=True, text=True).stdout.strip().split(","))
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(p), "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, H, W).astype(float)


ok = True
for name in ("head", "eyeL", "eyeR"):
    a, b = frames(tmp / "cpu" / f"{name}.mp4"), frames(tmp / "gpu" / f"{name}.mp4")
    d = np.abs(a - b).mean() if len(a) == len(b) else np.inf
    ok &= d < 1.5
    print(f"{name}: frames {len(a)}/{len(b)}  mean |gpu-cpu| {d:.2f}")
print("PASS" if ok else "FAIL", "| outputs in", tmp)
