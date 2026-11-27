"""Per-camera temporal median over frames spread across the session -> ferret/toy-free background."""
import sys
from pathlib import Path
import numpy as np
import cv2

sess = Path(sys.argv[1])
n = int(sys.argv[2]) if len(sys.argv) > 2 else 150
out = sess / "clean_plates"
out.mkdir(exist_ok=True)
for v in sorted((sess / "videos").glob("*_synchronized_corrected.mp4")):
    cap = cv2.VideoCapture(str(v))
    N = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    for i in np.linspace(0, N - 1, n).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, f = cap.read()
        if ok:
            frames.append(f[..., 0])  # grayscale video
    med = np.median(np.stack(frames), axis=0).astype(np.uint8)
    cv2.imwrite(str(out / f"{v.name.split('_')[0]}.png"), med)
    print(v.name, len(frames))
