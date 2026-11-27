#!/usr/bin/env bash
# Render a whole session on the GPU.
# usage: ./run_full.sh SESSION_DIR [WORKERS] [extra render_frames.py args...]
# WORKERS = processes sharing the GPU (2-4 overlaps video decode / encode with GPU work).
# Outputs: SESSION_DIR/renders/frames_0s_100000s/{head,eyeL,eyeR,preview,flowL,flowR}.mp4, frames.csv, flow_*.npz
set -euo pipefail
cd "$(dirname "$0")"
S="$1"; W="${2:-3}"; shift $(( $# > 1 ? 2 : 1 ))
python render_frames.py "$S" 0 100000 --device gpu --workers "$W" "$@"
