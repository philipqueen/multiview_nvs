#!/usr/bin/env bash
# Whole session, frame-by-frame data on the GPU (no viewing movies; make those for sample windows separately).
# usage: ./run_full.sh SESSION_DIR [WORKERS] [extra render_frames.py args, e.g. --flow raft --eye_model eye_models/x.json]
# WORKERS = processes sharing the GPU (2-4 overlaps video decode/encode with GPU work).
# Outputs: SESSION_DIR/renders/frames_0s_100000s/ (see OUTPUTS.md)
# Sample movies:  python render_frames.py SESSION_DIR 158 10 --device gpu --frames_out none
set -euo pipefail
cd "$(dirname "$0")"
S="$1"; W="${2:-3}"; shift $(( $# > 1 ? 2 : 1 ))
python render_frames.py "$S" 0 100000 --device gpu --workers "$W" --movies off "$@"
