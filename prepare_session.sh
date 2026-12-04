#!/usr/bin/env bash
# One-time per session: background plates, arena fit, textures, validation image.
# usage: ./prepare_session.sh SESSION_DIR
# SESSION_DIR must contain: videos/ (*_synchronized_corrected.mp4 + *_timestamps_utc.npy),
#   *calibration.toml, analyzable_output/   (see link_lab_session.sh)
# After running: check SESSION_DIR/validate_scene.jpg (real | rendered per camera) and any WARNING from fit_arena.py.
# fit_arena.py stops the script (exit 1) if a check fails; see its message and SESSION_DIR/arena_fit_failed.json.
set -euo pipefail
cd "$(dirname "$0")"
S="$1"
python make_clean_plates.py "$S" 150
python fit_arena.py "$S"
python build_textures.py "$S"
python validate_scene.py "$S"
echo "done: inspect $S/validate_scene.jpg"
