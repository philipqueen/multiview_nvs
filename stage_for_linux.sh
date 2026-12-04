#!/usr/bin/env bash
# Bundle code + prepared session files (no videos / tracking outputs: those are linked on the box).
# usage: ./stage_for_linux.sh SESSION_DIR [SESSION_DIR ...]   -> stage/multiview_nvs_linux.tar.gz
set -euo pipefail
cd "$(dirname "$0")"
OUT=stage/multiview_nvs; rm -rf stage; mkdir -p "$OUT/session_prep"
cp cams.py kinematics.py scene.py live_scene.py backends.py occluders.py render_frames.py \
   make_clean_plates.py fit_arena.py build_textures.py validate_scene.py validate_loo.py quality.py diag_orthomap.py compare_backends.py \
   arena_reference.json environment.yml prepare_session.sh link_lab_session.sh run_full.sh LINUX_SETUP.md NOTES.md OUTPUTS.md "$OUT/"
cp -R eye_models "$OUT/"
for S in "$@"; do
  name=$(basename "$S"); mkdir -p "$OUT/session_prep/$name"
  cp -R "$S"/clean_plates "$S"/textures "$S"/arena_fit.json "$OUT/session_prep/$name/"
  cp "$S"/validate_scene.jpg "$OUT/session_prep/$name/" 2>/dev/null || true
done
tar -czf stage/multiview_nvs_linux.tar.gz -C stage multiview_nvs
ls -lh stage/multiview_nvs_linux.tar.gz
