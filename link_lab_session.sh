#!/usr/bin/env bash
# Build a session folder in the layout this pipeline expects, by symlinking a lab recording folder.
# usage: ./link_lab_session.sh /home/scholl-lab/ferret_recordings/session_XXXX DEST_DIR [PREP_DIR]
# PREP_DIR (optional): already-prepared files for this session (clean_plates/, textures/, arena_fit.json),
#   e.g. session_prep/<session> from the staging bundle; copied into DEST_DIR so prepare_session.sh can be skipped.
set -euo pipefail
SRC="$1"; DST="$2"; PREP="${3:-}"
mkdir -p "$DST"
ln -sfn "$SRC/base_data/synchronized_corrected_videos" "$DST/videos"
ln -sfn "$SRC/full_recording/analyzable_output" "$DST/analyzable_output"
ln -sf "$(ls "$SRC"/calibration/*calibration*.toml | head -1)" "$DST/"
if [ -n "$PREP" ]; then
  cp -R "$PREP"/clean_plates "$PREP"/textures "$PREP"/arena_fit.json "$DST/"
fi
ls -l "$DST"
