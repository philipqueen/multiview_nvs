# multiview_nvs — notes for picking this up on a Linux GPU machine

Status as of 2026-11-27: pipeline works on the Mac (CPU) for the 420_E05 sample session; GPU backend verified
against the CPU reference on Apple MPS only. **Not yet run on the System76 / CUDA.** Setup steps: `LINUX_SETUP.md`.

## What it does
Per synchronized video frame (90 fps): re-textures a model of the arena (floor + 4 walls) from all 5 live
camera frames, then renders
- a head-centric view (pinhole, 120°, camera between the eyes, pitched up to the session's median gaze elevation),
- a left and right eye view (camera at the tracked pupil centre, along the tracked gaze, no roll relative to the
  head camera, 90° circular aperture),
- the toy as a ball + tail proxy coloured from the live frames.

## Code map
| file | role |
|---|---|
| `render_frames.py` | main per-frame loop (`render_chunk`), cameras/poses, overlays, video output, multiprocessing |
| `backends.py` | render engines: `NumpyBackend` (CPU reference), `TorchBackend` (cuda/mps), `RaftFlow`, `pick_device` |
| `live_scene.py` | `LiveArena` (per-frame camera sampling + per-view blending), ferret/toy masks, `ToyProxy` |
| `scene.py` | `Arena` box ray tracer (static textures) |
| `cams.py`, `kinematics.py` | calibration camera model; loading tracks (cached as npz/npy in the session folder) |
| `make_clean_plates.py`, `fit_arena.py`, `build_textures.py`, `validate_scene.py` | one-time per-session prep (`fit_arena.py` uses `arena_reference.json`) |
| `compare_backends.py` | GPU vs CPU agreement + timing on a short clip — run first on any new machine |
| `validate_loo.py` | leave-one-camera-out accuracy (and `--view_power` tuning) per session |
| `quality.py` | per-pixel source resolution (how coarse the camera data is, in degrees of the eye's view) |
| `eye_models/` | eye-geometry assumption files passed with `--eye_model` (default.json, snout_guess.json) |
| `OUTPUTS.md` | what each output file / `frames.csv` column means |
| `session_prep/<session>/` | prepared files for 420_E05 (clean plates, textures, arena_fit.json with the hand-fixed +y wall) |
| `old/` | superseded prototypes (fisheye / panorama versions), kept for reference only |

## Data contract (the only thing that depends on how data is organised)
The renderer reads one session folder:
```
SESSION/
  videos/<serial>_synchronized_corrected.mp4, <serial>_synchronized_timestamps_utc.npy   (all cameras)
  *calibration.toml                     (freemocap/anipose; [cam_i].name starts with the serial)
  analyzable_output/
    common_timestamps_original.npy, eye_data_quality.csv
    gaze_kinematics/{left,right}_gaze_kinematics.csv
    skull_kinematics/skull_kinematics.csv, skull_reference_geometry.json
    skull_and_spine_trajectories_resampled.csv, toy_trajectories_resampled.csv
  clean_plates/, textures/, arena_fit.json        (made by prepare_session.sh, or copied from session_prep/)
```
`link_lab_session.sh` builds this with symlinks from the Dropbox-style layout
(`base_data/synchronized_corrected_videos`, `full_recording/analyzable_output`, `calibration/*.toml`).
**The Linux data repository is organised differently: rewrite `link_lab_session.sh` for it.** Nothing else should
need to change.

Important: use the `synchronized_corrected` videos, not `raw_videos`. The synchronized ones are raw frames trimmed
to a common start (no temporal interpolation) but spatially corrected (~4 px shift + warp, ~4% darker), and the
calibration was computed on them. Tracks are resampled to 120 Hz; each video frame takes the nearest track sample.

## Checklist for the first Linux session
1. `nvidia-smi`; `conda env create -f environment.yml`; `torch.cuda.is_available()` is True.
2. Adapt `link_lab_session.sh`; link 420_E05 with its `session_prep/` (so results are comparable to the Mac).
3. `python compare_backends.py <session> 161 0.3` → PASS; note the GPU time per frame.
4. 10 s test clip with `--device gpu` (e.g. 158–168 s, the running bout); compare to the Mac preview.
5. Tune `--workers` (2–4 processes sharing one GPU overlap decode/encode with GPU work).
6. Full run: `./run_full.sh <session> 3` (add `--flow raft` for optic flow). Run inside tmux/screen.
7. For new sessions: `prepare_session.sh`, check `validate_scene.jpg` and run `validate_loo.py`; if `fit_arena.py`
   stops on a failed check, see "Arena fit" below.

## Reference numbers (Mac, M5)
- CPU, 8 workers: ~4 frames/s → full 6-min session (32,834 frames) ≈ 2.3 h.
- MPS per frame: head 0.04 s, eyes 0.06 s; RAFT-large 720 px ≈ 0.37 s/pair (the Mac GPU is not to be used for runs).
- GPU vs CPU: < 1 grey level mean difference; geometric flow identical.

## Accuracy (420_E05, leave-one-camera-out, 12 frames)
Mean abs error of rendered vs real held-out camera, grey levels 0-255, ferret excluded:
surfaces 15.8 (top camera 11, side cameras 14-19; medians 8-13, p90 35-45), toy proxy 19.6. Errors sit at edges
(stripe borders, photo detail): ~1-2 px misregistration, not exposure (camera brightness bias within ±7).
View-direction weighting: power 0 -> 17.9, 16 -> 16.2, 32 -> 15.8 (default), 64 -> 15.7, 128 -> 15.8.
Source resolution in eye views: median ~0.4°/source pixel (eye render pixel 0.125°), p90 ~1.8° near the floor.

## Outputs
Full runs write frame-by-frame data (frames.csv, lossless frames, per-pixel arrays: `OUTPUTS.md`) with
`--movies off`; viewing movies are made only for sample windows. Test on this Mac with `--device cpu` only.

## Arena fit (`fit_arena.py`)
The box is the same physical arena in every session, but the floor painting, the wall-monitor content and a rolled
black cloth along the floor edge change, so the fit does not use what the surfaces look like:
1. start box = the reference box (`arena_reference.json`: 420_E05's hand-checked walls + its camera positions), carried
   into the session's calibration frame by a similarity fit of the camera positions (cameras are mounted on the box);
2. each wall refined within +-100 mm to minimise the leave-one-camera-out error on the clean plates (a fast stand-in
   for `validate_loo.py`: each plate predicted from the other cameras through the box, view-weighted as the renderer);
3. checks (floor agrees best at z=0, size 880-1020 mm, wall not at the search edge, ferret tracks inside, box yaw < 3 deg,
   camera-rig residual < 150 mm). A failed check writes `arena_fit_failed.json` and exits 1. `--wall NAME=MM` fixes
   walls by hand, `--no_refine` uses the start box, `--force` writes despite failed checks,
   `--save_reference` makes a checked session the new reference.

Results so far (leave-one-camera-out surface error, `validate_loo.py`, 12 frames, view_power 32):
- 420_E05: hand-checked walls 15.79; refit from the reference 16.23 (xmin/xmax/ymin within 4-10 mm of the hand fit,
  ymax 534 vs 564: the +y wall is only seen at grazing angles and the plate error is shallow there; real-frame LOO
  prefers 564 -> keep the hand-checked fit for E05).
- 757_P41_E13 (striped floor, checkerboard monitors, cloth roll): box x [-498, 425] y [-397, 561] (923 x 958 mm), 36.8
  (walls at the cloth line 46.7). Higher than E05 because of high-contrast content and view-dependent monitor brightness,
  not geometry (validate_scene.jpg lines up).
- Camera rig vs 420_E05: residuals 5-32 mm after a similarity fit, scale 0.966, yaw -1.3 deg: cameras/calibration
  differ between sessions, so the transferred box is only a start (~2-4 cm). Calibration file names are unreliable
  (a naming bug copied the same name to many sessions).

## Assumptions / known limitations
- Arena = planar box aligned to calibration axes; anything off those planes (eye-camera cable, experimenter's
  hand/arm, corner posts) is smeared onto walls/floor. Above the walls is black (no camera data).
- Ferret masked by generous capsules around DLC points (radii guessed); toy = fixed 20 mm ball on the floor + tail.
- Camera blending: resolution² × view-direction-similarity¹⁶ (`--view_power`), a tuning choice.
- Eye geometry (aperture, origin, visual-axis offset, torsion, snout) lives in the `--eye_model` file; defaults:
  90° aperture, pupil-centre origin, optical axis (no offset), no torsion, guessed snout (`eye_models/snout_guess.json`).
  A skull mesh (.obj/.stl in the skull frame, optional 4x4 transform) can replace the snout guess.
- Gaze lines diverge ~63° (never converge in this session): 90° apertures overlap ~27°, 120° ≈ 57°.

## Open items / ideas
- Absolute scale: the fitted floor is 952 x 934 calibration-mm, but the arena floor is nominally 1 x 1 m (image corners
  agree with the fit). Either 1 m is not the inner floor or the calibration scale is ~5-7% small (charuco square
  size, 57 mm in the toml, to be confirmed). Angles/renders are unaffected; mm outputs and the fixed-mm constants
  (toy radius, mask radii, pupil offset, snout) are not. Need the board's real square size or an inner floor measurement.
- TODO: get the true charuco board dimensions (square and marker size) used for the arena calibration, for an
  absolute scale and better arena / resolution estimates.
- Optic flow is parked (`--flow` off by default). Preference: RAFT on the GPU (`--flow raft`).
- Scan the toy once (photogrammetry) and pose it from its 3 keypoints instead of the ball proxy.
- Set the eye model from anatomy: aperture from the ferret monocular field, visual-axis offset, skull mesh.
- Grey out / flag eye views on blink or low-quality frames (`eye_data_quality`).
- Sessions with monitors: add each screen as a surface (live camera texture now; better: stimulus frames + PsychoPy timing).
