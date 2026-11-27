# Outputs of `render_frames.py`

One output folder per run (`SESSION/renders/frames_<start>s_<dur>s/` unless `--out`). Every row / frame corresponds
to one synchronized video frame (90 fps; `--step N` = every Nth). Units: mm, degrees, seconds.

## Frame-by-frame data (the main product)
| file | content |
|---|---|
| `frames.csv` | one row per rendered frame (columns below) |
| `head_frames.mkv`, `eyeL_frames.mkv`, `eyeR_frames.mkv` | every rendered frame, lossless (FFV1, 8-bit grey, no overlays). `--frames_out lossless` (default) |
| `eye_pixel_angles.npy`, `head_pixel_angles.npy` | (H, W, 2) angular coordinates of each pixel: `[x_deg, y_deg]`, x = right +, y = up +, relative to the view axis |
| `res_left.npy`, `res_right.npy` | (frames, H/ds, W/ds) float16: source resolution, degrees spanned by one source-camera pixel (see `quality.py`); NaN = no surface data (sky, toy, outside aperture). Grid = `pixel_angles[::ds, ::ds]` |
| `flow_{left,right}_{geo,dis,raft}.npy` | only with `--flow`: (frames, H/ds, W/ds, 2) optic flow, px/frame at full resolution, frame k-1 -> k |
| `eye_model_used.json`, `render_params.json` | the eye-geometry assumptions and all run parameters |

Load the lossless frames, e.g. `ffmpeg -i eyeL_frames.mkv -f rawvideo -pix_fmt gray -` -> (frames, 720, 720) uint8.

## Viewing movies (for sample windows; `--movies on`, default)
`head.mp4`, `eyeL.mp4`, `eyeR.mp4`, `preview.mp4` (+ `flowL/flowR.mp4` with `--flow`): H.264 with overlays (degree
rulers, gaze trails, snout outline, top camera). Full-session runs use `--movies off`; make movies for chosen
windows with short runs.

## `frames.csv` columns
| column | meaning |
|---|---|
| `video_frame`, `kin_frame`, `t_s` | synchronized video frame index, nearest tracking sample (120 Hz), time from video start |
| `head_pitch_deg` | head-camera pitch above the skull nose axis (constant per run) |
| `head_x,y,z`, `head_qw,qx,qy,qz` | skull origin (midpoint between eyes) and skull orientation in the world (x nose, y left, z dorsal) |
| `toy_x,y,z` | toy proxy centre (ball, radius 20 mm) |
| `toy_head_x_deg`, `toy_head_y_deg` | toy centre in the head view's angular coordinates |
| `{eye}_quality_low/medium/high` | eye-tracking quality flags (1 = good) from `eye_data_quality.csv` |
| `{eye}_origin_x,y,z` | eye camera position (per eye model: pupil centre by default) |
| `{eye}_gaze_x,y,z` | tracked optical axis, world unit vector |
| `{eye}_az_in_head`, `{eye}_el_in_head` | optical axis in the skull frame (az + = left, el + = dorsal) |
| `{eye}_axis_az_in_head`, `{eye}_axis_el_in_head` | axis the eye view is centred on (optical + visual-axis offset from the eye model) |
| `{eye}_toy_x_deg`, `{eye}_toy_y_deg`, `{eye}_toy_ecc_deg` | toy centre in that eye's view (x right +, y up +) and its angle from the view axis |
| `{eye}_toy_in_aperture`, `{eye}_toy_dist_mm`, `{eye}_toy_radius_deg` | toy inside the circular aperture; distance from the eye; angular radius |
| `{eye}_res_centre10_deg` | median source resolution within 10° of the view centre |
| `{eye}_data_frac` | fraction of the aperture with scene data (rest: above the walls / no camera coverage) |
| `vergence_deg` | angle between the two tracked optical axes |
| `axis_sep_deg`, `overlap_width_deg` | angle between the two view axes; aperture minus that (angular width of binocular overlap) |
| `toy_in_both` | toy inside both apertures |
