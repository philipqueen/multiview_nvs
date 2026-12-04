# Running on the Linux GPU box

```bash
tar -xzf multiview_nvs_linux.tar.gz && cd multiview_nvs
conda env create -f environment.yml && conda activate nvs
python -c "import torch; print(torch.cuda.is_available())"   # must print True
nvidia-smi                                                    # driver / GPU visible
```

## Session already prepared on the Mac (e.g. ferret_420_E05)
```bash
./link_lab_session.sh /home/scholl-lab/ferret_recordings/session_2025-10-14_ferret_420_E05 \
    sessions/session_2025-10-14_ferret_420_E05 session_prep/session_2025-10-14_ferret_420_E05
```

## New session
```bash
./link_lab_session.sh /home/scholl-lab/ferret_recordings/<session> sessions/<session>
./prepare_session.sh sessions/<session>     # then check sessions/<session>/validate_scene.jpg
```
`fit_arena.py` stops `prepare_session.sh` if a check fails (floor not at z=0, implausible box size, wall at the edge of
its search range, ferret tracks outside the box, cameras unlike the reference rig). Then: look at
`sessions/<session>/arena_fit_failed.json`, set walls by hand with `python fit_arena.py sessions/<session> --wall ymax=560`
(or `--force`), and rerun `build_textures.py` and `validate_scene.py`. Then run `validate_loo.py` (below).

## Check GPU vs CPU (first time on a machine)
```bash
python compare_backends.py sessions/<session> 161 0.3    # prints timings and PASS/FAIL
```

## Accuracy check (per session)
```bash
python validate_loo.py sessions/<session>     # leave-one-camera-out error -> sessions/<session>/validation/
```

## Render
All eye-geometry assumptions are in the file passed with `--eye_model` (default `eye_models/default.json`);
copy it, edit, and pass the copy for other assumptions. It is saved with every output.
```bash
python render_frames.py sessions/<session> 158 10 --device gpu            # sample window: movies + data
./run_full.sh sessions/<session> 3                                       # whole session: frame-by-frame data, no movies
./run_full.sh sessions/<session> 3 --flow raft                           # + RAFT optic flow per eye
```
Outputs: see `OUTPUTS.md` (frames.csv, lossless *_frames.mkv, per-pixel arrays; movies only when --movies on).
Full session ≈ 10 GB of lossless frames. RAFT weights download on first use (~21 MB, download.pytorch.org).
