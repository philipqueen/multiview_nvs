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
If fit_arena prints a WARNING for a wall, set that wall's offset in `arena_fit.json` and rerun `python build_textures.py sessions/<session>`.

## Check GPU vs CPU (first time on a machine)
```bash
python compare_backends.py sessions/<session> 161 0.3    # prints timings and PASS/FAIL
```

## Render
```bash
python render_frames.py sessions/<session> 158 10 --device gpu            # test clip (start s, duration s)
./run_full.sh sessions/<session> 3                                       # whole session, 3 workers sharing the GPU
./run_full.sh sessions/<session> 3 --flow raft                           # + RAFT optic flow per eye
```
Outputs: `sessions/<session>/renders/frames_<start>s_<dur>s/` — head.mp4, eyeL.mp4, eyeR.mp4, preview.mp4, frames.csv
(+ flowL/flowR.mp4 and flow_*.npy with --flow). RAFT weights download on first use (~21 MB, download.pytorch.org).
