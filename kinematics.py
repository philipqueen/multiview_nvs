"""Load eye/skull/toy tracks into arrays (cached as npz) and map kinematic frames to video frames."""
from pathlib import Path
import numpy as np
import pandas as pd


def _piv(df, traj, comps, col="trajectory"):
    return df[df[col] == traj].pivot(index="frame", columns="component", values="value")[list(comps)].to_numpy()


def load(sess):
    sess = Path(sess)
    cache = sess / "kinematics_cache.npz"
    if cache.exists():
        return dict(np.load(cache))
    a = sess / "analyzable_output"
    out = {}
    for eye in ("left", "right"):
        g = pd.read_csv(a / f"gaze_kinematics/{eye}_gaze_kinematics.csv")
        out[f"{eye}_center"] = _piv(g, "keypoint__eyeball_center", "xyz")
        out[f"{eye}_target"] = _piv(g, "keypoint__gaze_target", "xyz")
    s = pd.read_csv(a / "skull_kinematics/skull_kinematics.csv")
    out["skull_quat"] = _piv(s, "orientation", "wxyz")
    out["skull_pos"] = _piv(s, "position", "xyz")
    t = pd.read_csv(a / "toy_trajectories_resampled.csv")
    for k in ("toy_face", "toy_top", "toy_tail"):
        out[k] = _piv(t, k, "xyz")
    q = pd.read_csv(a / "eye_data_quality.csv")
    for eye in ("left", "right"):
        sub = q[(q.trajectory == f"{eye}_eye_data_quality")]
        out[f"{eye}_quality"] = sub.pivot(index="frame", columns="component", values="value").to_numpy()
    out["t_utc"] = np.load(a / "common_timestamps_original.npy")
    np.savez(cache, **out)
    return out


def skull_up(quat_wxyz):
    """Skull dorsal (+z) axis in world, from orientation quaternion(s)."""
    w, x, y, z = np.moveaxis(np.atleast_2d(quat_wxyz), -1, 0)
    return np.stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], -1)


def video_index(sess, t_utc, serial):
    tv = np.load(Path(sess) / "videos" / f"{serial}_synchronized_timestamps_utc.npy") / 1e9
    i = np.clip(np.searchsorted(tv, t_utc), 1, len(tv) - 1)
    return np.where(np.abs(tv[i - 1] - t_utc) < np.abs(tv[i] - t_utc), i - 1, i)


def load_points(sess):
    """All skull/spine keypoints (resampled, same frames as kinematics) -> {name: (F,3)}; cached."""
    sess = Path(sess)
    cache = sess / "points_cache.npz"
    if cache.exists():
        return dict(np.load(cache))
    s = pd.read_csv(sess / "analyzable_output" / "skull_and_spine_trajectories_resampled.csv")
    out = {k: _piv(s, k, "xyz") for k in s.trajectory.unique()}
    np.savez(cache, **out)
    return out


def load_pupil(sess, eye):
    """Tracked pupil centre (world mm, per kinematic frame) -- used as the corneal camera position; cached."""
    sess = Path(sess)
    cache = sess / f"pupil_{eye}_cache.npy"
    if cache.exists():
        return np.load(cache)
    g = pd.read_csv(sess / "analyzable_output" / f"gaze_kinematics/{eye}_gaze_kinematics.csv")
    out = _piv(g, "keypoint__pupil_center", "xyz")
    np.save(cache, out)
    return out
