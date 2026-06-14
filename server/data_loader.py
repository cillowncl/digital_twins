import pandas as pd
import numpy as np
from pathlib import Path

OUT_DIR = Path("outputs")

KP_MAP = {
    "L_Shoulder": "left_shoulder",
    "R_Shoulder": "right_shoulder",
    "L_Elbow":    "left_elbow",
    "R_Elbow":    "right_elbow",
    "L_Wrist":    "left_wrist",
    "R_Wrist":    "right_wrist",
    "L_Hip":      "left_hip",
    "R_Hip":      "right_hip",
}

LEAN_THRESHOLD = 25.0   # degrees — above this counts as "leaning"
SYM_THRESHOLD  = 85.0   # % — below this counts as "asymmetric"


def load_session(session="s05"):
    pose = pd.read_csv(OUT_DIR / f"{session}_pose.csv")

    obs = pd.read_csv(OUT_DIR / f"{session}_obs.csv")
    obs.columns = obs.columns.str.strip()
    if "stimestamp" in obs.columns:
        obs = obs.rename(columns={"stimestamp": "timestamp"})

    imu = pd.read_csv(OUT_DIR / f"{session}_imu.csv")

    t0 = pose["timestamp"].min()
    pose["t"] = pose["timestamp"] - t0
    obs["t"]  = obs["timestamp"]  - t0

    imu_ts = imu["timestamp"]
    if imu_ts.median() > 1e12:
        imu["t"] = imu_ts / 1e9 - t0
    else:
        imu["t"] = imu_ts - t0

    print(f"[loader] pose={len(pose)} obs={len(obs)} imu={len(imu)}")
    print(f"[loader] pose t: {pose['t'].min():.2f}–{pose['t'].max():.2f}s")
    print(f"[loader] obs  t: {obs['t'].min():.2f}–{obs['t'].max():.2f}s")
    print(f"[loader] imu  t: {imu['t'].min():.2f}–{imu['t'].max():.2f}s")
    return pose, obs, imu


def _trunk_lean(kpts):
    """
    Forward trunk lean in degrees.
    RealSense: X=right, Y=down, Z=forward(depth).
    Vector hip→shoulder: expected to point up (−Y) with slight forward (Z) tilt.
    lean = arctan2(|ΔZ|, |ΔY|)  → 0° = perfectly upright, 90° = fully horizontal.
    """
    ls = kpts.get("left_shoulder")
    rs = kpts.get("right_shoulder")
    lh = kpts.get("left_hip")
    rh = kpts.get("right_hip")
    if not (ls and rs and lh and rh):
        return None
    sh = np.array([(ls[0]+rs[0])/2, (ls[1]+rs[1])/2, (ls[2]+rs[2])/2])
    hp = np.array([(lh[0]+rh[0])/2, (lh[1]+rh[1])/2, (lh[2]+rh[2])/2])
    vec = sh - hp
    dy, dz = abs(vec[1]), abs(vec[2])
    if dy < 0.01:
        return None
    return round(float(np.degrees(np.arctan2(dz, dy))), 1)


def _gait_sym(kpts):
    """
    Arm-swing symmetry 0–100%.
    Uses elbow height (Y) asymmetry normalised by shoulder width.
    During walking, elbows swing alternately; asymmetry indicates limp / pain-avoidance.
    """
    ls = kpts.get("left_shoulder")
    rs = kpts.get("right_shoulder")
    le = kpts.get("left_elbow")
    re = kpts.get("right_elbow")
    if not (ls and rs and le and re):
        return None
    sw = np.linalg.norm(np.array(ls) - np.array(rs))
    if sw < 0.05:
        return None
    diff = abs(le[1] - re[1])
    return round(float(np.clip(100.0 - (diff / sw) * 100.0, 0, 100)), 1)


def pose_frames_json(pose: pd.DataFrame):
    frames = []
    for _, row in pose.iterrows():
        kpts = {}
        for csv_pfx, js_name in KP_MAP.items():
            X = row.get(f"{csv_pfx}_X")
            Y = row.get(f"{csv_pfx}_Y")
            Z = row.get(f"{csv_pfx}_Z")
            if pd.notna(X) and pd.notna(Y) and pd.notna(Z) and float(Z) > 0:
                kpts[js_name] = [float(X), float(Y), float(Z)]
            else:
                kpts[js_name] = None

        tl = _trunk_lean(kpts)
        gs = _gait_sym(kpts)
        frames.append({
            "t":          float(row["t"]),
            "frame_id":   int(row.get("frame_id", 0)),
            "keypoints":  kpts,
            "trunk_lean": tl,
            "gait_sym":   gs,
        })

    valid_t = sum(1 for f in frames if f["trunk_lean"] is not None)
    valid_s = sum(1 for f in frames if f["gait_sym"]   is not None)
    print(f"[loader] frames={len(frames)} trunk_lean_valid={valid_t} sym_valid={valid_s}")
    return frames


def session_stats(frames: list) -> dict:
    """
    Aggregate stats over entire session for the LLM prompt.
    Returns lean_ratio (% frames leaning > threshold)
             asym_ratio (% frames gait_sym < threshold)
             lean_mean / lean_std
             sym_mean
    """
    lean_vals = [f["trunk_lean"] for f in frames if f["trunk_lean"] is not None]
    sym_vals  = [f["gait_sym"]   for f in frames if f["gait_sym"]   is not None]

    if lean_vals:
        lean_arr   = np.array(lean_vals)
        lean_mean  = round(float(lean_arr.mean()), 1)
        lean_std   = round(float(lean_arr.std()),  1)
        lean_ratio = round(float((lean_arr > LEAN_THRESHOLD).mean() * 100), 1)
    else:
        lean_mean = lean_std = lean_ratio = None

    if sym_vals:
        sym_arr   = np.array(sym_vals)
        sym_mean  = round(float(sym_arr.mean()), 1)
        asym_ratio = round(float((sym_arr < SYM_THRESHOLD).mean() * 100), 1)
    else:
        sym_mean = asym_ratio = None

    return {
        "lean_mean":   lean_mean,
        "lean_std":    lean_std,
        "lean_ratio":  lean_ratio,   # % time trunk > LEAN_THRESHOLD
        "sym_mean":    sym_mean,
        "asym_ratio":  asym_ratio,   # % time gait_sym < SYM_THRESHOLD
    }


def obs_summary(obs: pd.DataFrame) -> dict:
    tl = obs[["t", "min_dist", "left_dist", "center_dist",
               "right_dist", "obstacle_flag", "obstacle_side"]].copy()
    tl = tl.where(pd.notnull(tl), None)
    return {
        "total_frames":    len(obs),
        "obstacle_frames": int(obs["obstacle_flag"].sum()),
        "obstacle_pct":    round(100 * obs["obstacle_flag"].mean(), 1),
        "min_dist_ever":   round(float(obs["min_dist"].min()), 3),
        "mean_dist":       round(float(obs["min_dist"].mean()), 3),
        "side_counts": {
            "left":   int((obs["obstacle_side"] == "left").sum()),
            "center": int((obs["obstacle_side"] == "center").sum()),
            "right":  int((obs["obstacle_side"] == "right").sum()),
        },
        "timeline": tl.to_dict("records"),
    }


def imu_summary(imu: pd.DataFrame) -> dict:
    """
    Speed estimate: integrate ax with drift removal.
    ay ≈ −93 m/s² → gravity on Y-axis (sensor tilted); ax is forward accel.
    """
    dt = imu["t"].diff().fillna(0.05).clip(0.001, 0.5)
    vel = (imu["ax"] * dt).cumsum()
    win = max(10, int(5.0 / dt.mean()))
    speed_series = (vel - vel.rolling(win, center=True, min_periods=1).mean()).abs()

    tl = imu[["t","gx","gy","gz","ax","ay","az"]].iloc[::5].copy()
    return {
        "duration_s":    round(float(imu["t"].max()), 1),
        "total_rows":    len(imu),
        "gz_std":        round(float(imu["gz"].std()), 4),
        "ax_mean":       round(float(imu["ax"].mean()), 4),
        "mean_speed":    round(float(speed_series.mean()), 3),
        "_speed_series": speed_series.tolist(),
        "timeline":      tl.to_dict("records"),
    }