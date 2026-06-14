"""
app_live_3d.py  (FIXED 2025-06)
=================================
Run on the Jetson Orin Nano.

Fix log vs original
--------------------
A. [AXIS FIX]  rtab_odom_cb yaw now uses euler[1] (rotation around Y = horizontal
   turn in optical frame).  Original took euler[2] (roll in optical frame).

B. [NEW]  /rtabmap/cloud_map subscriber → rate-limited WebSocket "cloud_update"
   push to browser (≤ 2 Hz).

C. [NEW]  GET /api/point_cloud  full snapshot for page first-load.

D. [IMU]  imu_cb now correctly reads BOTH linear_acceleration AND
   angular_velocity from each Imu message because realsense_publisher
   now publishes a fully combined message.

E. [CLEANUP]  Compressed image fallback in obs_image_cb so the obstacle
   overlay still works if only the compressed topic is available.

Odometry priority (automatic, no restart needed):
  1. /rtabmap/odom        — when rtabmap_vio.launch.py is running on laptop
  2. IMU EKF + depth VO   — automatic fallback after 2 s RTAB silence

Coordinate system (camera2_color_optical_frame):
  X = rightward    → odom_x
  Y = downward     (not used for 2-D navigation)
  Z = forward      → odom_z
  yaw = rotation around Y (horizontal turn, euler_from_quaternion()[1])

Open web UI:  http://<jetson-ip>:5050/twin
Debug:        GET /api/ekf_state
"""

import threading, datetime, math, json, base64, os, time
import numpy as np
from collections import deque
from flask import Flask, render_template, jsonify, request
from flask_socketio import SocketIO
from nav_msgs.msg import Odometry
import tf_transformations

app = Flask(__name__, template_folder="../templates", static_folder="../static")
sio = SocketIO(app, cors_allowed_origins="*", async_mode="threading")

# ── Shared state ───────────────────────────────────────────────────────────────
_lock  = threading.Lock()
_state = {
    "keypoints":     {},
    "trunk_lean":    None,
    "gait_sym":      None,
    "sym_detail":    {},
    "min_dist":      9.99,
    "obs_flag":      0,
    "obs_side":      "none",
    "obs_grid":      {},
    "obs_image_b64": None,
    "gz":            0.0,
    "ax":            0.0,
    "t":             0.0,
    "ros_ok":        False,
    "odom_x":        0.0,
    "odom_z":        0.0,
    "odom_yaw":      0.0,
    "odom_speed":    0.0,
    "odom_src":      "init",
    "depth_scan":    [],
    # Point cloud from /rtabmap/cloud_map.
    # Each element: {"x": float, "z": float, "i": float 0-1}
    "point_cloud":   [],
}

_lean_hist = deque(maxlen=600)
_sym_hist  = deque(maxlen=600)
_last_auto_llm = 0.0
LEAN_THRESH = 25.0
SYM_THRESH  = 85.0

# =============================================================================
# INITIAL POSITION
# =============================================================================
INITIAL_X   = -2.7
INITIAL_Z   = -0.5
INITIAL_YAW = 0.0

RTAB_OFFSET_X = -2.7
RTAB_OFFSET_Z = -0.5

# =============================================================================
# RTAB-MAP PRIORITY CONTROL
# =============================================================================
_rtabmap_active = False
_rtabmap_last_t = 0.0
RTABMAP_TIMEOUT = 2.0        # seconds of silence before EKF fallback
_rtabmap_lock   = threading.Lock()

# Point cloud push rate-limiting
_last_cloud_emit_t  = 0.0
CLOUD_EMIT_INTERVAL = 0.5    # max 2 Hz push to browser
MAX_CLOUD_POINTS    = 1500   # front-end rendering cap
# ── 陀螺仪辅助 yaw（RTAB-Map 互补滤波器）─────────────────────────────────
_gyro_yaw      = 0.0
_gyro_yaw_t    = None
_gyro_yaw_lock = threading.Lock()

def _is_rtabmap_alive() -> bool:
    with _rtabmap_lock:
        if not _rtabmap_active:
            return False
        return (time.time() - _rtabmap_last_t) < RTABMAP_TIMEOUT


# ── Camera2 intrinsics (used for depth VO / optical flow) ─────────────────────
_CAM2_HFOV_DEG = 70.0
_CAM2_W        = 640

# ── EKF constants ─────────────────────────────────────────────────────────────
_kf_lock = threading.Lock()

_DECAY_TAU  = 1.5
_BIAS_TAU   = 30.0
BIAS_WARMUP_S = 5.0

_STAT_AX_THRESH    = 0.30
_STAT_GZ_THRESH    = 0.05
_STAT_SPEED_THRESH = 0.08
_PITCH_ALPHA       = 0.98

_K_ACC = 2.0
_K_GZ  = 3.0


# =============================================================================
# EXTENDED KALMAN FILTER  (5-state: x, z, yaw, vx, vz)
# =============================================================================
class _EKF:
    def __init__(self):
        self.x = np.array([INITIAL_X, INITIAL_Z, INITIAL_YAW, 0.0, 0.0], dtype=np.float64)
        self.P = np.diag([0.1, 0.1, 0.05, 0.5, 0.5])
        self.Q_base = np.diag([5e-5, 5e-5, 3e-4, 8e-3, 8e-3])
        self.R_base = np.diag([0.008, 0.008])
        self.last_t = None

        self._gyro_bias       = 0.0
        self._bias_warmup_n   = 0
        self._bias_warmup_acc = 0.0
        self._bias_warmed_up  = False
        self._bias_start_t    = None
        self._pitch           = 0.0
        self._pos_at_last_update_start = None

        self.prev_strip   = None
        self.last_depth_t = None
        self.prev_gray    = None
        self.prev_pts     = None
        self.last_flow_t  = None
        self._flow_detect_ctr = 0

    def reset(self):
        with _kf_lock:
            self.x = np.array([INITIAL_X, INITIAL_Z, INITIAL_YAW, 0.0, 0.0], dtype=np.float64)
            self.P = np.diag([0.1, 0.1, 0.05, 0.5, 0.5])
            self.last_t                    = None
            self._gyro_bias                = 0.0
            self._bias_warmup_n            = 0
            self._bias_warmup_acc          = 0.0
            self._bias_warmed_up           = False
            self._bias_start_t             = None
            self._pitch                    = 0.0
            self._pos_at_last_update_start = None
            self.prev_strip                = None
            self.last_depth_t              = None
            self.prev_gray                 = None
            self.prev_pts                  = None
            self.last_flow_t               = None
            self._flow_detect_ctr          = 0

    def predict(self, gz, ax, stamp):
        with _kf_lock:
            if self.last_t is None:
                self.last_t = stamp
                self._bias_start_t = stamp
                return
            dt = float(np.clip(stamp - self.last_t, 0.0, 0.1))
            self.last_t = stamp
            if dt <= 0:
                return

            if self._pos_at_last_update_start is None:
                self._pos_at_last_update_start = (float(self.x[0]), float(self.x[1]))

            yaw = float(self.x[2])
            speed_est = float(math.sqrt(self.x[3]**2 + self.x[4]**2))
            is_stationary = (abs(ax) < _STAT_AX_THRESH and
                             abs(gz) < _STAT_GZ_THRESH and
                             speed_est < _STAT_SPEED_THRESH)

            if not self._bias_warmed_up:
                elapsed = stamp - (self._bias_start_t or stamp)
                if is_stationary:
                    self._bias_warmup_acc += gz
                    self._bias_warmup_n   += 1
                if elapsed >= BIAS_WARMUP_S:
                    if self._bias_warmup_n > 5:
                        self._gyro_bias = self._bias_warmup_acc / self._bias_warmup_n
                    self._bias_warmed_up = True
                    print(f"[ekf] Gyro bias: {self._gyro_bias:.6f} rad/s "
                          f"({self._bias_warmup_n} samples)")
            else:
                if is_stationary:
                    alpha = dt / (_BIAS_TAU + dt)
                    self._gyro_bias += alpha * (gz - self._gyro_bias)

            gz_corrected = gz - self._gyro_bias

            g            = 9.81
            ax_clamped   = float(np.clip(ax / g, -0.95, 0.95))
            pitch_accel  = math.asin(ax_clamped)
            self._pitch  = _PITCH_ALPHA * self._pitch + (1.0 - _PITCH_ALPHA) * pitch_accel
            gravity_fwd  = g * math.sin(self._pitch)
            ax_debiased  = ax - gravity_fwd
            acc_forward  = -ax_debiased
            gyr_yaw      = -gz_corrected

            ax_excess = max(0.0, abs(ax_debiased) - _STAT_AX_THRESH)
            gz_excess = max(0.0, abs(gz_corrected) - _STAT_GZ_THRESH)
            q_scale   = 1.0 + _K_ACC * ax_excess**2 + _K_GZ * gz_excess**2
            Q_now     = self.Q_base * q_scale
            decay     = math.exp(-dt / _DECAY_TAU)

            self.x[0] += self.x[3] * dt
            self.x[1] += self.x[4] * dt
            self.x[2] += gyr_yaw * dt

            dvx        =  math.sin(yaw) * acc_forward * dt
            dvz        = -math.cos(yaw) * acc_forward * dt
            self.x[3]  = self.x[3] * decay + dvx
            self.x[4]  = self.x[4] * decay + dvz

            F = np.eye(5)
            F[0, 3] = dt
            F[1, 4] = dt
            v_fwd = math.sqrt(self.x[3]**2 + self.x[4]**2)
            F[0, 2] =  math.cos(yaw) * v_fwd * dt
            F[1, 2] =  math.sin(yaw) * v_fwd * dt
            self.P  = F @ self.P @ F.T + Q_now * dt

    def zupt(self):
        with _kf_lock:
            H_z   = np.zeros((2, 5))
            H_z[0, 3] = 1.0
            H_z[1, 4] = 1.0
            R_z   = np.diag([1e-4, 1e-4])
            z_obs = np.array([0.0, 0.0])
            innov = z_obs - H_z @ self.x
            S     = H_z @ self.P @ H_z.T + R_z
            try:
                K = self.P @ H_z.T @ np.linalg.inv(S)
            except np.linalg.LinAlgError:
                return
            self.x += K @ innov
            self.P  = (np.eye(5) - K @ H_z) @ self.P

    def update(self, dx_world, dz_world, conf):
        if conf < 0.15:
            with _kf_lock:
                self._pos_at_last_update_start = None
            return
        with _kf_lock:
            if self._pos_at_last_update_start is None:
                return
            x_snap, z_snap = self._pos_at_last_update_start
            self._pos_at_last_update_start = None

            r_scale = max(0.01, (1.0 - conf)) ** 2
            R_now   = self.R_base * r_scale * 5.0
            z_obs   = np.array([dx_world, dz_world])
            z_pred  = np.array([float(self.x[0]) - x_snap, float(self.x[1]) - z_snap])
            innov   = z_obs - z_pred

            H = np.zeros((2, 5))
            H[0, 0] = 1.0
            H[1, 1] = 1.0
            S = H @ self.P @ H.T + R_now
            try:
                S_inv = np.linalg.inv(S)
            except np.linalg.LinAlgError:
                return

            if float(innov @ S_inv @ innov) > 9.0:
                return

            K       = self.P @ H.T @ S_inv
            self.x += K @ innov
            self.P  = (np.eye(5) - K @ H) @ self.P
            self.x[0] = float(np.clip(self.x[0], -10.0, 10.0))
            self.x[1] = float(np.clip(self.x[1], -10.0, 10.0))

    @property
    def pos(self):
        with _kf_lock:
            x     = float(self.x[0])
            z     = float(self.x[1])
            yaw   = float(self.x[2])
            speed = float(math.sqrt(self.x[3]**2 + self.x[4]**2))
        return x, z, yaw, speed

    @property
    def is_stationary(self):
        with _kf_lock:
            return float(math.sqrt(self.x[3]**2 + self.x[4]**2)) < _STAT_SPEED_THRESH

    @property
    def gyro_bias(self):
        with _kf_lock:
            return float(self._gyro_bias)

    @property
    def pitch_deg(self):
        with _kf_lock:
            return float(math.degrees(self._pitch))

    @property
    def bias_warmed_up(self):
        with _kf_lock:
            return bool(self._bias_warmed_up)


_ekf          = _EKF()
_pending      = {"dx_d": 0.0, "dz_d": 0.0, "conf": 0.0}
_pending_lock = threading.Lock()


def _reset_odom_to_initial():
    _ekf.reset()
    with _lock:
        _state["odom_x"]     = INITIAL_X
        _state["odom_z"]     = INITIAL_Z
        _state["odom_yaw"]   = INITIAL_YAW
        _state["odom_speed"] = 0.0
        _state["odom_src"]   = "reset"


_reset_odom_to_initial()

# =============================================================================
# BIOMECHANICS
# =============================================================================
def _compute_trunk(kpts: dict):
    def g(n):
        v = kpts.get(n)
        return v if (v and isinstance(v, dict) and v.get("z", 0) > 0) else None
    ls, rs = g("L_Shoulder"), g("R_Shoulder")
    lh, rh = g("L_Hip"),      g("R_Hip")
    if not (ls and rs and lh and rh):
        return None
    sh  = np.array([(ls["x"]+rs["x"])/2, (ls["y"]+rs["y"])/2, (ls["z"]+rs["z"])/2])
    hp  = np.array([(lh["x"]+rh["x"])/2, (lh["y"]+rh["y"])/2, (lh["z"]+rh["z"])/2])
    vec = sh - hp
    spine_len = float(np.linalg.norm(vec))
    if spine_len < 0.1 or abs(vec[1]) < 0.05:
        return None
    angle_vec   = float(np.degrees(np.arctan2(abs(vec[2]), abs(vec[1]))))
    depth_diff  = hp[2] - sh[2]
    angle_depth = float(np.degrees(np.arcsin(np.clip(depth_diff/spine_len, -1, 1))))
    return round(0.6*angle_vec + 0.4*angle_depth, 1)


def _compute_sym(kpts: dict):
    def g(n):
        v = kpts.get(n)
        return v if (v and isinstance(v, dict) and v.get("z", 0) > 0) else None
    ls, rs = g("L_Shoulder"), g("R_Shoulder")
    le, re = g("L_Elbow"),    g("R_Elbow")
    lw, rw = g("L_Wrist"),    g("R_Wrist")
    if not (ls and rs):
        return None, {}
    sw = math.sqrt((ls["x"]-rs["x"])**2+(ls["y"]-rs["y"])**2+(ls["z"]-rs["z"])**2)
    if sw < 0.05:
        return None, {}
    scores, weights = {}, {}
    if le and re:
        scores["elbow"]  = max(0.0, min(100.0, 100.0-(abs(le["y"]-re["y"])/sw)*100.0))
        weights["elbow"] = 0.45
    if lw and rw:
        scores["wrist"]  = max(0.0, min(100.0, 100.0-(abs(lw["y"]-rw["y"])/sw)*100.0))
        weights["wrist"] = 0.35
    scores["shoulder"]  = max(0.0, min(100.0, 100.0-(abs(ls["y"]-rs["y"])/sw)*60.0))
    weights["shoulder"] = 0.20
    total_w = sum(weights[k] for k in scores)
    overall = sum(scores[k]*weights[k] for k in scores) / total_w
    return round(overall, 1), {k: round(v, 1) for k, v in scores.items()}


def _rolling_ratio(hist, threshold, above=True):
    if not hist:
        return None
    count = sum(1 for v in hist if (v > threshold if above else v < threshold))
    return round(count / len(hist) * 100.0, 1)

# =============================================================================
# OPTICAL FLOW VO
# =============================================================================
FLOW_DETECT_INTERVAL = 10
FLOW_MIN_PTS         = 8
FLOW_MAX_PTS         = 200


def _optical_flow_vo(color_bgr, stamp_sec):
    try:
        import cv2
    except ImportError:
        return None
    try:
        gray   = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2GRAY)
        H_img, W_img = gray.shape

        if _ekf.prev_gray is None or _ekf.last_flow_t is None:
            _ekf.prev_gray   = gray.copy()
            _ekf.last_flow_t = stamp_sec
            _ekf.prev_pts    = None
            _ekf._flow_detect_ctr = 0
            return None

        dt = stamp_sec - _ekf.last_flow_t
        if dt <= 0 or dt > 2.0:
            _ekf.prev_gray   = gray.copy()
            _ekf.last_flow_t = stamp_sec
            _ekf.prev_pts    = None
            return None

        need_detect = (
            _ekf.prev_pts is None or
            len(_ekf.prev_pts) < FLOW_MIN_PTS or
            _ekf._flow_detect_ctr >= FLOW_DETECT_INTERVAL
        )
        if need_detect:
            pts = cv2.goodFeaturesToTrack(
                _ekf.prev_gray, maxCorners=FLOW_MAX_PTS,
                qualityLevel=0.01, minDistance=10, blockSize=7,
            )
            _ekf.prev_pts         = pts
            _ekf._flow_detect_ctr = 0
            if pts is None or len(pts) < FLOW_MIN_PTS:
                _ekf.prev_gray   = gray.copy()
                _ekf.last_flow_t = stamp_sec
                return None

        next_pts, status, _ = cv2.calcOpticalFlowPyrLK(
            _ekf.prev_gray, gray, _ekf.prev_pts, None,
            winSize=(21, 21), maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
        )
        _ekf._flow_detect_ctr += 1

        if next_pts is None or status is None:
            _ekf.prev_gray   = gray.copy()
            _ekf.last_flow_t = stamp_sec
            _ekf.prev_pts    = None
            return None

        good_prev = _ekf.prev_pts[status.ravel() == 1]
        good_next = next_pts      [status.ravel() == 1]

        if len(good_prev) < FLOW_MIN_PTS:
            _ekf.prev_gray   = gray.copy()
            _ekf.last_flow_t = stamp_sec
            _ekf.prev_pts    = good_next.reshape(-1, 1, 2) if len(good_next) > 0 else None
            return None

        inlier_ratio = 1.0
        if len(good_prev) >= 4:
            _, mask = cv2.findHomography(good_prev, good_next, cv2.RANSAC, 3.0)
            if mask is not None:
                inlier_mask  = mask.ravel() == 1
                inlier_ratio = float(inlier_mask.sum()) / len(good_prev)
                good_prev    = good_prev[inlier_mask]
                good_next    = good_next[inlier_mask]

        if len(good_prev) < FLOW_MIN_PTS or inlier_ratio < 0.25:
            _ekf.prev_gray   = gray.copy()
            _ekf.last_flow_t = stamp_sec
            _ekf.prev_pts    = None
            return None

        flow_vecs  = (good_next - good_prev).reshape(-1, 2)
        shift_x_px = float(np.median(flow_vecs[:, 0]))

        avg_depth = 1.5
        if _ekf.prev_strip is not None:
            sv = _ekf.prev_strip[_ekf.prev_strip > 0]
            if len(sv) > 10:
                avg_depth = float(np.median(sv))
        avg_depth = float(np.clip(avg_depth, 0.3, 5.0))

        half_w_m = avg_depth * math.tan(math.radians(_CAM2_HFOV_DEG / 2))
        px_to_m  = half_w_m / (W_img / 2)
        dx_cam   = float(np.clip(-shift_x_px * px_to_m, -0.04, 0.04))

        _ekf.prev_gray   = gray.copy()
        _ekf.last_flow_t = stamp_sec
        _ekf.prev_pts    = good_next.reshape(-1, 1, 2)
        return dx_cam, inlier_ratio

    except Exception as e:
        print(f"[odom] optical flow error: {e}")
        return None


def _process_depth_odom(depth_raw, stamp_sec):
    global _CAM2_W
    try:
        from scipy.signal import correlate
    except ImportError:
        return 0.0, 0.0, 0.0, 0.0
    try:
        H, W = depth_raw.shape
        _CAM2_W = W

        depth = (depth_raw.astype(np.float32) / 1000.0
                 if depth_raw.dtype == np.uint16
                 else depth_raw.astype(np.float32))
        valid_mask = (depth > 0.15) & (depth < 6.0) & np.isfinite(depth)
        depth      = np.where(valid_mask, depth, 0.0)

        r0, r1       = int(H*0.35), int(H*0.65)
        strip        = depth[r0:r1, :]
        valid_strip  = valid_mask[r0:r1, :]
        valid_ratio  = valid_strip.mean()
        if valid_ratio < 0.25:
            return 0.0, 0.0, 0.0, 0.0

        if _ekf.prev_strip is None or _ekf.last_depth_t is None:
            _ekf.prev_strip   = strip.copy()
            _ekf.last_depth_t = stamp_sec
            return 0.0, 0.0, 0.0, 0.0

        prev = _ekf.prev_strip
        dt   = stamp_sec - _ekf.last_depth_t
        if dt <= 0 or dt > 2.0:
            _ekf.prev_strip   = strip.copy()
            _ekf.last_depth_t = stamp_sec
            return 0.0, 0.0, 0.0, 0.0

        c0, c1       = W//3, 2*W//3
        cur_vals     = strip[:, c0:c1][strip[:, c0:c1] > 0]
        prev_vals    = prev [:, c0:c1][prev [:, c0:c1] > 0]
        dz_cam       = 0.0
        if len(cur_vals) > 10 and len(prev_vals) > 10:
            dz_cam = -float(np.clip(float(np.median(prev_vals)) - float(np.median(cur_vals)),
                                    -0.04, 0.04))

        col_depths_cur  = np.zeros(W, dtype=np.float32)
        col_depths_prev = np.zeros(W, dtype=np.float32)
        for col in range(W):
            cc = strip[:, col];  cc = cc[cc > 0]
            pc = prev [:, col];  pc = pc[pc > 0]
            if len(cc) > 2:  col_depths_cur[col]  = float(np.median(cc))
            if len(pc) > 2:  col_depths_prev[col] = float(np.median(pc))

        both_valid = (col_depths_cur > 0) & (col_depths_prev > 0)
        dx_cam     = 0.0
        if both_valid.sum() > W // 4:
            gc = np.abs(np.gradient(col_depths_cur  * both_valid.astype(np.float32)))
            gp = np.abs(np.gradient(col_depths_prev * both_valid.astype(np.float32)))
            gc[~both_valid] = 0.0
            gp[~both_valid] = 0.0
            if both_valid.any():
                gc -= gc[both_valid].mean()
                gp -= gp[both_valid].mean()

            corr     = correlate(gc, gp, mode='full')
            peak_idx = int(np.argmax(corr))
            shift_px = peak_idx - (len(corr) // 2)
            top10    = np.sort(corr)[-10:]
            sharp    = float(corr[peak_idx] / (top10.mean() + 1e-6))
            lat_conf = min(1.0, max(0.0, (sharp - 2.0) / 4.0))

            avg_d    = float(np.median(col_depths_cur[both_valid]))
            half_w_m = avg_d * math.tan(math.radians(_CAM2_HFOV_DEG / 2))
            px_to_m  = half_w_m / (W / 2)
            dx_cam   = float(np.clip(shift_px * px_to_m, -0.04, 0.04)) * lat_conf

        conf = float(np.clip(valid_ratio * min(1.0, abs(dz_cam) / 0.003 + 0.55), 0.0, 1.0))

        with _kf_lock:
            yaw = float(_ekf.x[2])
        cos_y    =  math.cos(yaw)
        sin_y    =  math.sin(yaw)
        dx_world =  cos_y * dx_cam - sin_y * dz_cam
        dz_world =  sin_y * dx_cam + cos_y * dz_cam

        _ekf.prev_strip   = strip.copy()
        _ekf.last_depth_t = stamp_sec
        return dx_world, dz_world, conf, dz_cam

    except Exception as e:
        print(f"[odom] depth VO error: {e}")
        return 0.0, 0.0, 0.0, 0.0


def _fused_vo(color_bgr, depth_raw, stamp_sec):
    dx_world_d, dz_world_d, conf_d, dz_cam_raw = _process_depth_odom(depth_raw, stamp_sec)

    if color_bgr is None:
        return dx_world_d, dz_world_d, conf_d

    flow_result = _optical_flow_vo(color_bgr, stamp_sec)
    if flow_result is None:
        return dx_world_d, dz_world_d, conf_d

    dx_cam_flow, inlier_ratio = flow_result
    with _kf_lock:
        yaw = float(_ekf.x[2])
    cos_y     =  math.cos(yaw)
    sin_y     =  math.sin(yaw)
    dx_world_f =  cos_y * dx_cam_flow - sin_y * dz_cam_raw
    dz_world_f =  sin_y * dx_cam_flow + cos_y * dz_cam_raw
    conf_final = float(math.sqrt(conf_d * inlier_ratio))
    return dx_world_f, dz_world_f, conf_final


# =============================================================================
# RTAB-MAP ODOMETRY CALLBACK
# [AXIS FIX]  yaw = euler[1] (rotation around Y = horizontal turn in optical frame)
#             Original used euler[2] which is roll in optical frame convention.
# =============================================================================
# def rtab_odom_cb(msg: Odometry):
#     global _rtabmap_active, _rtabmap_last_t

#     pos  = msg.pose.pose.position
#     ori  = msg.pose.pose.orientation
#     q    = [ori.x, ori.y, ori.z, ori.w]
#     euler = tf_transformations.euler_from_quaternion(q)

#     # camera2_color_optical_frame: X=right, Y=down, Z=forward
#     # Rotation around Y (down axis) = horizontal yaw — matches EKF convention
#     # euler_from_quaternion returns (roll, pitch, yaw) in RPY:
#     #   [0]=roll(around X)  [1]=pitch(around Y)  [2]=yaw(around Z)
#     # In optical frame, "around Y" IS the horizontal turn we care about.
#     yaw = euler[1]   # [AXIS FIX]  was euler[2] (which is the roll/tilt axis here)

#     speed_vec = msg.twist.twist.linear
#     speed     = math.sqrt(speed_vec.x**2 + speed_vec.z**2)

#     with _rtabmap_lock:
#         if not _rtabmap_active:
#             print("[odom] RTAB-Map detected — switching from EKF to RTAB-Map")
#         _rtabmap_active = True
#         _rtabmap_last_t = time.time()

#     with _lock:
#         _state["odom_x"]     = round(pos.x + RTAB_OFFSET_X, 3)
#         _state["odom_z"]     = round(-pos.z + RTAB_OFFSET_Z, 3)
#         _state["odom_yaw"]   = round(-yaw, 4)
#         _state["odom_speed"] = round(speed, 2)
#         _state["odom_src"]   = "rtabmap-vio"
def rtab_odom_cb(msg: Odometry):
    global _rtabmap_active, _rtabmap_last_t, _gyro_yaw

    pos   = msg.pose.pose.position
    ori   = msg.pose.pose.orientation
    q     = [ori.x, ori.y, ori.z, ori.w]
    euler = tf_transformations.euler_from_quaternion(q)

    rtab_raw_yaw = -euler[1]        # 我们已修正的符号约定

    # ── 互补滤波器：陀螺仪快，RTAB 修正慢漂 ─────────────────────────────
    with _gyro_yaw_lock:
        diff = math.atan2(
            math.sin(rtab_raw_yaw - _gyro_yaw),
            math.cos(rtab_raw_yaw - _gyro_yaw)
        )
        if abs(diff) > math.radians(20):   # 初次同步或偏差 > 20°：强制对齐
            _gyro_yaw = rtab_raw_yaw
        else:
            _gyro_yaw += 0.15 * diff       # 缓慢修正：约 7 帧收敛
        yaw = _gyro_yaw
    # ──────────────────────────────────────────────────────────────────────

    speed_vec = msg.twist.twist.linear
    speed     = math.sqrt(speed_vec.x**2 + speed_vec.z**2)

    with _rtabmap_lock:
        if not _rtabmap_active:
            print("[odom] RTAB-Map detected — switching from EKF to RTAB-Map")
        _rtabmap_active = True
        _rtabmap_last_t = time.time()

    with _lock:
        _state["odom_x"]     = round( pos.x + RTAB_OFFSET_X, 3)
        _state["odom_z"]     = round(-pos.z + RTAB_OFFSET_Z, 3)
        _state["odom_yaw"]   = round(yaw, 4)      # ← 用陀螺仪辅助的 yaw
        _state["odom_speed"] = round(speed, 2)
        _state["odom_src"]   = "rtabmap-vio"

# =============================================================================
# RTAB-MAP POINT CLOUD CALLBACK
# Subscribes to /rtabmap/cloud_map (PointCloud2), rate-limits to 2 Hz,
# projects to x/z plane and pushes to browser via SocketIO "cloud_update".
# =============================================================================
def rtab_cloud_cb(msg):
    global _last_cloud_emit_t
    now = time.time()
    if (now - _last_cloud_emit_t) < CLOUD_EMIT_INTERVAL:
        return

    try:
        import struct
        fields     = {f.name: f for f in msg.fields}
        if 'x' not in fields or 'z' not in fields:
            return

        point_step = msg.point_step
        data       = bytes(msg.data)
        n_points   = msg.width * msg.height

        x_off = fields['x'].offset
        z_off = fields['z'].offset
        y_off = fields['y'].offset if 'y' in fields else None

        pts  = []
        step = max(1, n_points // MAX_CLOUD_POINTS)

        for i in range(0, n_points, step):
            base = i * point_step
            if base + z_off + 4 > len(data):
                break
            px = struct.unpack_from('<f', data, base + x_off)[0]
            pz = struct.unpack_from('<f', data, base + z_off)[0]
            py = struct.unpack_from('<f', data, base + y_off)[0] if y_off else 0.0
            if not (math.isfinite(px) and math.isfinite(pz)):
                continue
            # Map y (camera down) to intensity: ceiling→warm, floor→cool
            intensity = round(float(np.clip((-py + 1.0) / 2.0, 0.0, 1.0)), 2)
            pts.append({
                "x": round(px + RTAB_OFFSET_X, 3),
                "z": round(-pz + RTAB_OFFSET_Z, 3),
                "i": intensity,
            })

        if not pts:
            return

        with _lock:
            _state["point_cloud"] = pts

        _last_cloud_emit_t = now
        sio.emit("cloud_update", {"points": pts, "count": len(pts)})

    except Exception as e:
        print(f"[cloud] parse error: {e}")


# =============================================================================
# ROS 2 THREAD
# =============================================================================
def ros2_thread():
    try:
        import rclpy
        from rclpy.node import Node as RosNode
        from std_msgs.msg import String
        from sensor_msgs.msg import Imu, PointCloud2
        from sensor_msgs.msg import Image as RosImage
        from sensor_msgs.msg import CompressedImage as RosCompressedImage
        from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
    except ImportError as e:
        print(f"[ros2] rclpy not found: {e}  → running in DEMO mode")
        _demo_mode()
        return

    sensor_qos = QoSProfile(
        reliability=ReliabilityPolicy.BEST_EFFORT,
        history=HistoryPolicy.KEEP_LAST,
        depth=1,
    )
    map_qos = QoSProfile(
        reliability=ReliabilityPolicy.RELIABLE,
        history=HistoryPolicy.KEEP_LAST,
        depth=1,
    )

    rclpy.init()
    node = RosNode("digital_twin_3d")

    _latest_color = {"img": None, "lock": threading.Lock()}

    # ── IMU callback ────────────────────────────────────────────────────────────
    def imu_cb(msg):
        """
        Camera1 IMU.  realsense_publisher now sends a combined message so both
        linear_acceleration AND angular_velocity are always populated.

        Camera1 optical frame (person-facing, rotated 180° around Y vs camera2):
          linear_acceleration.z  = forward axis of camera1 = backward of device
          angular_velocity.y     = yaw rate around down axis
        Sign conventions are handled by the EKF predict() method.
        """
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        lax = msg.linear_acceleration.x
        lay = msg.linear_acceleration.y
        laz = msg.linear_acceleration.z
        ax = laz
        gz = msg.angular_velocity.y
        _ekf.predict(gz, ax, stamp)

        a_mag = math.sqrt(lax**2 + lay**2 + laz**2)
        speed_est = float(math.sqrt(_ekf.x[3]**2 + _ekf.x[4]**2))
        is_stationary = (abs(a_mag - 9.81) < 0.5 and
                         abs(gz) < _STAT_GZ_THRESH and
                         speed_est < _STAT_SPEED_THRESH)
        # stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        # ax    = msg.linear_acceleration.z   # device backward → EKF negates for forward
        # gz    = msg.angular_velocity.y      # yaw rate

        # _ekf.predict(gz, ax, stamp)

        # speed_est     = float(math.sqrt(_ekf.x[3]**2 + _ekf.x[4]**2))
        # is_stationary = (abs(ax) < _STAT_AX_THRESH and
        #                  abs(gz) < _STAT_GZ_THRESH and
        #                  speed_est < _STAT_SPEED_THRESH)
        if is_stationary:
            _ekf.zupt()

        with _pending_lock:
            dx_d = _pending["dx_d"];  _pending["dx_d"] = 0.0
            dz_d = _pending["dz_d"];  _pending["dz_d"] = 0.0
            conf = _pending["conf"];  _pending["conf"]  = 0.0

        if conf > 0.15:
            _ekf.update(dx_d, dz_d, conf)

        rtab_alive = _is_rtabmap_alive()

        if not rtab_alive:
            with _rtabmap_lock:
                was_active = _rtabmap_active
            if was_active:
                with _rtabmap_lock:
                    pass  # flag cleared below after the check
                print("[odom] RTAB-Map silent → falling back to IMU EKF")

            # Determine odom_src label
            src = "imu"
            if conf >= 0.6:
                src = "depth+flow"
            elif conf >= 0.2:
                src = "fused-flow"
            if is_stationary and speed_est < 0.03:
                src = "static"
            if not _ekf.bias_warmed_up:
                src = "warmup-" + src

            x, z, yaw, speed = _ekf.pos
            with _lock:
                _state["odom_x"]     = round(x, 3)
                _state["odom_z"]     = round(z, 3)
                _state["odom_yaw"]   = round(yaw, 4)
                _state["odom_speed"] = round(speed, 2)
                _state["odom_src"]   = src
        else:
            # RTAB-Map is primary — update flag so fallback detection works
            with _rtabmap_lock:
                pass  # _rtabmap_active stays True until timeout

        with _lock:
            _state["gz"]     = round(gz, 4)
            _state["ax"]     = round(ax, 4)
            _state["ros_ok"] = True

        # ── 陀螺仪 yaw 积分（为 RTAB-Map 路径提供转向辅助）────────────────────
        global _gyro_yaw, _gyro_yaw_t
        with _gyro_yaw_lock:
            if _gyro_yaw_t is not None:
                dt_g = stamp - _gyro_yaw_t
                if 0 < dt_g < 0.1:
                    gz_c = gz - _ekf.gyro_bias         # 复用 EKF 已估计的零偏
                    # 符号约定与 RTAB 路径一致：
                    # camera1 Y 向下，右手定则，左转 gz < 0
                    # odom_yaw = -euler[1]，左转 odom_yaw 减小 → 积分用 +gz
                    _gyro_yaw += gz_c * dt_g
            _gyro_yaw_t = stamp

        _emit_metrics()

    # ── Skeleton ─────────────────────────────────────────────────────────────
    def skel_cb(msg):
        try:
            data  = json.loads(msg.data)
            kpts  = data.get("keypoints", {})
            trunk = _compute_trunk(kpts)
            sym, sym_detail = _compute_sym(kpts)
            with _lock:
                _state["keypoints"]  = kpts
                _state["trunk_lean"] = trunk
                _state["gait_sym"]   = sym
                _state["sym_detail"] = sym_detail
                _state["t"]          = data.get("stamp", 0.0)
                _state["ros_ok"]     = True
            if trunk is not None: _lean_hist.append(trunk)
            if sym   is not None: _sym_hist.append(sym)
        except Exception as e:
            node.get_logger().warning(f"skel_cb: {e}")

    # ── Obstacle info ────────────────────────────────────────────────────────
    def obs_cb(msg):
        try:
            data = json.loads(msg.data)
            with _lock:
                _state["min_dist"] = data.get("min_dist",      9.99)
                _state["obs_flag"] = data.get("obstacle_flag", 0)
                _state["obs_side"] = data.get("obstacle_side", "none")
                _state["obs_grid"] = {
                    "left":   round(data.get("left_dist",   9.99), 2),
                    "center": round(data.get("center_dist", 9.99), 2),
                    "right":  round(data.get("right_dist",  9.99), 2),
                }
                _state["ros_ok"] = True
            with _lock:
                obs_snap = {k: _state[k] for k in
                            ("min_dist","obs_flag","obs_side","obs_grid")}
            sio.emit("obs_update", obs_snap)

            global _last_auto_llm
            md  = data.get("min_dist", 9.99)
            now = datetime.datetime.now().timestamp()
            if md < 0.5 and (now - _last_auto_llm) > 30:
                _last_auto_llm = now
                side = data.get("obstacle_side", "?")
                sio.start_background_task(
                    _run_llm_bg, _build_snap(),
                    event=f"ALERT: Obstacle {md:.2f}m on {side}",
                    use_vision=True,
                )
        except Exception as e:
            node.get_logger().warning(f"obs_cb: {e}")

    # ── Depth VO ─────────────────────────────────────────────────────────────
    def depth_odom_cb(msg):
        try:
            from cv_bridge import CvBridge
            bridge    = CvBridge()
            depth_raw = bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough")
            stamp     = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            H, W      = depth_raw.shape

            with _latest_color["lock"]:
                color_bgr = _latest_color["img"]

            dx_d, dz_d, conf = _fused_vo(color_bgr, depth_raw, stamp)
            with _pending_lock:
                _pending["dx_d"] += dx_d
                _pending["dz_d"] += dz_d
                _pending["conf"]  = max(_pending["conf"], conf)

            d_m     = (depth_raw.astype(np.float32) / 1000.0
                       if depth_raw.dtype == np.uint16
                       else depth_raw.astype(np.float32))
            mid_row = d_m[H//2, :]
            step    = max(1, W // 40)
            sampled = mid_row[::step][:40].tolist()
            sampled = [round(float(v), 2) if (0.1 < v < 6.0) else 0.0 for v in sampled]
            with _lock:
                _state["depth_scan"] = sampled

        except Exception as e:
            node.get_logger().warning(f"depth_odom_cb: {e}")

    # ── Camera2 colour (obstacle overlay + optical flow) ─────────────────────
    def obs_image_cb(msg):
        """
        Accepts either sensor_msgs/Image (raw) or sensor_msgs/CompressedImage.
        Falls back gracefully if compressed-only is available.
        """
        try:
            import cv2
            from cv_bridge import CvBridge
            bridge = CvBridge()

            if hasattr(msg, 'format'):
                # CompressedImage
                np_arr = np.frombuffer(msg.data, np.uint8)
                cv_img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
            else:
                cv_img = bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")

            if cv_img is None:
                return

            with _latest_color["lock"]:
                _latest_color["img"] = cv_img.copy()

            h, w = cv_img.shape[:2]
            if max(h, w) > 480:
                scale  = 480 / max(h, w)
                cv_img = cv2.resize(cv_img, (int(w*scale), int(h*scale)))
            _, buf = cv2.imencode(".jpg", cv_img, [cv2.IMWRITE_JPEG_QUALITY, 70])
            b64    = base64.b64encode(buf.tobytes()).decode("utf-8")
            with _lock:
                _state["obs_image_b64"] = b64

        except Exception as e:
            node.get_logger().warning(f"obs_image_cb: {e}")

    # ── Subscribe  (RTAB first for priority logging) ─────────────────────────
    node.create_subscription(Odometry,     '/rtabmap/odom',                 rtab_odom_cb,  sensor_qos)
    node.get_logger().info("Subscribed /rtabmap/odom  (priority over EKF)")

    node.create_subscription(PointCloud2,  '/rtabmap/cloud_map',            rtab_cloud_cb, map_qos)
    node.get_logger().info("Subscribed /rtabmap/cloud_map  (2 Hz rate-limited)")

    node.create_subscription(Imu,          "/camera1/imu",                  imu_cb,        sensor_qos)
    node.create_subscription(String,       "/skeleton3d",                   skel_cb,       sensor_qos)
    node.create_subscription(String,       "/obstacle_info",                obs_cb,        sensor_qos)
    node.create_subscription(RosImage,     "/camera2/depth/image_rect_raw", depth_odom_cb, sensor_qos)

    # Try raw colour first, fall back to compressed (handles WiFi-only setups)
    try:
        node.create_subscription(RosImage, "/camera2/color/image_raw",      obs_image_cb,  sensor_qos)
        node.get_logger().info("Colour raw topic subscribed (optical flow + LLM vision)")
    except Exception:
        node.create_subscription(RosCompressedImage,
                                 "/camera2/color/image_raw/compressed",
                                 obs_image_cb, sensor_qos)
        node.get_logger().info("Colour compressed topic subscribed (fallback)")

    node.get_logger().info("Digital Twin 3D ready")
    node.get_logger().info(f"EKF init:        x={INITIAL_X}  z={INITIAL_Z}  yaw={INITIAL_YAW}")
    node.get_logger().info(f"RTAB offset:     x={RTAB_OFFSET_X}  z={RTAB_OFFSET_Z}")
    node.get_logger().info(f"RTAB timeout:    {RTABMAP_TIMEOUT} s")
    rclpy.spin(node)


# =============================================================================
# DEMO MODE  (no ROS)
# =============================================================================
def _demo_mode():
    import math as m
    print("[demo] Simulating figure-8 walk at 10 Hz ...")
    t = 0.0
    _ekf.last_t          = time.time()
    _ekf._bias_warmed_up = True

    # Static ring of demo cloud points
    demo_cloud = [
        {
            "x": round(2.0 * m.cos(i/200.0*2*m.pi) + RTAB_OFFSET_X, 2),
            "z": round(2.0 * m.sin(i/200.0*2*m.pi) + RTAB_OFFSET_Z, 2),
            "i": round((m.sin(i/200.0*2*m.pi) + 1) / 2, 2),
        }
        for i in range(200)
    ]
    with _lock:
        _state["point_cloud"] = demo_cloud

    while True:
        time.sleep(0.1)
        t += 0.1
        stamp = time.time()
        gz_sim, ax_sim = 0.20, -0.05
        _ekf.predict(-gz_sim, -ax_sim, stamp)
        if abs(m.sin(t * 0.5)) < 0.1:
            _ekf.zupt()
        yaw_now = float(_ekf.x[2])
        dz_cam  = 0.05
        _ekf.update(m.cos(yaw_now)*dz_cam, -m.sin(yaw_now)*dz_cam, conf=0.6)

        x, z, yaw, spd = _ekf.pos
        scan = [round(1.5 + 0.3*m.sin(t*2 + i*0.3), 2) for i in range(40)]
        with _lock:
            _state["trunk_lean"]  = round(10 + 8*m.sin(t*0.3), 1)
            _state["gait_sym"]    = round(88 + 6*m.sin(t*0.5), 1)
            _state["sym_detail"]  = {"elbow": 90.0, "wrist": 85.0, "shoulder": 91.0}
            _state["min_dist"]    = round(1.2 + 0.6*m.sin(t*0.2), 2)
            _state["obs_flag"]    = 1 if _state["min_dist"] < 0.8 else 0
            _state["obs_side"]    = "center"
            _state["obs_grid"]    = {"left": 1.5, "center": _state["min_dist"], "right": 1.8}
            _state["gz"]          = round(gz_sim, 4)
            _state["ax"]          = round(ax_sim, 4)
            _state["ros_ok"]      = True
            _state["odom_x"]      = round(x, 3)
            _state["odom_z"]      = round(z, 3)
            _state["odom_yaw"]    = round(yaw, 4)
            _state["odom_speed"]  = round(spd, 2)
            _state["odom_src"]    = "demo-ekf"
            _state["depth_scan"]  = scan
            _state["keypoints"]   = {
                "L_Shoulder": {"x": -0.2, "y": -0.5+0.02*m.sin(t),   "z": 1.1,  "conf": 0.9},
                "R_Shoulder": {"x":  0.2, "y": -0.5+0.02*m.sin(t),   "z": 1.1,  "conf": 0.9},
                "L_Elbow":    {"x": -0.3, "y": -0.3+0.05*m.sin(t*2), "z": 1.05, "conf": 0.8},
                "R_Elbow":    {"x":  0.3, "y": -0.3+0.05*m.cos(t*2), "z": 1.05, "conf": 0.8},
                "L_Wrist":    {"x": -0.35,"y": -0.1+0.06*m.sin(t*2), "z": 1.0,  "conf": 0.7},
                "R_Wrist":    {"x":  0.35,"y": -0.1+0.06*m.cos(t*2), "z": 1.0,  "conf": 0.7},
                "L_Hip":      {"x": -0.12,"y":  0.1,                  "z": 1.15, "conf": 0.8},
                "R_Hip":      {"x":  0.12,"y":  0.1,                  "z": 1.15, "conf": 0.8},
            }
        v = _state["trunk_lean"]
        s = _state["gait_sym"]
        if v: _lean_hist.append(v)
        if s: _sym_hist.append(s)
        _emit_metrics()


# =============================================================================
# SNAPSHOT & EMIT
# =============================================================================
KP_REMAP = {
    "L_Shoulder": "left_shoulder",  "R_Shoulder": "right_shoulder",
    "L_Elbow":    "left_elbow",     "R_Elbow":    "right_elbow",
    "L_Wrist":    "left_wrist",     "R_Wrist":    "right_wrist",
    "L_Hip":      "left_hip",       "R_Hip":      "right_hip",
}


def _remap_kpts(raw: dict) -> dict:
    out = {}
    for rn, jn in KP_REMAP.items():
        v = raw.get(rn)
        out[jn] = [v["x"], v["y"], v["z"]] if (v and isinstance(v, dict) and v.get("z", 0) > 0) else None
    return out


def _build_snap() -> dict:
    with _lock:
        snap = dict(_state)
    snap["lean_ratio"]     = _rolling_ratio(_lean_hist, LEAN_THRESH, above=True)
    snap["asym_ratio"]     = _rolling_ratio(_sym_hist,  SYM_THRESH,  above=False)
    snap["keypoints"]      = _remap_kpts(snap.pop("keypoints", {}))
    snap["rtabmap_active"] = _is_rtabmap_alive()
    snap.pop("obs_image_b64", None)
    snap.pop("point_cloud",   None)   # sent separately via cloud_update
    return snap


def _emit_metrics():
    sio.emit("metrics_update", _build_snap())


# =============================================================================
# LLM
# =============================================================================
def _build_obs_imu_dicts(snap):
    obs_sum = {
        "obstacle_frames": 0, "obstacle_pct": 0,
        "min_dist_ever":   snap.get("min_dist", 9.99),
        "mean_dist":       snap.get("min_dist", 9.99),
        "side_counts":     {"left": 0, "center": 0, "right": 0},
        "obs_grid":        snap.get("obs_grid", {}),
        "obs_side":        snap.get("obs_side", "none"),
    }
    imu_sum = {
        "duration_s": round(snap.get("t", 0), 1),
        "gz_std":     abs(snap.get("gz", 0)),
        "ax_mean":    snap.get("ax", 0),
        "odom_x":     snap.get("odom_x", 0),
        "odom_z":     snap.get("odom_z", 0),
        "odom_src":   snap.get("odom_src", "?"),
    }
    return obs_sum, imu_sum


def _run_llm_bg(snap, event=None, use_vision=False):
    from llm_client_live import ask_llm, build_analysis_prompt
    obs_sum, imu_sum = _build_obs_imu_dicts(snap)
    obs_image_b64 = None
    if use_vision:
        with _lock:
            obs_image_b64 = _state.get("obs_image_b64")
    prompt = build_analysis_prompt(
        obs_sum, imu_sum,
        trunk_lean  = snap.get("trunk_lean"),
        gait_sym    = snap.get("gait_sym"),
        sym_detail  = snap.get("sym_detail", {}),
        lean_ratio  = snap.get("lean_ratio"),
        asym_ratio  = snap.get("asym_ratio"),
        event       = event,
    )
    result = ask_llm(prompt, obs_image_b64=obs_image_b64,
                     task="scene" if use_vision else "clinical")
    sio.emit("llm_result", {
        "analysis":   result,
        "timestamp":  datetime.datetime.now().strftime("%H:%M:%S"),
        "had_vision": obs_image_b64 is not None,
        "task":       "scene" if use_vision else "clinical",
    })


# =============================================================================
# FLASK ROUTES
# =============================================================================
@app.route("/")
def index():
    return render_template("index_live2.html")

@app.route("/twin")
def twin3d():
    return render_template("twin3d.html")

@app.route("/api/status")
def api_status():
    with _lock:
        return jsonify({
            "ros_ok":         _state["ros_ok"],
            "mode":           "live",
            "rtabmap_active": _is_rtabmap_alive(),
            "odom_src":       _state["odom_src"],
        })

@app.route("/api/twin_state")
def api_twin_state():
    return jsonify(_build_snap())

@app.route("/api/obs_image")
def api_obs_image():
    with _lock:
        b64 = _state.get("obs_image_b64")
    if not b64:
        return jsonify({"error": "No image available"}), 404
    return jsonify({"image_b64": b64})

@app.route("/api/llm_analysis", methods=["POST"])
def api_llm():
    body       = request.get_json(silent=True) or {}
    snap       = _build_snap()
    use_vision = body.get("use_vision", False)
    event      = body.get("event") or ("ALERT: manual scene analysis" if use_vision else None)
    sio.start_background_task(_run_llm_bg, snap, event=event, use_vision=use_vision)
    return jsonify({"status": "queued"})

@app.route("/api/reset_odom", methods=["POST"])
def api_reset_odom():
    _reset_odom_to_initial()
    return jsonify({"status": "ok", "x": INITIAL_X, "z": INITIAL_Z, "yaw": INITIAL_YAW})

@app.route("/api/ekf_state")
def api_ekf_state():
    with _kf_lock:
        x = _ekf.x.tolist()
        p = np.diag(_ekf.P).tolist()
    return jsonify({
        "x":              round(x[0], 3),
        "z":              round(x[1], 3),
        "yaw":            round(x[2], 4),
        "vx":             round(x[3], 3),
        "vz":             round(x[4], 3),
        "P_diag":         [round(v, 6) for v in p],
        "gyro_bias":      round(_ekf.gyro_bias, 6),
        "pitch_deg":      round(_ekf.pitch_deg, 2),
        "bias_warmed_up": _ekf.bias_warmed_up,
        "rtabmap_active": _is_rtabmap_alive(),
    })

@app.route("/api/point_cloud")
def api_point_cloud():
    """Full point cloud snapshot — call once on page load, then listen to cloud_update."""
    with _lock:
        pts = list(_state.get("point_cloud", []))
    return jsonify({"points": pts, "count": len(pts)})


# =============================================================================
# MAIN
# =============================================================================
if __name__ == "__main__":
    print("=== Digital Twin 3D — Jetson Orin Nano ===")
    print(f"EKF init:          x={INITIAL_X}  z={INITIAL_Z}  yaw={INITIAL_YAW} rad")
    print(f"RTAB-Map offset:   x={RTAB_OFFSET_X}  z={RTAB_OFFSET_Z}")
    print(f"RTAB fallback:     {RTABMAP_TIMEOUT} s silence → EKF")
    print()
    print("Odometry source priority:")
    print("  1. /rtabmap/odom  (when rtabmap_vio.launch.py runs on laptop)")
    print("  2. IMU EKF + depth VO  (automatic fallback)")
    print()
    print("Point cloud:  /rtabmap/cloud_map → cloud_update (≤2 Hz)")
    print("              GET /api/point_cloud  (full snapshot)")
    print()
    print("Open:   http://<jetson-ip>:5050/twin")
    print("Debug:  GET /api/ekf_state")
    threading.Thread(target=ros2_thread, daemon=True).start()
    sio.run(app, host="0.0.0.0", port=5050, debug=False)

    
# import threading, datetime, math, json, base64, os, time
# import numpy as np
# from collections import deque
# from flask import Flask, render_template, jsonify, request
# from flask_socketio import SocketIO
# from nav_msgs.msg import Odometry
# import tf_transformations

# app = Flask(__name__, template_folder="../templates", static_folder="../static")
# sio = SocketIO(app, cors_allowed_origins="*", async_mode="threading")

# # ── Shared state ───────────────────────────────────────────────────────────────
# _lock  = threading.Lock()
# _state = {
#     "keypoints":     {},
#     "trunk_lean":    None,
#     "gait_sym":      None,
#     "sym_detail":    {},
#     "min_dist":      9.99,
#     "obs_flag":      0,
#     "obs_side":      "none",
#     "obs_grid":      {},
#     "obs_image_b64": None,
#     "gz":            0.0,
#     "ax":            0.0,
#     "t":             0.0,
#     "ros_ok":        False,
#     "odom_x":        0.0,
#     "odom_z":        0.0,
#     "odom_yaw":      0.0,
#     "odom_speed":    0.0,
#     "odom_src":      "init",
#     "depth_scan":    [],
# }

# _lean_hist = deque(maxlen=600)
# _sym_hist  = deque(maxlen=600)
# _last_auto_llm = 0.0
# LEAN_THRESH = 25.0
# SYM_THRESH  = 85.0

# # =============================================================================
# # INITIAL POSITION  (used by EKF fallback)
# # =============================================================================
# INITIAL_X   = -2.7
# INITIAL_Z   = -0.5
# INITIAL_YAW = 0.0

# # RTAB-Map offset: RTAB-Map always starts at (0,0,0) in its own frame.
# # These constants shift that origin to match your room coordinate system.
# # Set both to 0.0 if you want the robot's start position to be the map origin.
# RTAB_OFFSET_X = -2.7
# RTAB_OFFSET_Z = -0.5

# # =============================================================================
# # RTAB-MAP PRIORITY CONTROL
# # When RTAB-Map is running and publishing /rtabmap/odom, it takes priority
# # over the IMU EKF.  If RTAB-Map goes silent for RTABMAP_TIMEOUT seconds,
# # the EKF automatically takes over again.
# # =============================================================================
# _rtabmap_active  = False          # True once first /rtabmap/odom message arrives
# _rtabmap_last_t  = 0.0            # timestamp of last /rtabmap/odom message
# RTABMAP_TIMEOUT  = 2.0            # seconds of silence before falling back to EKF
# _rtabmap_lock    = threading.Lock()


# def _is_rtabmap_alive() -> bool:
#     """Return True if RTAB-Map sent an odom message within the last RTABMAP_TIMEOUT s."""
#     with _rtabmap_lock:
#         if not _rtabmap_active:
#             return False
#         return (time.time() - _rtabmap_last_t) < RTABMAP_TIMEOUT


# # Camera2 (D415) intrinsics
# _CAM2_HFOV_DEG = 70.0
# _CAM2_W        = 640

# _kf_lock = threading.Lock()

# _DECAY_TAU  = 1.5    # velocity decay time constant (s)
# _BIAS_TAU   = 30.0   # gyro bias EMA time constant (s)
# BIAS_WARMUP_S = 5.0  # cold-start forced sampling duration (s)

# _STAT_AX_THRESH    = 0.30
# _STAT_GZ_THRESH    = 0.05
# _STAT_SPEED_THRESH = 0.08
# _PITCH_ALPHA       = 0.98

# # Adaptive Q scaling factors
# _K_ACC = 2.0   # Q scale gain for linear acceleration
# _K_GZ  = 3.0   # Q scale gain for angular rate


# class _EKF:
#     def __init__(self):
#         self.x = np.array([INITIAL_X, INITIAL_Z, INITIAL_YAW, 0.0, 0.0], dtype=np.float64)
#         self.P = np.diag([0.1, 0.1, 0.05, 0.5, 0.5])
#         self.Q_base = np.diag([5e-5, 5e-5, 3e-4, 8e-3, 8e-3])
#         self.R_base  = np.diag([0.008, 0.008])
#         self.last_t  = None

#         self._gyro_bias      = 0.0
#         self._bias_warmup_n  = 0
#         self._bias_warmup_acc = 0.0
#         self._bias_warmed_up = False
#         self._bias_start_t   = None
#         self._pitch          = 0.0
#         self._pos_at_last_update_start = None

#         self.prev_strip   = None
#         self.last_depth_t = None
#         self.prev_gray       = None
#         self.prev_pts        = None
#         self.last_flow_t     = None
#         self._flow_detect_ctr = 0

#     def reset(self):
#         with _kf_lock:
#             self.x = np.array([INITIAL_X, INITIAL_Z, INITIAL_YAW, 0.0, 0.0], dtype=np.float64)
#             self.P = np.diag([0.1, 0.1, 0.05, 0.5, 0.5])
#             self.last_t                    = None
#             self._gyro_bias                = 0.0
#             self._bias_warmup_n            = 0
#             self._bias_warmup_acc          = 0.0
#             self._bias_warmed_up           = False
#             self._bias_start_t             = None
#             self._pitch                    = 0.0
#             self._pos_at_last_update_start = None
#             self.prev_strip                = None
#             self.last_depth_t              = None
#             self.prev_gray                 = None
#             self.prev_pts                  = None
#             self.last_flow_t               = None
#             self._flow_detect_ctr          = 0

#     def predict(self, gz, ax, stamp):
#         with _kf_lock:
#             if self.last_t is None:
#                 self.last_t = stamp
#                 self._bias_start_t = stamp
#                 return
#             dt = float(np.clip(stamp - self.last_t, 0.0, 0.1))
#             self.last_t = stamp
#             if dt <= 0:
#                 return

#             if self._pos_at_last_update_start is None:
#                 self._pos_at_last_update_start = (float(self.x[0]), float(self.x[1]))

#             yaw = float(self.x[2])

#             speed_est = float(math.sqrt(self.x[3]**2 + self.x[4]**2))
#             is_stationary = (abs(ax) < _STAT_AX_THRESH and
#                              abs(gz) < _STAT_GZ_THRESH and
#                              speed_est < _STAT_SPEED_THRESH)

#             if not self._bias_warmed_up:
#                 elapsed = stamp - (self._bias_start_t or stamp)
#                 if is_stationary:
#                     self._bias_warmup_acc += gz
#                     self._bias_warmup_n   += 1
#                 if elapsed >= BIAS_WARMUP_S:
#                     if self._bias_warmup_n > 5:
#                         self._gyro_bias = self._bias_warmup_acc / self._bias_warmup_n
#                     self._bias_warmed_up = True
#                     print(f"[ekf] Gyro bias cold-start done: {self._gyro_bias:.6f} rad/s "
#                           f"({self._bias_warmup_n} samples)")
#             else:
#                 if is_stationary:
#                     alpha = dt / (_BIAS_TAU + dt)
#                     self._gyro_bias += alpha * (gz - self._gyro_bias)

#             gz_corrected = gz - self._gyro_bias

#             g = 9.81
#             ax_clamped   = float(np.clip(ax / g, -0.95, 0.95))
#             pitch_accel  = math.asin(ax_clamped)
#             self._pitch  = _PITCH_ALPHA * self._pitch + (1.0 - _PITCH_ALPHA) * pitch_accel
#             gravity_fwd  = -g * math.sin(self._pitch)
#             ax_debiased  = ax - gravity_fwd
#             acc_forward  = -ax_debiased
#             gyr_yaw      = -gz_corrected

#             ax_excess  = max(0.0, abs(ax_debiased) - _STAT_AX_THRESH)
#             gz_excess  = max(0.0, abs(gz_corrected) - _STAT_GZ_THRESH)
#             q_scale    = 1.0 + _K_ACC * ax_excess**2 + _K_GZ * gz_excess**2
#             Q_now      = self.Q_base * q_scale

#             decay = math.exp(-dt / _DECAY_TAU)

#             self.x[0] += self.x[3] * dt
#             self.x[1] += self.x[4] * dt
#             self.x[2] += gyr_yaw * dt

#             dvx =  math.sin(yaw) * acc_forward * dt
#             dvz = -math.cos(yaw) * acc_forward * dt
#             self.x[3] = self.x[3] * decay + dvx
#             self.x[4] = self.x[4] * decay + dvz

#             F = np.eye(5)
#             F[0, 3] = dt
#             F[1, 4] = dt
#             v_fwd = math.sqrt(self.x[3]**2 + self.x[4]**2)
#             F[0, 2] =  math.cos(yaw) * v_fwd * dt
#             F[1, 2] =  math.sin(yaw) * v_fwd * dt

#             self.P = F @ self.P @ F.T + Q_now * dt

#     def zupt(self):
#         with _kf_lock:
#             H_z = np.zeros((2, 5))
#             H_z[0, 3] = 1.0
#             H_z[1, 4] = 1.0
#             R_z = np.diag([1e-4, 1e-4])
#             z_obs  = np.array([0.0, 0.0])
#             z_pred = H_z @ self.x
#             innov  = z_obs - z_pred
#             S = H_z @ self.P @ H_z.T + R_z
#             try:
#                 K = self.P @ H_z.T @ np.linalg.inv(S)
#             except np.linalg.LinAlgError:
#                 return
#             self.x += K @ innov
#             self.P  = (np.eye(5) - K @ H_z) @ self.P

#     def update(self, dx_world, dz_world, conf):
#         if conf < 0.15:
#             with _kf_lock:
#                 self._pos_at_last_update_start = None
#             return

#         with _kf_lock:
#             if self._pos_at_last_update_start is None:
#                 return

#             x_snap, z_snap = self._pos_at_last_update_start
#             self._pos_at_last_update_start = None

#             r_scale = max(0.01, (1.0 - conf)) ** 2
#             R_now   = self.R_base * r_scale * 5.0

#             z_obs  = np.array([dx_world, dz_world])
#             z_pred = np.array([
#                 float(self.x[0]) - x_snap,
#                 float(self.x[1]) - z_snap,
#             ])
#             innov = z_obs - z_pred

#             H = np.zeros((2, 5))
#             H[0, 0] = 1.0
#             H[1, 1] = 1.0

#             S = H @ self.P @ H.T + R_now
#             try:
#                 S_inv = np.linalg.inv(S)
#             except np.linalg.LinAlgError:
#                 return

#             maha = float(innov @ S_inv @ innov)
#             if maha > 9.0:
#                 return

#             K = self.P @ H.T @ S_inv
#             self.x += K @ innov
#             self.P  = (np.eye(5) - K @ H) @ self.P

#             self.x[0] = float(np.clip(self.x[0], -10.0, 10.0))
#             self.x[1] = float(np.clip(self.x[1], -10.0, 10.0))

#     @property
#     def pos(self):
#         with _kf_lock:
#             x     = float(self.x[0])
#             z     = float(self.x[1])
#             yaw   = float(self.x[2])
#             speed = float(math.sqrt(self.x[3]**2 + self.x[4]**2))
#         return x, z, yaw, speed

#     @property
#     def is_stationary(self):
#         with _kf_lock:
#             speed = float(math.sqrt(self.x[3]**2 + self.x[4]**2))
#         return speed < _STAT_SPEED_THRESH

#     @property
#     def gyro_bias(self):
#         with _kf_lock:
#             return float(self._gyro_bias)

#     @property
#     def pitch_deg(self):
#         with _kf_lock:
#             return float(math.degrees(self._pitch))

#     @property
#     def bias_warmed_up(self):
#         with _kf_lock:
#             return bool(self._bias_warmed_up)


# _ekf = _EKF()

# _pending      = {"dx_d": 0.0, "dz_d": 0.0, "conf": 0.0}
# _pending_lock = threading.Lock()


# def _reset_odom_to_initial():
#     _ekf.reset()
#     with _lock:
#         _state["odom_x"]     = INITIAL_X
#         _state["odom_z"]     = INITIAL_Z
#         _state["odom_yaw"]   = INITIAL_YAW
#         _state["odom_speed"] = 0.0
#         _state["odom_src"]   = "reset"


# _reset_odom_to_initial()

# # =============================================================================
# # TRUNK LEAN
# # =============================================================================
# def _compute_trunk(kpts: dict):
#     def g(n):
#         v = kpts.get(n)
#         return v if (v and isinstance(v, dict) and v.get("z", 0) > 0) else None
#     ls, rs = g("L_Shoulder"), g("R_Shoulder")
#     lh, rh = g("L_Hip"),      g("R_Hip")
#     if not (ls and rs and lh and rh): return None
#     sh = np.array([(ls["x"]+rs["x"])/2, (ls["y"]+rs["y"])/2, (ls["z"]+rs["z"])/2])
#     hp = np.array([(lh["x"]+rh["x"])/2, (lh["y"]+rh["y"])/2, (lh["z"]+rh["z"])/2])
#     vec = sh - hp
#     spine_len = float(np.linalg.norm(vec))
#     if spine_len < 0.1: return None
#     y_comp, z_comp = abs(vec[1]), abs(vec[2])
#     if y_comp < 0.05: return None
#     angle_vec   = float(np.degrees(np.arctan2(z_comp, y_comp)))
#     depth_diff  = hp[2] - sh[2]
#     angle_depth = float(np.degrees(np.arcsin(np.clip(depth_diff/spine_len,-1,1))))
#     return round(0.6*angle_vec + 0.4*angle_depth, 1)

# # =============================================================================
# # SYMMETRY
# # =============================================================================
# def _compute_sym(kpts: dict):
#     def g(n):
#         v = kpts.get(n)
#         return v if (v and isinstance(v, dict) and v.get("z", 0) > 0) else None
#     ls, rs = g("L_Shoulder"), g("R_Shoulder")
#     le, re = g("L_Elbow"),    g("R_Elbow")
#     lw, rw = g("L_Wrist"),    g("R_Wrist")
#     if not (ls and rs): return None, {}
#     sw = math.sqrt((ls["x"]-rs["x"])**2+(ls["y"]-rs["y"])**2+(ls["z"]-rs["z"])**2)
#     if sw < 0.05: return None, {}
#     scores, weights = {}, {}
#     if le and re:
#         scores["elbow"]  = max(0.0,min(100.0,100.0-(abs(le["y"]-re["y"])/sw)*100.0))
#         weights["elbow"] = 0.45
#     if lw and rw:
#         scores["wrist"]  = max(0.0,min(100.0,100.0-(abs(lw["y"]-rw["y"])/sw)*100.0))
#         weights["wrist"] = 0.35
#     sh_diff = abs(ls["y"]-rs["y"])
#     scores["shoulder"]  = max(0.0,min(100.0,100.0-(sh_diff/sw)*60.0))
#     weights["shoulder"] = 0.20
#     total_w = sum(weights[k] for k in scores)
#     overall = sum(scores[k]*weights[k] for k in scores)/total_w
#     return round(overall,1), {k:round(v,1) for k,v in scores.items()}

# def _rolling_ratio(hist, threshold, above=True):
#     if not hist: return None
#     count = sum(1 for v in hist if (v>threshold if above else v<threshold))
#     return round(count/len(hist)*100.0, 1)

# FLOW_DETECT_INTERVAL = 10
# FLOW_MIN_PTS         = 8
# FLOW_MAX_PTS         = 200

# def _optical_flow_vo(color_bgr, stamp_sec):
#     try:
#         import cv2
#     except ImportError:
#         return None

#     try:
#         gray = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2GRAY)
#         H_img, W_img = gray.shape

#         if _ekf.prev_gray is None or _ekf.last_flow_t is None:
#             _ekf.prev_gray    = gray.copy()
#             _ekf.last_flow_t  = stamp_sec
#             _ekf.prev_pts     = None
#             _ekf._flow_detect_ctr = 0
#             return None

#         dt = stamp_sec - _ekf.last_flow_t
#         if dt <= 0 or dt > 2.0:
#             _ekf.prev_gray    = gray.copy()
#             _ekf.last_flow_t  = stamp_sec
#             _ekf.prev_pts     = None
#             return None

#         need_detect = (
#             _ekf.prev_pts is None or
#             len(_ekf.prev_pts) < FLOW_MIN_PTS or
#             _ekf._flow_detect_ctr >= FLOW_DETECT_INTERVAL
#         )
#         if need_detect:
#             pts = cv2.goodFeaturesToTrack(
#                 _ekf.prev_gray,
#                 maxCorners   = FLOW_MAX_PTS,
#                 qualityLevel = 0.01,
#                 minDistance  = 10,
#                 blockSize    = 7,
#             )
#             _ekf.prev_pts         = pts
#             _ekf._flow_detect_ctr = 0
#             if pts is None or len(pts) < FLOW_MIN_PTS:
#                 _ekf.prev_gray   = gray.copy()
#                 _ekf.last_flow_t = stamp_sec
#                 return None

#         next_pts, status, _ = cv2.calcOpticalFlowPyrLK(
#             _ekf.prev_gray, gray, _ekf.prev_pts, None,
#             winSize  = (21, 21),
#             maxLevel = 3,
#             criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
#         )
#         _ekf._flow_detect_ctr += 1

#         if next_pts is None or status is None:
#             _ekf.prev_gray   = gray.copy()
#             _ekf.last_flow_t = stamp_sec
#             _ekf.prev_pts    = None
#             return None

#         good_prev = _ekf.prev_pts[status.ravel() == 1]
#         good_next = next_pts       [status.ravel() == 1]

#         if len(good_prev) < FLOW_MIN_PTS:
#             _ekf.prev_gray   = gray.copy()
#             _ekf.last_flow_t = stamp_sec
#             _ekf.prev_pts    = good_next.reshape(-1, 1, 2) if len(good_next) > 0 else None
#             return None

#         inlier_ratio = 1.0
#         if len(good_prev) >= 4:
#             _, mask = cv2.findHomography(good_prev, good_next, cv2.RANSAC, 3.0)
#             if mask is not None:
#                 inlier_mask  = mask.ravel() == 1
#                 inlier_ratio = float(inlier_mask.sum()) / len(good_prev)
#                 good_prev    = good_prev[inlier_mask]
#                 good_next    = good_next[inlier_mask]

#         if len(good_prev) < FLOW_MIN_PTS or inlier_ratio < 0.25:
#             _ekf.prev_gray   = gray.copy()
#             _ekf.last_flow_t = stamp_sec
#             _ekf.prev_pts    = None
#             return None

#         flow_vecs  = good_next - good_prev
#         flow_vecs  = flow_vecs.reshape(-1, 2)
#         shift_x_px = float(np.median(flow_vecs[:, 0]))

#         avg_depth = 1.5
#         if _ekf.prev_strip is not None:
#             strip_vals = _ekf.prev_strip[_ekf.prev_strip > 0]
#             if len(strip_vals) > 10:
#                 avg_depth = float(np.median(strip_vals))
#         avg_depth = float(np.clip(avg_depth, 0.3, 5.0))

#         half_w_m = avg_depth * math.tan(math.radians(_CAM2_HFOV_DEG / 2))
#         px_to_m  = half_w_m / (W_img / 2)

#         dx_cam = -shift_x_px * px_to_m
#         dx_cam = float(np.clip(dx_cam, -0.04, 0.04))

#         _ekf.prev_gray   = gray.copy()
#         _ekf.last_flow_t = stamp_sec
#         _ekf.prev_pts    = good_next.reshape(-1, 1, 2)

#         return dx_cam, inlier_ratio

#     except Exception as e:
#         print(f"[odom] optical flow error: {e}")
#         return None


# def _process_depth_odom(depth_raw, stamp_sec):
#     global _CAM2_W
#     try:
#         from scipy.signal import correlate
#     except ImportError:
#         return 0.0, 0.0, 0.0, 0.0

#     try:
#         H, W = depth_raw.shape
#         _CAM2_W = W

#         if depth_raw.dtype == np.uint16:
#             depth = depth_raw.astype(np.float32) / 1000.0
#         else:
#             depth = depth_raw.astype(np.float32)

#         valid_mask = (depth > 0.15) & (depth < 6.0) & np.isfinite(depth)
#         depth = np.where(valid_mask, depth, 0.0)

#         r0, r1 = int(H*0.35), int(H*0.65)
#         strip       = depth[r0:r1, :]
#         valid_strip = valid_mask[r0:r1, :]

#         valid_ratio = valid_strip.mean()
#         if valid_ratio < 0.25:
#             return 0.0, 0.0, 0.0, 0.0

#         if _ekf.prev_strip is None or _ekf.last_depth_t is None:
#             _ekf.prev_strip   = strip.copy()
#             _ekf.last_depth_t = stamp_sec
#             return 0.0, 0.0, 0.0, 0.0

#         prev = _ekf.prev_strip
#         dt   = stamp_sec - _ekf.last_depth_t
#         if dt <= 0 or dt > 2.0:
#             _ekf.prev_strip   = strip.copy()
#             _ekf.last_depth_t = stamp_sec
#             return 0.0, 0.0, 0.0, 0.0

#         c0, c1 = W//3, 2*W//3
#         cur_centre  = strip[:, c0:c1]
#         prev_centre = prev[:, c0:c1]
#         cur_vals    = cur_centre [cur_centre  > 0]
#         prev_vals   = prev_centre[prev_centre > 0]

#         if len(cur_vals) > 10 and len(prev_vals) > 10:
#             cur_med  = float(np.median(cur_vals))
#             prev_med = float(np.median(prev_vals))
#             dz_cam   = float(np.clip(prev_med - cur_med, -0.04, 0.04))
#             dz_cam = -dz_cam
#         else:
#             dz_cam = 0.0

#         col_depths_cur  = np.zeros(W, dtype=np.float32)
#         col_depths_prev = np.zeros(W, dtype=np.float32)

#         for col in range(W):
#             cur_col  = strip[:, col];  cur_col  = cur_col[cur_col > 0]
#             prev_col = prev[:, col];   prev_col = prev_col[prev_col > 0]
#             if len(cur_col) > 2:
#                 col_depths_cur[col]  = float(np.median(cur_col))
#             if len(prev_col) > 2:
#                 col_depths_prev[col] = float(np.median(prev_col))

#         both_valid = (col_depths_cur > 0) & (col_depths_prev > 0)
#         dx_cam = 0.0

#         if both_valid.sum() > W // 4:
#             grad_cur  = np.abs(np.gradient(col_depths_cur  * both_valid.astype(np.float32)))
#             grad_prev = np.abs(np.gradient(col_depths_prev * both_valid.astype(np.float32)))
#             gc = grad_cur.copy();  gc[~both_valid] = 0.0
#             gp = grad_prev.copy(); gp[~both_valid] = 0.0
#             gc -= gc[both_valid].mean() if both_valid.any() else 0.0
#             gp -= gp[both_valid].mean() if both_valid.any() else 0.0

#             corr     = correlate(gc, gp, mode='full')
#             peak_idx = int(np.argmax(corr))
#             shift_px = peak_idx - (len(corr) // 2)

#             top10     = np.sort(corr)[-10:]
#             sharpness = float(corr[peak_idx] / (top10.mean() + 1e-6))
#             lateral_conf = min(1.0, max(0.0, (sharpness - 2.0) / 4.0))

#             avg_depth = float(np.median(col_depths_cur[both_valid]))
#             half_w_m  = avg_depth * math.tan(math.radians(_CAM2_HFOV_DEG / 2))
#             px_to_m   = half_w_m / (W / 2)
#             dx_cam    = float(np.clip(shift_px * px_to_m, -0.04, 0.04)) * lateral_conf

#         conf = float(np.clip(valid_ratio * min(1.0, abs(dz_cam) / 0.003 + 0.55), 0.0, 1.0))

#         with _kf_lock:
#             yaw = float(_ekf.x[2])
#         cos_y = math.cos(yaw)
#         sin_y = math.sin(yaw)

#         dx_world =  cos_y * dx_cam - sin_y * dz_cam
#         dz_world = sin_y * dx_cam + cos_y * dz_cam

#         _ekf.prev_strip   = strip.copy()
#         _ekf.last_depth_t = stamp_sec

#         return dx_world, dz_world, conf, dz_cam

#     except Exception as e:
#         print(f"[odom] depth VO error: {e}")
#         return 0.0, 0.0, 0.0, 0.0


# def _fused_vo(color_bgr, depth_raw, stamp_sec):
#     dx_world_d, dz_world_d, conf_d, dz_cam_raw = _process_depth_odom(depth_raw, stamp_sec)

#     if color_bgr is None:
#         return dx_world_d, dz_world_d, conf_d

#     flow_result = _optical_flow_vo(color_bgr, stamp_sec)

#     if flow_result is None:
#         return dx_world_d, dz_world_d, conf_d

#     dx_cam_flow, inlier_ratio = flow_result

#     if inlier_ratio >= 0.3:
#         dx_cam_final = dx_cam_flow
#         conf_x = inlier_ratio
#     else:
#         dx_cam_final = dx_cam_flow
#         conf_x = inlier_ratio * 0.5

#     dz_cam_final = dz_cam_raw

#     with _kf_lock:
#         yaw = float(_ekf.x[2])
#     cos_y = math.cos(yaw)
#     sin_y = math.sin(yaw)

#     dx_world_f =  cos_y * dx_cam_final - sin_y * dz_cam_final
#     dz_world_f = sin_y * dx_cam_final + cos_y * dz_cam_final

#     conf_final = float(math.sqrt(conf_d * inlier_ratio))

#     return dx_world_f, dz_world_f, conf_final


# # =============================================================================
# # RTAB-MAP ODOMETRY CALLBACK  (takes priority over IMU EKF)
# # =============================================================================
# def rtab_odom_cb(msg):
#     """
#     Receives /rtabmap/odom and writes odom state.
#     Applies RTAB_OFFSET_X / RTAB_OFFSET_Z so RTAB-Map's (0,0,0) start maps
#     to your desired room coordinate.
#     Sets _rtabmap_active = True so imu_cb backs off.
#     """
#     global _rtabmap_active, _rtabmap_last_t

#     pos = msg.pose.pose.position
#     ori = msg.pose.pose.orientation

#     q = [ori.x, ori.y, ori.z, ori.w]
#     _, _, yaw = tf_transformations.euler_from_quaternion(q)

#     speed_vec = msg.twist.twist.linear
#     speed = math.sqrt(speed_vec.x**2 + speed_vec.z**2)

#     with _rtabmap_lock:
#         if not _rtabmap_active:
#             print("[odom] RTAB-Map odometry detected — switching from EKF to RTAB-Map")
#         _rtabmap_active = True
#         _rtabmap_last_t = time.time()

#     with _lock:
#         _state["odom_x"]     = round(pos.x + RTAB_OFFSET_X, 3)
#         _state["odom_z"]     = round(pos.z + RTAB_OFFSET_Z, 3)
#         _state["odom_yaw"]   = round(yaw, 4)
#         _state["odom_speed"] = round(speed, 2)
#         _state["odom_src"]   = "rtabmap-vio"


# # =============================================================================
# # ROS2 THREAD
# # =============================================================================
# def ros2_thread():
#     try:
#         import rclpy
#         from rclpy.node import Node
#         from std_msgs.msg import String
#         from sensor_msgs.msg import Imu
#         from sensor_msgs.msg import Image as RosImage
#         from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
#     except ImportError as e:
#         print(f"[ros2] rclpy not found: {e}. Running in DEMO mode.")
#         _demo_mode()
#         return

#     sensor_qos = QoSProfile(
#         reliability=ReliabilityPolicy.BEST_EFFORT,
#         history=HistoryPolicy.KEEP_LAST,
#         depth=1
#     )

#     rclpy.init()
#     node = Node("digital_twin_3d")

#     _latest_color = {"img": None, "lock": threading.Lock()}

#     def imu_cb(msg):
#         global _rtabmap_active
#         stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
#         ax    = msg.linear_acceleration.z
#         gz    = msg.angular_velocity.y

#         # EKF always runs (keeps the filter warm and ready for fallback)
#         _ekf.predict(gz, ax, stamp)

#         speed_est = float(math.sqrt(_ekf.x[3]**2 + _ekf.x[4]**2))
#         is_stationary = (abs(ax) < _STAT_AX_THRESH and
#                          abs(gz) < _STAT_GZ_THRESH and
#                          speed_est < _STAT_SPEED_THRESH)
#         if is_stationary:
#             _ekf.zupt()

#         with _pending_lock:
#             dx_d = _pending["dx_d"]
#             dz_d = _pending["dz_d"]
#             conf = _pending["conf"]
#             _pending["dx_d"] = 0.0
#             _pending["dz_d"] = 0.0
#             _pending["conf"] = 0.0

#         if conf > 0.15:
#             _ekf.update(dx_d, dz_d, conf)

#         # ── PRIORITY CHECK ────────────────────────────────────────────────────
#         # Only write EKF odom to state if RTAB-Map is not active (or has timed out).
#         # If RTAB-Map was active but just timed out, print a warning and take over.
#         rtab_alive = _is_rtabmap_alive()

#         if not rtab_alive:
#             # Log transition if we just lost RTAB-Map
#             with _rtabmap_lock:
#                 was_active = _rtabmap_active
#             if was_active:
#                 with _rtabmap_lock:
#                     _rtabmap_active = False  # mark dead
#                 print("[odom] RTAB-Map silent — falling back to IMU EKF")

#             x, z, yaw, speed = _ekf.pos
#             src = "imu" if conf < 0.2 else ("fused-flow" if conf < 0.6 else "depth+flow")
#             if is_stationary and speed < 0.03:
#                 src = "static"
#             if not _ekf.bias_warmed_up:
#                 src = "warmup-" + src

#             with _lock:
#                 _state["odom_x"]     = round(x, 3)
#                 _state["odom_z"]     = round(z, 3)
#                 _state["odom_yaw"]   = round(yaw, 4)
#                 _state["odom_speed"] = round(speed, 2)
#                 _state["odom_src"]   = src

#         # Always update raw IMU diagnostics regardless of source
#         with _lock:
#             _state["gz"]     = round(gz, 4)
#             _state["ax"]     = round(ax, 4)
#             _state["ros_ok"] = True

#         _emit_metrics()

#     def skel_cb(msg):
#         try:
#             data  = json.loads(msg.data)
#             kpts  = data.get("keypoints", {})
#             trunk = _compute_trunk(kpts)
#             sym, sym_detail = _compute_sym(kpts)
#             with _lock:
#                 _state["keypoints"]  = kpts
#                 _state["trunk_lean"] = trunk
#                 _state["gait_sym"]   = sym
#                 _state["sym_detail"] = sym_detail
#                 _state["t"]          = data.get("stamp", 0.0)
#                 _state["ros_ok"]     = True
#             if trunk is not None: _lean_hist.append(trunk)
#             if sym   is not None: _sym_hist.append(sym)
#         except Exception as e:
#             node.get_logger().warning(f"skel_cb: {e}")

#     def obs_cb(msg):
#         try:
#             data = json.loads(msg.data)
#             with _lock:
#                 _state["min_dist"] = data.get("min_dist",      9.99)
#                 _state["obs_flag"] = data.get("obstacle_flag", 0)
#                 _state["obs_side"] = data.get("obstacle_side", "none")
#                 _state["obs_grid"] = {
#                     "left":   round(data.get("left_dist",   9.99), 2),
#                     "center": round(data.get("center_dist", 9.99), 2),
#                     "right":  round(data.get("right_dist",  9.99), 2),
#                 }
#                 _state["ros_ok"] = True
#             with _lock:
#                 obs_snap = {k: _state[k] for k in
#                             ("min_dist","obs_flag","obs_side","obs_grid")}
#             sio.emit("obs_update", obs_snap)

#             global _last_auto_llm
#             md  = data.get("min_dist", 9.99)
#             now = datetime.datetime.now().timestamp()
#             if md < 0.5 and (now - _last_auto_llm) > 30:
#                 _last_auto_llm = now
#                 side = data.get("obstacle_side", "?")
#                 sio.start_background_task(
#                     _run_llm_bg, _build_snap(),
#                     event=f"ALERT: Obstacle {md:.2f}m on {side} side",
#                     use_vision=True
#                 )
#         except Exception as e:
#             node.get_logger().warning(f"obs_cb: {e}")

#     def depth_odom_cb(msg):
#         try:
#             from cv_bridge import CvBridge
#             bridge    = CvBridge()
#             depth_raw = bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough")
#             stamp     = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9

#             H, W = depth_raw.shape

#             with _latest_color["lock"]:
#                 color_bgr = _latest_color["img"]

#             dx_d, dz_d, conf = _fused_vo(color_bgr, depth_raw, stamp)

#             with _pending_lock:
#                 _pending["dx_d"] += dx_d
#                 _pending["dz_d"] += dz_d
#                 _pending["conf"]  = max(_pending["conf"], conf)

#             if depth_raw.dtype == np.uint16:
#                 d_m = depth_raw.astype(np.float32) / 1000.0
#             else:
#                 d_m = depth_raw.astype(np.float32)
#             mid_row = d_m[H//2, :]
#             step    = max(1, W // 40)
#             sampled = mid_row[::step][:40].tolist()
#             sampled = [round(float(v), 2) if (0.1 < v < 6.0) else 0.0 for v in sampled]

#             with _lock:
#                 _state["depth_scan"] = sampled

#         except Exception as e:
#             node.get_logger().warning(f"depth_odom_cb: {e}")

#     def obs_image_cb(msg):
#         try:
#             import cv2
#             from cv_bridge import CvBridge
#             bridge = CvBridge()
#             cv_img = bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")

#             with _latest_color["lock"]:
#                 _latest_color["img"] = cv_img.copy()

#             h, w = cv_img.shape[:2]
#             if max(h, w) > 480:
#                 scale  = 480 / max(h, w)
#                 cv_img = cv2.resize(cv_img, (int(w*scale), int(h*scale)))
#             _, buf = cv2.imencode(".jpg", cv_img, [cv2.IMWRITE_JPEG_QUALITY, 70])
#             b64    = base64.b64encode(buf.tobytes()).decode("utf-8")
#             with _lock:
#                 _state["obs_image_b64"] = b64
#         except Exception as e:
#             node.get_logger().warning(f"obs_image_cb: {e}")

#     # Subscribe to RTAB-Map odometry FIRST so it can mark itself active
#     # before the IMU callback starts writing odom values
#     node.create_subscription(Odometry, '/rtabmap/odom', rtab_odom_cb, sensor_qos)
#     node.get_logger().info("Subscribed to /rtabmap/odom  (will take priority over EKF when live)")

#     node.create_subscription(Imu,      "/camera1/imu",                  imu_cb,        sensor_qos)
#     node.create_subscription(String,   "/skeleton3d",                   skel_cb,       sensor_qos)
#     node.create_subscription(String,   "/obstacle_info",                obs_cb,        sensor_qos)
#     node.create_subscription(RosImage, "/camera2/depth/image_rect_raw", depth_odom_cb, sensor_qos)

#     try:
#         node.create_subscription(RosImage, "/camera2/color/image_raw", obs_image_cb, sensor_qos)
#         node.get_logger().info("Vision LLM + optical flow VO enabled: /camera2/color/image_raw")
#     except Exception:
#         node.get_logger().warning("Colour image unavailable — optical flow VO disabled")

#     node.get_logger().info("Digital Twin 3D ready")
#     node.get_logger().info(f"EKF initial position: x={INITIAL_X}  z={INITIAL_Z}  yaw={INITIAL_YAW} rad")
#     node.get_logger().info(f"RTAB-Map offset:       x={RTAB_OFFSET_X}  z={RTAB_OFFSET_Z}")
#     node.get_logger().info(f"RTAB-Map fallback timeout: {RTABMAP_TIMEOUT}s")
#     rclpy.spin(node)


# # =============================================================================
# # DEMO MODE
# # =============================================================================
# def _demo_mode():
#     import math as m
#     print("[demo] Simulating walking figure-8 at 10 Hz ...")
#     t   = 0.0
#     _ekf.last_t = time.time()
#     _ekf._bias_warmed_up = True

#     while True:
#         time.sleep(0.1)
#         t += 0.1

#         speed  = 0.5
#         gz_sim = 0.20
#         ax_sim = -0.05

#         stamp = time.time()
#         _ekf.predict(-gz_sim, -ax_sim, stamp)

#         if abs(m.sin(t * 0.5)) < 0.1:
#             _ekf.zupt()

#         yaw_now = float(_ekf.x[2])
#         dz_cam_demo = speed * 0.1
#         dx_cam_demo = 0.0
#         cos_y = math.cos(yaw_now)
#         sin_y = math.sin(yaw_now)
#         dx_sim =  cos_y * dx_cam_demo + sin_y * dz_cam_demo
#         dz_sim = -sin_y * dx_cam_demo - cos_y * dz_cam_demo
#         _ekf.update(dx_sim, dz_sim, conf=0.6)

#         x, z, yaw, spd = _ekf.pos
#         scan = [round(1.5 + 0.3*m.sin(t*2 + i*0.3), 2) for i in range(40)]

#         with _lock:
#             _state["trunk_lean"]  = round(10 + 8*m.sin(t*0.3), 1)
#             _state["gait_sym"]    = round(88 + 6*m.sin(t*0.5), 1)
#             _state["sym_detail"]  = {"elbow":90.0,"wrist":85.0,"shoulder":91.0}
#             _state["min_dist"]    = round(1.2+0.6*m.sin(t*0.2), 2)
#             _state["obs_flag"]    = 1 if _state["min_dist"] < 0.8 else 0
#             _state["obs_side"]    = "center"
#             _state["obs_grid"]    = {"left":1.5,"center":_state["min_dist"],"right":1.8}
#             _state["gz"]          = round(gz_sim, 4)
#             _state["ax"]          = round(ax_sim, 4)
#             _state["ros_ok"]      = True
#             _state["odom_x"]      = round(x, 3)
#             _state["odom_z"]      = round(z, 3)
#             _state["odom_yaw"]    = round(yaw, 4)
#             _state["odom_speed"]  = round(spd, 2)
#             _state["odom_src"]    = "demo-ekf"
#             _state["depth_scan"]  = scan
#             kpts = {
#                 "L_Shoulder":{"x":-0.2, "y":-0.5+0.02*m.sin(t),  "z":1.1, "conf":0.9},
#                 "R_Shoulder":{"x": 0.2, "y":-0.5+0.02*m.sin(t),  "z":1.1, "conf":0.9},
#                 "L_Elbow":   {"x":-0.3, "y":-0.3+0.05*m.sin(t*2),"z":1.05,"conf":0.8},
#                 "R_Elbow":   {"x": 0.3, "y":-0.3+0.05*m.cos(t*2),"z":1.05,"conf":0.8},
#                 "L_Wrist":   {"x":-0.35,"y":-0.1+0.06*m.sin(t*2),"z":1.0, "conf":0.7},
#                 "R_Wrist":   {"x": 0.35,"y":-0.1+0.06*m.cos(t*2),"z":1.0, "conf":0.7},
#                 "L_Hip":     {"x":-0.12,"y": 0.1,                 "z":1.15,"conf":0.8},
#                 "R_Hip":     {"x": 0.12,"y": 0.1,                 "z":1.15,"conf":0.8},
#             }
#             _state["keypoints"] = kpts

#         v = _state["trunk_lean"]
#         s = _state["gait_sym"]
#         if v: _lean_hist.append(v)
#         if s: _sym_hist.append(s)
#         _emit_metrics()


# # =============================================================================
# # SNAPSHOT & EMIT
# # =============================================================================
# KP_REMAP = {
#     "L_Shoulder":"left_shoulder", "R_Shoulder":"right_shoulder",
#     "L_Elbow":   "left_elbow",    "R_Elbow":   "right_elbow",
#     "L_Wrist":   "left_wrist",    "R_Wrist":   "right_wrist",
#     "L_Hip":     "left_hip",      "R_Hip":     "right_hip",
# }

# def _remap_kpts(raw: dict) -> dict:
#     out = {}
#     for rn, jn in KP_REMAP.items():
#         v = raw.get(rn)
#         if v and isinstance(v,dict) and v.get("z",0) > 0:
#             out[jn] = [v["x"], v["y"], v["z"]]
#         else:
#             out[jn] = None
#     return out

# def _build_snap() -> dict:
#     with _lock:
#         snap = dict(_state)
#     snap["lean_ratio"]  = _rolling_ratio(_lean_hist, LEAN_THRESH, above=True)
#     snap["asym_ratio"]  = _rolling_ratio(_sym_hist,  SYM_THRESH,  above=False)
#     snap["keypoints"]   = _remap_kpts(snap.pop("keypoints", {}))
#     snap.pop("obs_image_b64", None)
#     # Add source metadata so the UI can show which odometry is active
#     snap["rtabmap_active"] = _is_rtabmap_alive()
#     return snap

# def _emit_metrics():
#     sio.emit("metrics_update", _build_snap())


# # =============================================================================
# # LLM
# # =============================================================================
# def _build_obs_imu_dicts(snap):
#     obs_sum = {
#         "obstacle_frames":0,"obstacle_pct":0,
#         "min_dist_ever":snap.get("min_dist",9.99),
#         "mean_dist":snap.get("min_dist",9.99),
#         "side_counts":{"left":0,"center":0,"right":0},
#         "obs_grid":snap.get("obs_grid",{}),
#         "obs_side":snap.get("obs_side","none"),
#     }
#     imu_sum = {
#         "duration_s":round(snap.get("t",0),1),
#         "gz_std":abs(snap.get("gz",0)),
#         "ax_mean":snap.get("ax",0),
#         "odom_x":snap.get("odom_x",0),
#         "odom_z":snap.get("odom_z",0),
#         "odom_src":snap.get("odom_src","?"),
#     }
#     return obs_sum, imu_sum

# def _run_llm_bg(snap, event=None, use_vision=False):
#     from llm_client_live import ask_llm, build_analysis_prompt
#     obs_sum, imu_sum = _build_obs_imu_dicts(snap)
#     obs_image_b64 = None
#     if use_vision:
#         with _lock:
#             obs_image_b64 = _state.get("obs_image_b64")
#     prompt = build_analysis_prompt(
#         obs_sum, imu_sum,
#         trunk_lean=snap.get("trunk_lean"),
#         gait_sym=snap.get("gait_sym"),
#         sym_detail=snap.get("sym_detail",{}),
#         lean_ratio=snap.get("lean_ratio"),
#         asym_ratio=snap.get("asym_ratio"),
#         event=event,
#     )
#     result = ask_llm(prompt, obs_image_b64=obs_image_b64,
#                      task="scene" if use_vision else "clinical")
#     sio.emit("llm_result",{
#         "analysis":   result,
#         "timestamp":  datetime.datetime.now().strftime("%H:%M:%S"),
#         "had_vision": obs_image_b64 is not None,
#         "task":       "scene" if use_vision else "clinical",
#     })


# # =============================================================================
# # FLASK ROUTES
# # =============================================================================
# @app.route("/")
# def index():
#     return render_template("index_live2.html")

# @app.route("/twin")
# def twin3d():
#     return render_template("twin3d.html")

# @app.route("/api/status")
# def api_status():
#     with _lock:
#         return jsonify({
#             "ros_ok":         _state["ros_ok"],
#             "mode":           "live",
#             "rtabmap_active": _is_rtabmap_alive(),
#             "odom_src":       _state["odom_src"],
#         })

# @app.route("/api/twin_state")
# def api_twin_state():
#     return jsonify(_build_snap())

# @app.route("/api/obs_image")
# def api_obs_image():
#     with _lock:
#         b64 = _state.get("obs_image_b64")
#     if not b64:
#         return jsonify({"error":"No image available"}), 404
#     return jsonify({"image_b64":b64})

# @app.route("/api/llm_analysis", methods=["POST"])
# def api_llm():
#     body       = request.get_json(silent=True) or {}
#     snap       = _build_snap()
#     use_vision = body.get("use_vision", False)
#     event      = body.get("event") or ("ALERT: manual scene analysis" if use_vision else None)
#     sio.start_background_task(_run_llm_bg, snap, event=event, use_vision=use_vision)
#     return jsonify({"status":"queued"})

# @app.route("/api/reset_odom", methods=["POST"])
# def api_reset_odom():
#     _reset_odom_to_initial()
#     return jsonify({"status":"ok", "x":INITIAL_X, "z":INITIAL_Z, "yaw":INITIAL_YAW})

# @app.route("/api/ekf_state")
# def api_ekf_state():
#     with _kf_lock:
#         x = _ekf.x.tolist()
#         p = np.diag(_ekf.P).tolist()
#     return jsonify({
#         "x":              round(x[0],3),
#         "z":              round(x[1],3),
#         "yaw":            round(x[2],4),
#         "vx":             round(x[3],3),
#         "vz":             round(x[4],3),
#         "P_diag":         [round(v,6) for v in p],
#         "gyro_bias":      round(_ekf.gyro_bias, 6),
#         "pitch_deg":      round(_ekf.pitch_deg, 2),
#         "bias_warmed_up": _ekf.bias_warmed_up,
#         "rtabmap_active": _is_rtabmap_alive(),
#     })


# # =============================================================================
# # MAIN
# # =============================================================================
# if __name__ == "__main__":
#     print("=== Digital Twin 3D — Jetson Orin Nano ===")
#     print(f"EKF initial position:   x={INITIAL_X}   z={INITIAL_Z}   yaw={INITIAL_YAW} rad")
#     print(f"RTAB-Map offset:        x={RTAB_OFFSET_X}  z={RTAB_OFFSET_Z}")
#     print(f"RTAB-Map fallback timeout: {RTABMAP_TIMEOUT}s")
#     print("")
#     print("Odometry priority:")
#     print("  1. /rtabmap/odom  — when rtabmap_vio.launch.py is running on laptop")
#     print("     Position is offset by RTAB_OFFSET_X / RTAB_OFFSET_Z")
#     print("  2. IMU EKF (depth VO + optical flow) — automatic fallback after")
#     print(f"     {RTABMAP_TIMEOUT}s silence from RTAB-Map")
#     print("")
#     print("Open: http://<jetson-ip>:5050/twin")
#     print("Debug: GET /api/ekf_state  (shows rtabmap_active flag)")
#     threading.Thread(target=ros2_thread, daemon=True).start()
#     sio.run(app, host="0.0.0.0", port=5050, debug=False)