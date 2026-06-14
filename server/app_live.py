"""
app_live.py  —  Jetson Orin Nano (headless)
============================================

Run:
  source /opt/ros/humble/setup.bash
  python3 server/app_live.py

Deps (once):
  pip3 install flask flask-socketio eventlet
"""

import threading, datetime, math, json, base64, os
import numpy as np
from collections import deque
from flask import Flask, render_template, jsonify, request
from flask_socketio import SocketIO

app = Flask(__name__, template_folder="../templates", static_folder="../static")
sio = SocketIO(app, cors_allowed_origins="*", async_mode="threading")

# ── Shared state ───────────────────────────────────────────────────────────────
_lock  = threading.Lock()
_state = {
    "keypoints":     {},
    "trunk_lean":    None,
    "gait_sym":      None,
    "sym_detail":    {},       # per-component breakdown
    "min_dist":      9.99,
    "obs_flag":      0,
    "obs_side":      "none",
    "obs_grid":      {},       # {left, center, right} distances
    "speed":         0.0,
    "gz":            0.0,
    "t":             0.0,
    "ros_ok":        False,
    "obs_image_b64": None,     # latest obstacle cam JPEG for vision LLM
}

_lean_hist = deque(maxlen=600)   # ~20 s at 30 fps
_sym_hist  = deque(maxlen=600)
_last_auto_llm = 0.0
LEAN_THRESH = 25.0
SYM_THRESH  = 85.0


# ── Improved trunk lean — gravity-referenced, camera-tilt robust ───────────────
def _compute_trunk(kpts: dict):
    """
    Forward trunk lean in degrees.

    Method (dual-signal, averaged):
      1. Spine vector (mid-hip → mid-shoulder) in 3D camera space.
         lean_vec = arctan2( |Z_component|, |Y_component| )
         Y ≈ gravity axis in camera frame. Robust to small camera roll.

      2. Depth difference signal:
         lean_depth = arcsin( (hip_Z - shoulder_Z) / spine_length )
         Positive = hips further from camera = person leaning forward.

      Final: 0.6 × lean_vec + 0.4 × lean_depth
      The blend keeps robustness from signal 1 while adding directionality
      (forward vs backward) from signal 2.

    Returns degrees (positive = forward lean) or None if keypoints missing.
    """
    def g(n):
        v = kpts.get(n)
        return v if (v and isinstance(v, dict) and v.get("z", 0) > 0) else None

    ls, rs = g("L_Shoulder"), g("R_Shoulder")
    lh, rh = g("L_Hip"),      g("R_Hip")
    if not (ls and rs and lh and rh):
        return None

    sh = np.array([(ls["x"]+rs["x"])/2, (ls["y"]+rs["y"])/2, (ls["z"]+rs["z"])/2])
    hp = np.array([(lh["x"]+rh["x"])/2, (lh["y"]+rh["y"])/2, (lh["z"]+rh["z"])/2])
    vec        = sh - hp
    spine_len  = float(np.linalg.norm(vec))
    if spine_len < 0.1:
        return None

    # Signal 1: angular deviation from gravity axis
    y_comp     = abs(vec[1])
    z_comp     = abs(vec[2])
    if y_comp < 0.05:
        return None
    angle_vec  = float(np.degrees(np.arctan2(z_comp, y_comp)))

    # Signal 2: depth difference (hip_Z - shoulder_Z) / spine_length
    depth_diff  = hp[2] - sh[2]
    angle_depth = float(np.degrees(np.arcsin(np.clip(depth_diff / spine_len, -1, 1))))

    lean = round(0.6 * angle_vec + 0.4 * angle_depth, 1)
    return lean


# ── Improved symmetry — elbow + wrist + shoulder, normalised ──────────────────
def _compute_sym(kpts: dict) -> tuple:
    """
    Arm-swing symmetry 0–100% (higher = more symmetric).

    Three components, each normalised by shoulder width:
      1. Elbow height asymmetry   (weight 0.45)
         Main indicator of swing amplitude imbalance.
      2. Wrist height asymmetry   (weight 0.35)
         Captures distal swing range, more sensitive than elbow alone.
      3. Shoulder dip asymmetry   (weight 0.20)
         Compensatory shoulder hike — common in hemiplegia / pain guarding.

    All normalised by shoulder width → person-scale invariant.
    score_i = 100 − (height_diff / shoulder_width) × 100   (clamped 0–100)
    overall = weighted_mean(available scores)

    Returns: (overall_score, detail_dict) or (None, {})
    """
    def g(n):
        v = kpts.get(n)
        return v if (v and isinstance(v, dict) and v.get("z", 0) > 0) else None

    ls, rs = g("L_Shoulder"), g("R_Shoulder")
    le, re = g("L_Elbow"),    g("R_Elbow")
    lw, rw = g("L_Wrist"),    g("R_Wrist")

    if not (ls and rs):
        return None, {}

    sw = math.sqrt((ls["x"]-rs["x"])**2 + (ls["y"]-rs["y"])**2 + (ls["z"]-rs["z"])**2)
    if sw < 0.05:
        return None, {}

    scores  = {}
    weights = {}

    if le and re:
        scores["elbow"]   = max(0.0, min(100.0, 100.0 - (abs(le["y"]-re["y"]) / sw) * 100.0))
        weights["elbow"]  = 0.45

    if lw and rw:
        scores["wrist"]   = max(0.0, min(100.0, 100.0 - (abs(lw["y"]-rw["y"]) / sw) * 100.0))
        weights["wrist"]  = 0.35

    # Shoulder dip: use a tighter scale (×60 not ×100) so small dips don't dominate
    sh_diff               = abs(ls["y"] - rs["y"])
    scores["shoulder"]    = max(0.0, min(100.0, 100.0 - (sh_diff / sw) * 60.0))
    weights["shoulder"]   = 0.20

    total_w = sum(weights[k] for k in scores)
    overall = sum(scores[k] * weights[k] for k in scores) / total_w

    detail = {k: round(v, 1) for k, v in scores.items()}
    return round(overall, 1), detail


def _rolling_ratio(hist, threshold, above=True):
    if not hist:
        return None
    count = sum(1 for v in hist if (v > threshold if above else v < threshold))
    return round(count / len(hist) * 100.0, 1)


# ── ROS2 subscriber thread ─────────────────────────────────────────────────────
def ros2_thread():
    try:
        import rclpy
        from rclpy.node import Node
        from std_msgs.msg import String
        from sensor_msgs.msg import Imu
        from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
    except ImportError as e:
        print(f"[ros2] rclpy not found: {e}. Running in DEMO mode.")
        _demo_mode()
        return

    # BEST_EFFORT + depth=1: always latest frame, old frames dropped immediately
    sensor_qos = QoSProfile(
        reliability=ReliabilityPolicy.BEST_EFFORT,
        history=HistoryPolicy.KEEP_LAST,
        depth=1
    )

    rclpy.init()
    node = Node("digital_twin_live")

    _vel        = [0.0]
    _last_imu_t = [None]

    def imu_cb(msg):
        now = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        dt  = min((now - _last_imu_t[0]) if _last_imu_t[0] else 0.05, 0.5)
        _last_imu_t[0] = now
        # Leaky velocity integration — 0.92 decay prevents unbounded drift
        _vel[0] = _vel[0] * 0.92 + msg.linear_acceleration.x * dt
        with _lock:
            _state["speed"]  = round(abs(_vel[0]), 2)
            _state["gz"]     = round(msg.angular_velocity.z, 4)
            _state["ros_ok"] = True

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
            # Emit immediately — no 150ms push_loop wait
            _emit_metrics()
        except Exception as e:
            node.get_logger().warning(f"skel_cb: {e}")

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
            # Emit obstacle independently of skeleton (different fps)
            with _lock:
                obs_snap = {k: _state[k] for k in
                            ("min_dist", "obs_flag", "obs_side", "obs_grid")}
            sio.emit("obs_update", obs_snap)
            # Auto LLM on danger
            global _last_auto_llm
            md  = data.get("min_dist", 9.99)
            now = datetime.datetime.now().timestamp()
            if md < 0.5 and (now - _last_auto_llm) > 30:
                _last_auto_llm = now
                side = data.get("obstacle_side", "?")
                sio.start_background_task(
                    _run_llm_bg, _build_snap(),
                    event=f"ALERT: Obstacle {md:.2f}m on {side} side",
                    use_vision=True
                )
        except Exception as e:
            node.get_logger().warning(f"obs_cb: {e}")

    def obs_image_cb(msg):
        """Cache latest obstacle camera frame (JPEG base64) for vision LLM."""
        try:
            import cv2
            from cv_bridge import CvBridge
            bridge = CvBridge()
            cv_img = bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
            h, w   = cv_img.shape[:2]
            if max(h, w) > 480:
                scale  = 480 / max(h, w)
                cv_img = cv2.resize(cv_img, (int(w*scale), int(h*scale)))
            _, buf = cv2.imencode(".jpg", cv_img, [cv2.IMWRITE_JPEG_QUALITY, 70])
            b64    = base64.b64encode(buf.tobytes()).decode("utf-8")
            with _lock:
                _state["obs_image_b64"] = b64
        except Exception as e:
            node.get_logger().warning(f"obs_image_cb: {e}")

    node.create_subscription(Imu,    "/camera1/imu",      imu_cb,  sensor_qos)
    node.create_subscription(String, "/skeleton3d",       skel_cb, sensor_qos)
    node.create_subscription(String, "/obstacle_info",    obs_cb,  sensor_qos)
    try:
        from sensor_msgs.msg import Image as RosImage
        node.create_subscription(RosImage, "/camera2/color/image_raw",
                                  obs_image_cb, sensor_qos)
        node.get_logger().info("Vision LLM enabled: /camera2/color/image_raw")
    except Exception:
        node.get_logger().warning("Vision LLM: /camera2/color/image_raw unavailable")

    node.get_logger().info("Digital Twin live listener ready.")
    rclpy.spin(node)


# ── Demo mode (no ROS2 hardware) ───────────────────────────────────────────────
def _demo_mode():
    import time, math as m
    print("[demo] Simulating sensor data at 10 Hz...")
    t = 0.0
    while True:
        time.sleep(0.1)
        t += 0.1
        with _lock:
            _state["trunk_lean"]  = round(10 + 8 * m.sin(t * 0.3), 1)
            _state["gait_sym"]    = round(88 + 6 * m.sin(t * 0.5), 1)
            _state["sym_detail"]  = {"elbow": 90.0, "wrist": 85.0, "shoulder": 91.0}
            _state["min_dist"]    = round(1.2 + 0.6 * m.sin(t * 0.2), 2)
            _state["obs_flag"]    = 1 if _state["min_dist"] < 0.8 else 0
            _state["obs_side"]    = "center"
            _state["obs_grid"]    = {"left": 1.5, "center": _state["min_dist"], "right": 1.8}
            _state["speed"]       = round(0.7 + 0.3 * m.sin(t * 0.4), 2)
            _state["ros_ok"]      = True
            kpts = {
                "L_Shoulder": {"x": -0.2,  "y": -0.5+0.02*m.sin(t),  "z": 1.1,  "conf": 0.9},
                "R_Shoulder": {"x":  0.2,  "y": -0.5+0.02*m.sin(t),  "z": 1.1,  "conf": 0.9},
                "L_Elbow":    {"x": -0.3,  "y": -0.3+0.05*m.sin(t*2),"z": 1.05, "conf": 0.8},
                "R_Elbow":    {"x":  0.3,  "y": -0.3+0.05*m.cos(t*2),"z": 1.05, "conf": 0.8},
                "L_Wrist":    {"x": -0.35, "y": -0.1+0.06*m.sin(t*2),"z": 1.0,  "conf": 0.7},
                "R_Wrist":    {"x":  0.35, "y": -0.1+0.06*m.cos(t*2),"z": 1.0,  "conf": 0.7},
                "L_Hip":      {"x": -0.12, "y":  0.1, "z": 1.15, "conf": 0.8},
                "R_Hip":      {"x":  0.12, "y":  0.1, "z": 1.15, "conf": 0.8},
            }
            _state["keypoints"] = kpts
        v = _state["trunk_lean"]
        s = _state["gait_sym"]
        if v: _lean_hist.append(v)
        if s: _sym_hist.append(s)
        _emit_metrics()


# ── Snapshot + emit ────────────────────────────────────────────────────────────
KP_REMAP = {
    "L_Shoulder": "left_shoulder",  "R_Shoulder": "right_shoulder",
    "L_Elbow":    "left_elbow",     "R_Elbow":    "right_elbow",
    "L_Wrist":    "left_wrist",     "R_Wrist":    "right_wrist",
    "L_Hip":      "left_hip",       "R_Hip":      "right_hip",
}

def _remap_kpts(raw: dict) -> dict:
    out = {}
    for raw_name, js_name in KP_REMAP.items():
        v = raw.get(raw_name)
        if v and isinstance(v, dict) and v.get("z", 0) > 0:
            out[js_name] = [v["x"], v["y"], v["z"]]
        else:
            out[js_name] = None
    return out


def _build_snap() -> dict:
    with _lock:
        snap = dict(_state)
    snap["lean_ratio"] = _rolling_ratio(_lean_hist, LEAN_THRESH, above=True)
    snap["asym_ratio"] = _rolling_ratio(_sym_hist,  SYM_THRESH,  above=False)
    snap["keypoints"]  = _remap_kpts(snap.pop("keypoints", {}))
    snap.pop("obs_image_b64", None)   # never send raw image over SocketIO
    return snap


def _emit_metrics():
    sio.emit("metrics_update", _build_snap())

# ── LLM background task ────────────────────────────────────────────────────────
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
        "ax_mean":    0,
    }
    return obs_sum, imu_sum


def _run_llm_bg(snap, event=None, use_vision=False):
    from llm_client_live import ask_llm, build_analysis_prompt
    obs_sum, imu_sum = _build_obs_imu_dicts(snap)

    # ── Decide task ────────────────────────────────────────────────────────────
    # "Scene Analysis" button  OR  auto-alert with vision → scene task
    # "Generate Analysis" button (no vision flag)         → clinical task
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

    # ask_llm detects task="scene" or "clinical" from the prompt header
    result = ask_llm(prompt, obs_image_b64=obs_image_b64,
                     task="scene" if use_vision else "clinical")

    sio.emit("llm_result", {
        "analysis":   result,
        "timestamp":  datetime.datetime.now().strftime("%H:%M:%S"),
        "had_vision": obs_image_b64 is not None,
        "task":       "scene" if use_vision else "clinical",
    })


# ── Flask routes ───────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index_live2.html")

@app.route("/api/status")
def api_status():
    with _lock:
        return jsonify({"ros_ok": _state["ros_ok"], "mode": "live"})
    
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
    # ← ADD THIS: give Scene Analysis button a sentinel event so
    #   build_analysis_prompt sets task="scene" correctly
    event = body.get("event") or ("ALERT: manual scene analysis" if use_vision else None)
    sio.start_background_task(_run_llm_bg, snap,
                               event      = event,
                               use_vision = use_vision)
    return jsonify({"status": "queued"})


if __name__ == "__main__":
    print("=== Digital Twin Live — Jetson Orin Nano ===")
    print("Open browser:  http://<jetson-ip>:5050")
    print("Required topics: /skeleton3d  /obstacle_info  /camera1/imu")
    print("Optional topic:  /camera2/color/image_raw  (vision LLM)")
    threading.Thread(target=ros2_thread, daemon=True).start()
    sio.run(app, host="0.0.0.0", port=5050, debug=False)