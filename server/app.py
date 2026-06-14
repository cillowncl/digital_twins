from flask import Flask, jsonify, render_template, request
from data_loader import load_session, pose_frames_json, session_stats, obs_summary, imu_summary
from llm_client import ask_llm, build_analysis_prompt
import datetime, math

app = Flask(__name__, template_folder="../templates", static_folder="../static")

# ── Load on startup ───────────────────────────────────────
_pose, _obs, _imu = load_session("s05")
_frames    = pose_frames_json(_pose)
_stats     = session_stats(_frames)        # lean_ratio, asym_ratio, etc.
_obs_sum   = obs_summary(_obs)
_imu_sum   = imu_summary(_imu)
_speed_arr = _imu_sum.pop("_speed_series", [])
_obs_df    = _obs.reset_index(drop=True)
_imu_df    = _imu.reset_index(drop=True)

print(f"[app] frames={len(_frames)}  obs={len(_obs_df)}  imu={len(_imu_df)}")
print(f"[app] session_stats={_stats}")

# ── Pages ─────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")

# ── Data endpoints ────────────────────────────────────────
@app.route("/api/pose_frames")
def api_pose_frames():
    s = int(request.args.get("start", 0))
    e = int(request.args.get("end",   len(_frames)))
    return jsonify(_frames[s:e])

@app.route("/api/total_frames")
def api_total_frames():
    return jsonify({"total": len(_frames)})

@app.route("/api/obs")
def api_obs():
    return jsonify(_obs_sum)

@app.route("/api/imu")
def api_imu():
    return jsonify(_imu_sum)

@app.route("/api/session_stats")
def api_session_stats():
    return jsonify(_stats)


def _safe(v, dec=2):
    if v is None: return None
    try:
        f = float(v)
        return None if (math.isnan(f) or math.isinf(f)) else round(f, dec)
    except: return None


@app.route("/api/metrics")
def api_metrics():
    idx = min(max(int(request.args.get("frame", 0)), 0), len(_frames) - 1)
    frame = _frames[idx]
    ft    = frame["t"]

    # Nearest obstacle row
    if len(_obs_df):
        oi      = (_obs_df["t"] - ft).abs().idxmin()
        orow    = _obs_df.iloc[oi]
        min_dist = _safe(orow["min_dist"])
        obs_flag = int(orow["obstacle_flag"]) if min_dist is not None else 0
        obs_side = str(orow["obstacle_side"])
    else:
        min_dist, obs_flag, obs_side = None, 0, "unknown"

    # Nearest IMU speed
    speed = None
    if len(_imu_df) and _speed_arr:
        ii    = (_imu_df["t"] - ft).abs().idxmin()
        if ii < len(_speed_arr):
            speed = _safe(_speed_arr[ii])

    return jsonify({
        "trunk_lean": _safe(frame.get("trunk_lean"), 1),
        "gait_sym":   _safe(frame.get("gait_sym"),   1),
        "min_dist":   min_dist,
        "obs_flag":   obs_flag,
        "obs_side":   obs_side,
        "speed":      speed,
        "t":          round(ft, 2),
    })


# ── LLM ───────────────────────────────────────────────────
@app.route("/api/llm_analysis", methods=["POST"])
def api_llm():
    body = request.get_json(silent=True) or {}
    prompt = build_analysis_prompt(
        _obs_sum, _imu_sum,
        trunk_lean  = body.get("trunk_lean"),
        gait_sym    = body.get("gait_sym"),
        lean_ratio  = _stats.get("lean_ratio"),
        asym_ratio  = _stats.get("asym_ratio"),
        event       = body.get("event"),
    )
    result = ask_llm(prompt)
    ts = datetime.datetime.now().strftime("%H:%M:%S")
    return jsonify({"analysis": result, "timestamp": ts})


if __name__ == "__main__":
    app.run(debug=True, port=5050)