"""
llm_client_live.py  —  Jetson side
Calls the remote VLM server instead of local llama.cpp.

Set REMOTE_VLM_URL to your server's address, e.g.:
  export REMOTE_VLM_URL="http://192.168.1.100:8080"
or just edit the default below.
"""

from __future__ import annotations
import json, logging, os, time
from typing import Optional
import requests

log = logging.getLogger(__name__)

# ── Remote server address ─────────────────────────────────────────────────────
# Override with env var:  export REMOTE_VLM_URL="http://<server-ip>:8080"
REMOTE_VLM_URL = os.environ.get("REMOTE_VLM_URL", "http://172.22.100.35:8080")
TIMEOUT = 60  # seconds


# ═══════════════════════════════════════════════════════════════════════════════
#  SCENE ANALYSIS  (vision)
# ═══════════════════════════════════════════════════════════════════════════════

def run_scene_analysis(image_b64: str,
                       obs_side:  str   = "center",
                       min_dist:  float = 9.99) -> str:
    if not image_b64:
        return "No camera image available for scene analysis."

    try:
        resp = requests.post(
            f"{REMOTE_VLM_URL}/analyze",
            json={
                "image_b64": image_b64,
                "task":      "scene",
                "obs_side":  obs_side,
                "min_dist":  min_dist,
            },
            timeout=TIMEOUT,
        )
        resp.raise_for_status()
        data   = resp.json()
        raw    = data.get("result", "")
        elapsed = data.get("elapsed", 0)
        log.info(f"[vlm] scene analysis done in {elapsed}s")

    except requests.exceptions.ConnectionError:
        return f"[ERROR] VLM server not reachable at {REMOTE_VLM_URL}"
    except Exception as exc:
        return f"[ERROR] {exc}"

    # Parse structured output
    lines = {}
    for ln in raw.splitlines():
        if ":" in ln:
            k, v = ln.split(":", 1)
            lines[k.strip().upper()] = v.strip()

    obstacle = lines.get("OBSTACLE", raw[:60] if raw else "Unknown")
    ground   = lines.get("GROUND",   "Unknown")
    risk     = lines.get("RISK",     "UNKNOWN").upper()
    colour   = {"HIGH": "🔴", "MEDIUM": "🟡", "LOW": "🟢"}.get(risk, "⚪")

    return (
        f"{colour} RISK: {risk}\n"
        f"Obstacle: {obstacle}\n"
        f"Ground condition: {ground}\n"
        f"Distance: {min_dist:.2f} m  ({obs_side} side)"
    )


# ═══════════════════════════════════════════════════════════════════════════════
#  CLINICAL ANALYSIS  (text only — still sent to remote server for consistency,
#  but no image required; can also run locally with a tiny text model if needed)
# ═══════════════════════════════════════════════════════════════════════════════

_CLINICAL_SYSTEM = (
    "Physiotherapy assistant. Reply max 60 words:\n"
    "POSTURE: <1 sentence>\n"
    "SYMMETRY: <1 sentence>\n"
    "RECOMMEND: <1 action>"
)


def _build_clinical_text(trunk_lean, gait_sym, sym_detail,
                          lean_ratio, asym_ratio, speed, min_dist, obs_side):
    def fmt(v, unit="", dp=1):
        return f"{v:.{dp}f}{unit}" if v is not None else "N/A"

    detail_str = ""
    if sym_detail:
        parts = [f"{k}={v:.0f}%" for k, v in sym_detail.items()]
        detail_str = f"  Component breakdown: {', '.join(parts)}."

    return (
        f"Walking-aid session summary (last ~20 s):\n"
        f"  Trunk forward lean : {fmt(trunk_lean,'°')}  "
        f"(threshold >25° = abnormal; {fmt(lean_ratio,'%',0)} of frames exceeded)\n"
        f"  Arm-swing symmetry : {fmt(gait_sym,'%')}  "
        f"(threshold <85% = asymmetric; {fmt(asym_ratio,'%',0)} of frames below){detail_str}\n"
        f"  Walker speed       : {fmt(speed,' m/s')}\n"
        f"  Nearest obstacle   : {fmt(min_dist,' m')} ({obs_side} side)\n\n"
        "Please provide your clinical summary."
    )


def run_clinical_analysis(trunk_lean, gait_sym, sym_detail,
                           lean_ratio, asym_ratio,
                           speed=0.0, min_dist=9.99, obs_side="none") -> str:
    """
    Clinical analysis — text only, no image.
    Sent to remote server as a text-only prompt (no image_b64).
    The server will use the VLM in text-only mode (or a text model if configured).

    Alternatively, keep this local with a small text model.
    """
    prompt = _CLINICAL_SYSTEM + "\n\n" + _build_clinical_text(
        trunk_lean, gait_sym, sym_detail,
        lean_ratio, asym_ratio, speed, min_dist, obs_side
    )

    # Send a 1x1 white pixel as dummy image so the endpoint stays uniform.
    # The VLM will ignore it since the prompt has no image reference.
    import base64
    _DUMMY_IMG = (
        "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAgGBgcGBQgHBwcJCQgKDBQNDAsLDBkSEw8U"
        "HRofHh0aHBwgJC4nICIsIxwcKDcpLDAxNDQ0Hyc5PTgyPC4zNDL/2wBDAQkJCQwLDBgN"
        "DRgyIRwhMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIy"
        "MjL/wAARCAABAAEDASIAAhEBAxEB/8QAFAABAAAAAAAAAAAAAAAAAAAACf/EABQQAQAAAAAA"
        "AAAAAAAAAAAAAAD/xAAUAQEAAAAAAAAAAAAAAAAAAAAA/8QAFBEBAAAAAAAAAAAAAAAAAAAAAP/"
        "aAAwDAQACEQMRAD8AJQAB/9k="
    )

    try:
        resp = requests.post(
            f"{REMOTE_VLM_URL}/analyze",
            json={
                "image_b64": _DUMMY_IMG,
                "task":      "clinical",
                "prompt":    prompt,
            },
            timeout=TIMEOUT,
        )
        resp.raise_for_status()
        return resp.json().get("result", "[no response]")
    except requests.exceptions.ConnectionError:
        return f"[ERROR] VLM server not reachable at {REMOTE_VLM_URL}"
    except Exception as exc:
        return f"[ERROR] {exc}"


# ═══════════════════════════════════════════════════════════════════════════════
#  PUBLIC API  —  unchanged interface, called from app_live_3d.py
# ═══════════════════════════════════════════════════════════════════════════════

def ask_llm(prompt: str,
            obs_image_b64: Optional[str] = None,
            task: str = "clinical") -> str:

    for line in prompt.splitlines():
        if line.startswith("task||"):
            task = line.split("||", 1)[1].strip()
            break

    if task == "scene" and obs_image_b64:
        obs_side = "center"
        min_dist = 9.99
        for line in prompt.splitlines():
            if "obs_side||" in line:
                obs_side = line.split("||", 1)[1].strip()
            if "min_dist||" in line:
                try:
                    min_dist = float(line.split("||", 1)[1].strip())
                except ValueError:
                    pass
        return run_scene_analysis(obs_image_b64, obs_side, min_dist)

    fields = {}
    for line in prompt.splitlines():
        if "||" in line:
            k, v = line.split("||", 1)
            fields[k.strip()] = v.strip()

    def flt(key):
        return float(fields[key]) if key in fields and fields[key] != "None" else None

    return run_clinical_analysis(
        trunk_lean = flt("trunk_lean"),
        gait_sym   = flt("gait_sym"),
        sym_detail = json.loads(fields.get("sym_detail", "{}")),
        lean_ratio = flt("lean_ratio"),
        asym_ratio = flt("asym_ratio"),
        speed      = flt("speed") or 0.0,
        min_dist   = flt("min_dist") or 9.99,
        obs_side   = fields.get("obs_side", "none"),
    )


def build_analysis_prompt(obs_sum, imu_sum,
                           trunk_lean=None, gait_sym=None, sym_detail=None,
                           lean_ratio=None, asym_ratio=None, event=None) -> str:
    task     = "scene" if event else "clinical"
    min_dist = float(obs_sum.get("min_dist_ever", 9.99))
    obs_side = str(obs_sum.get("obs_side", "none"))

    lines = [
        f"task||{task}",
        f"trunk_lean||{trunk_lean}",
        f"gait_sym||{gait_sym}",
        f"sym_detail||{json.dumps(sym_detail or {})}",
        f"lean_ratio||{lean_ratio}",
        f"asym_ratio||{asym_ratio}",
        f"speed||{imu_sum.get('duration_s', 0)}",
        f"min_dist||{min_dist}",
        f"obs_side||{obs_side}",
        f"event||{event or ''}",
    ]
    return "\n".join(lines)