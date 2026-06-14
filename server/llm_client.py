"""
llm_client.py — fixed for Jetson Ollama (CPU-only, old CUDA driver)
"""
import os, datetime, requests

BACKEND      = "auto"
OLLAMA_MODEL = "qwen2:1.5b"
DOCKER_HOST  = "172.22.246.107"
DOCKER_PORTS = [11434, 8090, 8080, 11435]
LOCAL_URL    = "http://localhost:11434/api/generate"

_discovered_url = None


def _find_ollama_url():
    for port in DOCKER_PORTS:
        try:
            r = requests.get(f"http://{DOCKER_HOST}:{port}/api/tags", timeout=3)
            if r.ok:
                print(f"[llm] Found Docker Ollama at port {port}")
                return f"http://{DOCKER_HOST}:{port}/api/generate"
        except Exception:
            pass
    try:
        r = requests.get("http://localhost:11434/api/tags", timeout=3)
        if r.ok:
            print("[llm] Found local Ollama at localhost:11434")
            return LOCAL_URL
    except Exception:
        pass
    return None


def _get_ollama_url():
    global _discovered_url
    if _discovered_url is None:
        _discovered_url = _find_ollama_url()
    return _discovered_url


def _call_ollama(url: str, prompt: str) -> str:
    payload = {
        "model":  OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {
            "num_predict": 300,
            "temperature": 0.7,
            "num_ctx":     1024,   # reduced to lower RAM use
            # Force CPU — avoids old CUDA driver crash on Jetson
            "num_gpu": 0,
        },
    }
    try:
        resp = requests.post(url, json=payload, timeout=240)
        if not resp.ok:
            try:    err = resp.json()
            except: err = resp.text[:300]
            # On 500 "llama runner terminated" → likely OOM or CUDA crash
            if "runner" in str(err):
                return ("Ollama 运行崩溃（可能是显存不足或CUDA驱动过旧）\n"
                        "解决方法：\n"
                        "  1. 强制CPU运行（已在请求中设置 num_gpu=0）\n"
                        "  2. 若仍崩溃，运行: OLLAMA_NUM_GPU=0 ollama serve\n"
                        "  3. 或换更小模型: ollama pull qwen2:1.5b")
            return f"Ollama HTTP {resp.status_code}: {err}"
        data = resp.json()
        text = data.get("response", "").strip()
        return text if text else f"Ollama 空响应: {data}"
    except requests.exceptions.ConnectionError as e:
        return f"连接失败 ({url}): {e}"
    except requests.exceptions.Timeout:
        return "Ollama 超时（CPU推理较慢，请等待或换更小模型）"
    except Exception as e:
        return f"Ollama 错误: {e}"


def ask_llm(prompt: str) -> str:
    if BACKEND == "claude":
        return _ask_claude(prompt)
    url = _get_ollama_url()
    if url is None:
        return "找不到 Ollama 服务（localhost:11434 无响应）"
    return _call_ollama(url, prompt)


def _ask_claude(prompt: str) -> str:
    key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not key:
        return "错误：请设置 ANTHROPIC_API_KEY 环境变量"
    try:
        import anthropic
        client = anthropic.Anthropic(api_key=key)
        msg = client.messages.create(
            model="claude-sonnet-4-5", max_tokens=600,
            messages=[{"role": "user", "content": prompt}])
        return msg.content[0].text
    except Exception as e:
        return f"Claude API 错误: {e}"


def build_analysis_prompt(obs_sum, imu_sum,
                           trunk_lean=None, gait_sym=None,
                           lean_ratio=None, asym_ratio=None,
                           event=None):
    ts = datetime.datetime.now().strftime("%H:%M:%S")
    def fmt(v, unit): return f"{v}{unit}" if v is not None else "暂无"
    ev = f"\n触发事件：{event}" if event else ""
    return f"""You are a rehabilitation engineer analysing walking-frame data for an adult. Maximum 160 words. Be specific and clinically useful.{ev}

会话统计：持续{imu_sum.get('duration_s','?')}秒，障碍物占{obs_sum.get('obstacle_pct','?')}%，最近{obs_sum.get('min_dist_ever','?')}m
躯干前倾：当前{fmt(trunk_lean,'°')}，会话{fmt(lean_ratio,'%时间>25°')}
步态对称：当前{fmt(gait_sym,'%')}，会话{fmt(asym_ratio,'%时间<85%')}

输出：
{ts} [评估]一句总结
[安全]障碍物风险一句
[建议1]具体改善
[建议2]具体改善
[建议关注]关键风险
 Reply in English."""


def test_connection():
    print(f"Testing Ollama  MODEL={OLLAMA_MODEL}")
    for port in [11434] + DOCKER_PORTS:
        host = "localhost" if port == 11434 else DOCKER_HOST
        try:
            r = requests.get(f"http://{host}:{port}/api/tags", timeout=3)
            if r.ok:
                models = [m["name"] for m in r.json().get("models", [])]
                print(f"  ✓ http://{host}:{port}  models={models}")
        except Exception as e:
            print(f"  ✗ http://{host}:{port}  {type(e).__name__}")


if __name__ == "__main__":
    test_connection()

# """
# llm_client.py — Digital Twin LLM backend
# ==========================================
# Supports:
#   - Ollama (local, CPU/GPU) for text-only analysis
#   - Claude API for text + vision analysis (obstacle camera image)

# Vision analysis (Claude only):
#   When an obstacle camera image is available, Claude will describe:
#     - What objects / hazards are ahead
#     - Ground surface type (smooth, uneven, wet, step, ramp)
#     - Whether it is safe to proceed
#   This is genuinely useful for walker/rollator safety — a depth sensor
#   gives distance but not *what* the object is. Vision fills that gap.

# Usage:
#   from llm_client import ask_llm, build_analysis_prompt
# """

# import os, datetime, requests, base64

# # ── Backend selection ──────────────────────────────────────────────────────────
# # "auto"   → try Ollama first (fast, local), fall back message if unavailable
# # "claude" → always use Claude API (requires ANTHROPIC_API_KEY)
# # "ollama" → always use Ollama
# BACKEND      = "auto"
# OLLAMA_MODEL = "qwen2:1.5b"
# DOCKER_HOST  = "172.22.246.107"
# DOCKER_PORTS = [11434, 8090, 8080, 11435]
# LOCAL_URL    = "http://localhost:11434/api/generate"

# _discovered_url = None


# # ── Ollama discovery ───────────────────────────────────────────────────────────
# def _find_ollama_url():
#     for port in DOCKER_PORTS:
#         try:
#             r = requests.get(f"http://{DOCKER_HOST}:{port}/api/tags", timeout=3)
#             if r.ok:
#                 print(f"[llm] Ollama found at Docker port {port}")
#                 return f"http://{DOCKER_HOST}:{port}/api/generate"
#         except Exception:
#             pass
#     try:
#         r = requests.get("http://localhost:11434/api/tags", timeout=3)
#         if r.ok:
#             print("[llm] Ollama found at localhost:11434")
#             return LOCAL_URL
#     except Exception:
#         pass
#     return None


# def _get_ollama_url():
#     global _discovered_url
#     if _discovered_url is None:
#         _discovered_url = _find_ollama_url()
#     return _discovered_url


# # ── Ollama call (text only) ────────────────────────────────────────────────────
# def _call_ollama(url: str, prompt: str) -> str:
#     payload = {
#         "model":  OLLAMA_MODEL,
#         "prompt": prompt,
#         "stream": False,
#         "options": {
#             "num_predict": 200,
#             "temperature": 0.7,
#             "num_ctx":     1024,
#             "num_gpu":     0,    # Force CPU — avoids old CUDA driver crash on Jetson
#         },
#     }
#     try:
#         resp = requests.post(url, json=payload, timeout=240)
#         if not resp.ok:
#             try:    err = resp.json()
#             except: err = resp.text[:300]
#             if "runner" in str(err):
#                 return ("Ollama crashed (likely OOM or old CUDA driver).\n"
#                         "Fix: run with OLLAMA_NUM_GPU=0 ollama serve\n"
#                         "Or switch to a smaller model: ollama pull qwen2:1.5b")
#             return f"Ollama HTTP {resp.status_code}: {err}"
#         data = resp.json()
#         text = data.get("response", "").strip()
#         return text if text else f"Ollama empty response: {data}"
#     except requests.exceptions.ConnectionError as e:
#         return f"Connection failed ({url}): {e}"
#     except requests.exceptions.Timeout:
#         return "Ollama timeout (CPU inference is slow — try a smaller model)"
#     except Exception as e:
#         return f"Ollama error: {e}"


# # ── Claude API call (text + optional vision) ────────────────────────────────────
# def _ask_claude(prompt: str, obs_image_b64: str = None) -> str:
#     """
#     Call Claude API.
#     If obs_image_b64 is provided (JPEG base64 string), it is sent alongside
#     the text prompt as a vision message — Claude will describe what it sees
#     in the obstacle camera (objects, ground type, hazards).
#     """
#     key = os.environ.get("ANTHROPIC_API_KEY", "")
#     if not key:
#         return "Error: set ANTHROPIC_API_KEY environment variable"
#     try:
#         import anthropic
#         client = anthropic.Anthropic(api_key=key)

#         # Build message content
#         content = []
#         if obs_image_b64:
#             content.append({
#                 "type": "image",
#                 "source": {
#                     "type":       "base64",
#                     "media_type": "image/jpeg",
#                     "data":       obs_image_b64,
#                 },
#             })
#             content.append({
#                 "type": "text",
#                 "text": (
#                     "This is a live frame from the forward-facing obstacle camera "
#                     "mounted on an elderly person's walking frame. "
#                     "Before the gait analysis below, briefly describe (2–3 sentences): "
#                     "what objects or hazards are visible ahead, the ground surface type "
#                     "(smooth floor, carpet, uneven pavement, step, ramp, wet surface), "
#                     "and whether the path appears clear or obstructed.\n\n"
#                     + prompt
#                 ),
#             })
#         else:
#             content.append({"type": "text", "text": prompt})

#         msg = client.messages.create(
#             model      = "claude-sonnet-4-20250514",
#             max_tokens = 600,
#             messages   = [{"role": "user", "content": content}],
#         )
#         return msg.content[0].text
#     except Exception as e:
#         return f"Claude API error: {e}"


# # ── Public API ─────────────────────────────────────────────────────────────────
# def ask_llm(prompt: str, obs_image_b64: str = None) -> str:
#     """
#     Route to appropriate backend.
#     obs_image_b64: base64 JPEG string from obstacle camera (optional).
#                    Only Claude can use vision; Ollama will ignore it.
#     """
#     if BACKEND == "claude":
#         return _ask_claude(prompt, obs_image_b64=obs_image_b64)

#     # Auto: use Ollama for text, fall back to Claude for vision if key available
#     if obs_image_b64 and os.environ.get("ANTHROPIC_API_KEY"):
#         return _ask_claude(prompt, obs_image_b64=obs_image_b64)

#     url = _get_ollama_url()
#     if url is None:
#         return "Ollama service not found (localhost:11434 not responding)"
#     # Ollama: vision not supported, run text-only
#     return _call_ollama(url, prompt)


# # ── Prompt builder ─────────────────────────────────────────────────────────────
# def build_analysis_prompt(obs_sum, imu_sum,
#                            trunk_lean=None, gait_sym=None,
#                            sym_detail=None, lean_ratio=None,
#                            asym_ratio=None, event=None):
#     """
#     Build a concise English analysis prompt for the LLM.
#     sym_detail: dict with elbow/wrist/shoulder symmetry scores (optional).
#     """
#     ts  = datetime.datetime.now().strftime("%H:%M:%S")
#     sym_detail = sym_detail or {}

#     def fmt(v, unit="", fallback="N/A"):
#         return f"{v}{unit}" if v is not None else fallback

#     ev_line   = f"\nTRIGGERING EVENT: {event}" if event else ""
#     sym_break = ""
#     if sym_detail:
#         parts = [f"{k}: {v}%" for k, v in sym_detail.items()]
#         sym_break = f"\n  Components — {', '.join(parts)}"

#     obs_grid = obs_sum.get("obs_grid", {})
#     grid_str = ""
#     if obs_grid:
#         grid_str = (f"\n  Grid — L: {obs_grid.get('left', '?')}m  "
#                     f"C: {obs_grid.get('center', '?')}m  "
#                     f"R: {obs_grid.get('right', '?')}m  "
#                     f"(nearest side: {obs_sum.get('obs_side', '?')})")

#     return f"""You are a rehabilitation engineer analysing walking-frame data for an older adult. 
# Reply in English. Maximum 160 words. Be specific and clinically useful.{ev_line}

# SESSION DATA ({ts}):
#   Duration: {fmt(imu_sum.get('duration_s'), 's')}
#   Obstacle: {fmt(obs_sum.get('min_dist_ever'), 'm')} nearest, {fmt(obs_sum.get('obstacle_pct'), '%')} of time flagged{grid_str}

# BIOMECHANICS:
#   Trunk lean:  current {fmt(trunk_lean, '°')}, session {fmt(lean_ratio, '% of time >25°')}
#   Gait symmetry: current {fmt(gait_sym, '%')}, session {fmt(asym_ratio, '% of time <85%')}{sym_break}

# OUTPUT FORMAT (use these exact labels):
# [Assessment] One sentence overall summary.
# [Safety] Obstacle risk in one sentence.
# [Advice 1] Specific actionable improvement.
# [Advice 2] Specific actionable improvement.
# [Watch] Key risk to monitor."""


# # ── Connection test ────────────────────────────────────────────────────────────
# def test_connection():
#     print(f"Testing Ollama connection — model: {OLLAMA_MODEL}")
#     for port in [11434] + DOCKER_PORTS:
#         host = "localhost" if port == 11434 else DOCKER_HOST
#         try:
#             r = requests.get(f"http://{host}:{port}/api/tags", timeout=3)
#             if r.ok:
#                 models = [m["name"] for m in r.json().get("models", [])]
#                 print(f"  ✓ http://{host}:{port}  models={models}")
#         except Exception as e:
#             print(f"  ✗ http://{host}:{port}  {type(e).__name__}")


# if __name__ == "__main__":
#     test_connection()