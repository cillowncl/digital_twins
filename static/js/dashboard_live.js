
/**
 * dashboard_live.js  —  SocketIO-driven metrics + LLM panel (English, enhanced)
 *
 * Changes:
 *  - updateDist() now shows left/center/right zone distances + direction arrow
 *  - Vision LLM button fetches /api/obs_image then triggers scene analysis
 *  - English labels throughout
 *  - llm_result handler shows "📷 Vision" tag when image was used
 */

const socket = io();

socket.on("connect",    () => setBadge("conn-badge", "Connected",    "green"));
socket.on("disconnect", () => setBadge("conn-badge", "Disconnected", "red"));

// ── Live metrics (fires on every skeleton frame, ~15 fps) ─────────
socket.on("metrics_update", (m) => {
  if (window.updateSkeleton) window.updateSkeleton(m.keypoints || null);

  // Trunk lean: ok <18°, caution 18–25°, warn >25°
  setCard("val-trunk", m.trunk_lean, "°", 18, 25,
          ["ok", "caution", "warn"], "norm-trunk",
          m.trunk_lean == null ? "--"
          : m.trunk_lean < 18  ? "Good"
          : m.trunk_lean < 25  ? "Moderate"
          : "Excessive");

  // Speed: caution <0.2, ok 0.2–1.2, warn >1.2
  setCard("val-speed", m.speed, " m/s", 0.2, 1.2,
          ["caution", "ok", "warn"], "norm-speed",
          m.speed == null    ? "--"
          : m.speed < 0.2   ? "Too slow"
          : m.speed > 1.2   ? "Too fast"
          : "Normal");

  // Gait symmetry: ok >85%, caution 70–85%, warn <70%
  setCardReverse("val-sym", m.gait_sym, "%", 85, 70,
          "norm-sym",
          m.gait_sym == null  ? "--"
          : m.gait_sym > 85  ? "Good"
          : m.gait_sym > 70  ? "Moderate"
          : "Asymmetric");

  setSubStat("sub-lean", m.lean_ratio,
             m.lean_ratio != null ? `% of session lean >25°` : "");
  setSubStat("sub-asym", m.asym_ratio,
             m.asym_ratio != null ? `% of session asym <85%` : "");

  // updateDist(m.min_dist, m.obs_side, m.left_dist, m.center_dist, m.right_dist);
  const og = m.obs_grid || {};
  updateDist(m.min_dist, m.obs_side, og.left, og.center, og.right);
});

// ── Obstacle update (independent of skeleton, ~10 fps) ───────────
socket.on("obs_update", (m) => {
  // updateDist(m.min_dist, m.obs_side, m.left_dist, m.center_dist, m.right_dist);
  const og = m.obs_grid || {};
  updateDist(m.min_dist, m.obs_side, og.left, og.center, og.right);
});

// ── Obstacle distance + direction rendering ───────────────────────
function distColor(d) {
  if (d == null || d > 9) return "";
  return d < 0.5 ? "warn" : d < 1.0 ? "caution" : "ok";
}

function updateDist(d, side, L, C, R) {
  const distEl  = document.getElementById("val-dist");
  const warnEl  = document.getElementById("warn-dist");
  const arrowEl = document.getElementById("dir-arrow");
  const labelEl = document.getElementById("dir-label");

  if (distEl) {
    distEl.textContent = d != null && d < 9.9 ? `${parseFloat(d).toFixed(1)} m` : "--";
    distEl.className   = "metric-value " + distColor(d);
  }
  if (warnEl) {
    warnEl.textContent = d < 0.5 ? "⚠ Too close" : d < 1.0 ? "⚠ Caution" : "";
  }

  // Direction arrow
  const arrows = { left: "←", center: "↑", right: "→", unknown: "·" };
  const labels = { left: "Left", center: "Centre", right: "Right", unknown: "--" };
  if (arrowEl) {
    arrowEl.textContent = arrows[side] || "·";
    arrowEl.style.color = d < 0.5 ? "var(--warn)" : d < 1.0 ? "var(--caution)" : "var(--muted)";
  }
  if (labelEl) {
    labelEl.textContent = side && side !== "unknown"
      ? `${labels[side] || side}  (${d < 9.9 ? d.toFixed(1)+"m" : "--"})`
      : "--";
  }

  // Zone boxes
  updateZone("zone-left",   "dist-left",   L,    side === "left");
  updateZone("zone-center", "dist-center", C,    side === "center");
  updateZone("zone-right",  "dist-right",  R,    side === "right");
}

function updateZone(zoneId, valId, dist, isNearest) {
  const zone = document.getElementById(zoneId);
  const val  = document.getElementById(valId);
  if (!zone || !val) return;
  val.textContent = dist != null && dist < 9.9 ? `${dist.toFixed(1)}m` : "--";
  val.className   = "obs-zone-val " + distColor(dist);
  zone.className  = "obs-zone" + (isNearest ? " nearest" : "");
}

// ── LLM result ────────────────────────────────────────────────────
socket.on("llm_result", (d) => {
  showLLM(d.analysis, d.timestamp, d.used_vision);
  setLLMBusy(false);
});

// ── Manual text analysis ──────────────────────────────────────────
let _llmBusy = false;

document.getElementById("btn-llm").addEventListener("click", () => {
  
  setLLMError("Generate Analysis temporarily disabled. Use Scene Analysis.");
  return;
  // if (_llmBusy) return;
  setLLMBusy(true);
  setLLMLoading("Running AI analysis…");

  fetch("/api/llm_analysis", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({ use_vision: false }),
  })
  .then(r => r.json())
  .then(d => {
    if (d.status === "queued") {
      // Result arrives via socket.on("llm_result")
    } else if (d.analysis) {
      showLLM(d.analysis, d.timestamp, false);
      setLLMBusy(false);
    }
  })
  .catch(e => {
    setLLMError(`Error: ${e}`);
    setLLMBusy(false);
  });
});

// ── Vision scene analysis ─────────────────────────────────────────
document.getElementById("btn-vision").addEventListener("click", () => {
  if (_llmBusy) return;
  setLLMBusy(true);
  setLLMLoading("Capturing obstacle camera image…");

  // First fetch the latest camera2 image to show it
  fetch("/api/obs_image")
    .then(r => r.json())
    .then(imgData => {
      if (imgData.error) {
        setLLMError("No camera image available yet. Is camera2 streaming?");
        setLLMBusy(false);
        return;
      }

      // Show image in modal
      const modal = document.getElementById("obs-modal");
      const img   = document.getElementById("obs-modal-img");
      img.src     = "data:image/jpeg;base64," + imgData.image_b64;
      modal.classList.add("open");

      // Then run vision LLM
      setLLMLoading("Sending image to AI for scene analysis…");
      return fetch("/api/llm_analysis", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({ use_vision: true }),
      });
    })
    .then(r => r && r.json())
    .then(d => {
      if (d && d.status === "queued") {
        // Result arrives via socket.on("llm_result")
      } else if (d && d.analysis) {
        showLLM(d.analysis, d.timestamp, true);
        setLLMBusy(false);
      }
    })
    .catch(e => {
      setLLMError(`Vision error: ${e}`);
      setLLMBusy(false);
    });
});

// Close modal
document.getElementById("obs-modal-close").addEventListener("click", () => {
  document.getElementById("obs-modal").classList.remove("open");
});
document.getElementById("obs-modal").addEventListener("click", (e) => {
  if (e.target === e.currentTarget)
    e.currentTarget.classList.remove("open");
});

// ── Helpers ───────────────────────────────────────────────────────
function setCard(valId, value, unit, thresh1, thresh2, classes, normId, normText) {
  const el = document.getElementById(valId);
  if (!el) return;
  if (value == null) { el.textContent = "--"; el.className = "metric-value"; }
  else {
    el.textContent = `${parseFloat(value).toFixed(1)}${unit}`;
    el.className   = "metric-value " + (
      value <= thresh1 ? classes[0] :
      value <= thresh2 ? classes[1] : classes[2]
    );
  }
  const ne = document.getElementById(normId);
  if (ne) ne.textContent = normText;
}

// Reverse threshold logic (higher = better, e.g. symmetry %)
function setCardReverse(valId, value, unit, thresh1, thresh2, normId, normText) {
  const el = document.getElementById(valId);
  if (!el) return;
  if (value == null) { el.textContent = "--"; el.className = "metric-value"; }
  else {
    el.textContent = `${parseFloat(value).toFixed(0)}${unit}`;
    el.className   = "metric-value " + (
      value >= thresh1 ? "ok" :
      value >= thresh2 ? "caution" : "warn"
    );
  }
  const ne = document.getElementById(normId);
  if (ne) ne.textContent = normText;
}

function setSubStat(id, value, label) {
  const el = document.getElementById(id);
  if (!el) return;
  el.textContent = value != null ? `${parseFloat(value).toFixed(0)}${label}` : "";
}

function showLLM(text, ts, usedVision) {
  const out = document.getElementById("llm-output");
  if (!out) return;
  const visionTag = usedVision
    ? `<div class="llm-vision-tag">📷 Vision-enhanced analysis</div>`
    : "";
  out.innerHTML = `
    <div class="llm-timestamp">${esc(ts || "")}</div>
    ${visionTag}
    <div class="llm-text">${esc(text)}</div>`;
}

function setLLMLoading(msg) {
  const out = document.getElementById("llm-output");
  if (out) out.innerHTML = `
    <div class="llm-loading">
      <div class="spinner"></div>
      <span>${esc(msg)}</span>
    </div>`;
}

function setLLMError(msg) {
  const out = document.getElementById("llm-output");
  if (out) out.innerHTML = `<div class="llm-text" style="color:var(--warn)">${esc(msg)}</div>`;
}

function setLLMBusy(busy) {
  _llmBusy = busy;
  ["btn-llm","btn-vision"].forEach(id => {
    const b = document.getElementById(id);
    if (b) b.disabled = busy;
  });
}

function setBadge(id, text, color) {
  const el = document.getElementById(id);
  if (!el) return;
  el.textContent = text;
  el.className   = `badge badge-${color}`;
}

function esc(s) {
  return (s || "")
    .replace(/&/g,"&amp;").replace(/</g,"&lt;")
    .replace(/>/g,"&gt;").replace(/\n/g,"<br>");
}