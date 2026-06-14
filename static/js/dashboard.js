/**
 * dashboard.js — metrics cards + LLM analysis panel
 */

// ── Metric card helpers ───────────────────────────────────
function setMetric(id, value, unit, status) {
  const el = document.getElementById(id);
  if (!el) return;
  el.textContent = value !== null && value !== undefined
    ? `${value}${unit}`
    : "--";
  el.className = "metric-value " + (status || "");
}

function setNorm(id, text, isWarn) {
  const el = document.getElementById(id);
  if (!el) return;
  el.textContent = text;
}

// ── Fetch metrics for a given frame ──────────────────────
let _lastTrunk = null, _lastSym = null;

window.fetchMetrics = function(frameIdx) {
  fetch(`/api/metrics?frame=${frameIdx}`)
    .then(r => r.json())
    .then(m => {
      // Trunk lean
      const trunk = m.trunk_lean;
      _lastTrunk = trunk;
      if (trunk !== null) {
        const status = trunk > 25 ? "warn" : trunk > 18 ? "caution" : "ok";
        setMetric("val-trunk", trunk.toFixed(1), "°", status);
        const normEl = document.getElementById("norm-trunk");
        if (normEl) normEl.textContent = "normal <25°";
      } else {
        setMetric("val-trunk", "--", "", "");
      }

      // Speed (from IMU ax approximation)
      const speed = m.speed;
      const speedStatus = speed > 1.2 ? "warn" : speed > 0.3 ? "ok" : "caution";
      setMetric("val-speed", speed.toFixed(1), " m/s", speedStatus);
      const normSpeed = document.getElementById("norm-speed");
      if (normSpeed) normSpeed.textContent = speed > 1.2 ? "quick" : speed < 0.2 ? "slow" : "normal";

      // Obstacle distance
      const dist = m.min_dist;
      const distStatus = dist < 0.5 ? "warn" : dist < 1.0 ? "caution" : "ok";
      setMetric("val-dist", dist.toFixed(1), " m", distStatus);
      const warnEl = document.getElementById("warn-dist");
      if (warnEl) {
        if (dist < 0.5) warnEl.textContent = "⚠ too close";
        else if (dist < 1.0) warnEl.textContent = "⚠ Attention";
        else warnEl.textContent = "";
      }

      // Gait symmetry
      const sym = m.gait_sym;
      _lastSym = sym;
      if (sym !== null) {
        const symStatus = sym > 85 ? "ok" : sym > 70 ? "caution" : "warn";
        setMetric("val-sym", sym.toFixed(0), "%", symStatus);
        const normSym = document.getElementById("norm-sym");
        if (normSym) normSym.textContent = sym > 85 ? "good" : sym > 70 ? "average" : "attention";
      } else {
        setMetric("val-sym", "--", "", "");
      }

      // Auto-trigger LLM if obstacle is very close
      if (dist < 0.5 && !_llmPending) {
        triggerLLM(`Nearest obstacle distance is ${dist.toFixed(2)} m，direction：${m.obs_side}`);
      }
    })
    .catch(err => console.warn("metrics fetch error:", err));
};

// ── LLM Panel ────────────────────────────────────────────
let _llmPending = false;
let _lastAutoTrigger = 0;

function triggerLLM(event) {
  const now = Date.now();
  if (_llmPending || (now - _lastAutoTrigger) < 30000) return;  // 30s cooldown
  _lastAutoTrigger = now;
  runLLM(event);
}

function runLLM(event) {
  if (_llmPending) return;
  _llmPending = true;

  const btn = document.getElementById("btn-llm");
  const out  = document.getElementById("llm-output");

  btn.disabled = true;
  out.innerHTML = `
    <div class="llm-loading">
      <div class="spinner"></div>
      <span>AI Analyzing…</span>
    </div>`;

  fetch("/api/llm_analysis", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      trunk_lean: _lastTrunk,
      gait_sym:   _lastSym,
      event:      event || null,
    }),
  })
    .then(r => r.json())
    .then(d => {
      const ts   = d.timestamp || new Date().toLocaleTimeString("zh-CN");
      const text = d.analysis  || "（No response）";
      out.innerHTML = `
        <div class="llm-timestamp">${ts}</div>
        <div class="llm-text">${escapeHtml(text)}</div>`;
    })
    .catch(e => {
      out.innerHTML = `<div class="llm-text" style="color:#e05252">LLM Request failure: ${e}</div>`;
    })
    .finally(() => {
      _llmPending = false;
      btn.disabled = false;
    });
}

document.getElementById("btn-llm").addEventListener("click", () => runLLM(null));

// ── Utility ───────────────────────────────────────────────
function escapeHtml(s) {
  return s.replace(/&/g, "&amp;")
          .replace(/</g, "&lt;")
          .replace(/>/g, "&gt;")
          .replace(/\n/g, "<br>");
}

// ── Initial metrics fetch ─────────────────────────────────
window.fetchMetrics(0);
