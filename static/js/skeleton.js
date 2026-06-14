/**
 * skeleton.js  —  2D canvas stick-figure renderer
 * Draws upper body from 3D keypoints projected to canvas,
 * plus a simple rollator cart at the bottom.
 */

const BONES_UPPER = [
  ["left_shoulder",  "right_shoulder"],
  ["left_shoulder",  "left_elbow"],
  ["left_elbow",     "left_wrist"],
  ["right_shoulder", "right_elbow"],
  ["right_elbow",    "right_wrist"],
  ["left_shoulder",  "left_hip"],
  ["right_shoulder", "right_hip"],
  ["left_hip",       "right_hip"],
];

const canvas = document.getElementById("skeleton-canvas");
const ctx    = canvas.getContext("2d");

let frames       = [];
let currentFrame = 0;
let playing      = false;
let animId       = null;
let lastTs       = 0;

// ── Resize canvas to match CSS display size ──────────────
function resizeCanvas() {
  const rect = canvas.getBoundingClientRect();
  canvas.width  = rect.width  * window.devicePixelRatio;
  canvas.height = rect.height * window.devicePixelRatio;
  ctx.scale(window.devicePixelRatio, window.devicePixelRatio);
}
window.addEventListener("resize", () => { resizeCanvas(); drawFrame(currentFrame); });
resizeCanvas();

// ── Coordinate projection ────────────────────────────────
// RealSense 3D: X=right, Y=down, Z=forward
// We project onto canvas as: canvas_x = f(X,Z), canvas_y = f(Y,Z)
function project(kpts) {
  const rect = canvas.getBoundingClientRect();
  const W = rect.width, H = rect.height;

  // Collect valid Z to determine scale
  const zVals = Object.values(kpts)
    .filter(v => v && v[2] > 0)
    .map(v => v[2]);
  if (zVals.length === 0) return null;

  const zRef  = zVals.reduce((a, b) => a + b, 0) / zVals.length;
  const scale = Math.min(W, H) * 0.55 / zRef;   // pixels-per-meter at zRef

  // Centre on shoulder midpoint
  const ls = kpts["left_shoulder"], rs = kpts["right_shoulder"];
  let cx3 = 0, cy3 = 0;
  if (ls && rs) {
    cx3 = (ls[0] + rs[0]) / 2;
    cy3 = (ls[1] + rs[1]) / 2;
  } else {
    const valid = Object.values(kpts).filter(Boolean);
    cx3 = valid.reduce((s, v) => s + v[0], 0) / valid.length;
    cy3 = valid.reduce((s, v) => s + v[1], 0) / valid.length;
  }

  const projected = {};
  for (const [name, pt] of Object.entries(kpts)) {
    if (!pt) { projected[name] = null; continue; }
    projected[name] = [
      W / 2 + (pt[0] - cx3) * scale,
      H * 0.28 + (pt[1] - cy3) * scale,   // place torso in upper portion
    ];
  }
  return projected;
}

// ── Draw ─────────────────────────────────────────────────
function drawFrame(idx) {
  const rect = canvas.getBoundingClientRect();
  const W = rect.width, H = rect.height;
  ctx.clearRect(0, 0, W, H);

  // Background
  ctx.fillStyle = "#f5f3ee";
  ctx.fillRect(0, 0, W, H);

  if (!frames.length) {
    ctx.fillStyle = "#aaa";
    ctx.font = "13px sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("加载骨骼数据中…", W / 2, H / 2);
    return;
  }

  const frame = frames[Math.min(idx, frames.length - 1)];
  const kpts  = frame.keypoints;

  // Project to canvas
  const proj = project(kpts);

  if (!proj) {
    // No 3D data — draw head+body placeholder
    drawPlaceholder(W, H);
  } else {
    // Draw bones
    ctx.strokeStyle = "#2a2a2a";
    ctx.lineWidth   = 2.5;
    ctx.lineCap     = "round";

    for (const [a, b] of BONES_UPPER) {
      const pa = proj[a], pb = proj[b];
      if (!pa || !pb) continue;
      ctx.beginPath();
      ctx.moveTo(pa[0], pa[1]);
      ctx.lineTo(pb[0], pb[1]);
      ctx.stroke();
    }

    // Draw head (circle above shoulder midpoint)
    const ls = proj["left_shoulder"], rs = proj["right_shoulder"];
    if (ls && rs) {
      const mx = (ls[0] + rs[0]) / 2;
      const my = (ls[1] + rs[1]) / 2;
      const sw = Math.hypot(rs[0] - ls[0], rs[1] - ls[1]);
      const headR = sw * 0.28;
      ctx.beginPath();
      ctx.arc(mx, my - headR * 1.6, headR, 0, Math.PI * 2);
      ctx.strokeStyle = "#2a2a2a";
      ctx.lineWidth = 2.5;
      ctx.stroke();
      ctx.fillStyle = "#faf8f4";
      ctx.fill();
    }

    // Simulated legs (from hip midpoint downward)
    drawSimulatedLegs(proj, W, H);

    // Draw joints
    ctx.fillStyle = "#2a2a2a";
    for (const pt of Object.values(proj)) {
      if (!pt) continue;
      ctx.beginPath();
      ctx.arc(pt[0], pt[1], 3.5, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  // Draw rollator cart
  drawCart(W, H);
}

function drawPlaceholder(W, H) {
  // Simple stick figure when no 3D available
  const cx = W / 2, top = H * 0.12;
  ctx.strokeStyle = "#999";
  ctx.lineWidth = 2;

  // Head
  ctx.beginPath(); ctx.arc(cx, top + 20, 18, 0, Math.PI * 2); ctx.stroke();
  // Body
  ctx.beginPath(); ctx.moveTo(cx, top + 38); ctx.lineTo(cx, top + 100); ctx.stroke();
  // Arms
  ctx.beginPath(); ctx.moveTo(cx, top + 55); ctx.lineTo(cx - 35, top + 85); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(cx, top + 55); ctx.lineTo(cx + 35, top + 85); ctx.stroke();
  // Legs
  ctx.beginPath(); ctx.moveTo(cx, top + 100); ctx.lineTo(cx - 25, top + 150); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(cx, top + 100); ctx.lineTo(cx + 25, top + 150); ctx.stroke();
}

function drawSimulatedLegs(proj, W, H) {
  const lh = proj["left_hip"], rh = proj["right_hip"];
  if (!lh || !rh) return;

  const legLen = H * 0.22;
  const spread = 18;

  ctx.strokeStyle = "#2a2a2a";
  ctx.lineWidth = 2.5;

  // Simple straight legs (no motion data, just placeholder)
  // Left
  ctx.beginPath();
  ctx.moveTo(lh[0], lh[1]);
  ctx.lineTo(lh[0] - spread * 0.3, lh[1] + legLen * 0.5);
  ctx.lineTo(lh[0] - spread * 0.5, lh[1] + legLen);
  ctx.stroke();

  // Right
  ctx.beginPath();
  ctx.moveTo(rh[0], rh[1]);
  ctx.lineTo(rh[0] + spread * 0.3, rh[1] + legLen * 0.5);
  ctx.lineTo(rh[0] + spread * 0.5, rh[1] + legLen);
  ctx.stroke();
}

function drawCart(W, H) {
  const cx   = W / 2;
  const cy   = H * 0.82;
  const cw   = W * 0.38;
  const ch   = H * 0.07;
  const r    = 6;   // corner radius
  const wr   = 9;   // wheel radius

  // Cart body (rounded rect)
  ctx.strokeStyle = "#2c7be5";
  ctx.lineWidth   = 2.5;
  ctx.fillStyle   = "rgba(44,123,229,0.06)";

  ctx.beginPath();
  ctx.moveTo(cx - cw / 2 + r, cy);
  ctx.lineTo(cx + cw / 2 - r, cy);
  ctx.arcTo(cx + cw / 2, cy, cx + cw / 2, cy + r, r);
  ctx.lineTo(cx + cw / 2, cy + ch - r);
  ctx.arcTo(cx + cw / 2, cy + ch, cx + cw / 2 - r, cy + ch, r);
  ctx.lineTo(cx - cw / 2 + r, cy + ch);
  ctx.arcTo(cx - cw / 2, cy + ch, cx - cw / 2, cy + ch - r, r);
  ctx.lineTo(cx - cw / 2, cy + r);
  ctx.arcTo(cx - cw / 2, cy, cx - cw / 2 + r, cy, r);
  ctx.closePath();
  ctx.fill();
  ctx.stroke();

  // Wheels
  ctx.fillStyle = "#2c7be5";
  const wheelY = cy + ch;
  for (const wx of [cx - cw / 2 + wr * 1.2, cx + cw / 2 - wr * 1.2]) {
    ctx.beginPath();
    ctx.arc(wx, wheelY, wr, 0, Math.PI * 2);
    ctx.fill();
  }

  // Label
  ctx.fillStyle = "#2c7be5";
  ctx.font = "11px sans-serif";
  ctx.textAlign = "center";
  ctx.fillText("推车位置", cx, cy + ch + wr * 2 + 12);
}

// ── Load all frames ──────────────────────────────────────
fetch("/api/pose_frames")
  .then(r => r.json())
  .then(data => {
    frames = data;
    console.log(`Loaded ${frames.length} frames`);
    if (frames.length > 0) {
      console.log("Sample keypoints:", frames[1]?.keypoints);
    }

    const slider = document.getElementById("frame-slider");
    slider.max = Math.max(0, frames.length - 1);

    slider.addEventListener("input", () => {
      currentFrame = parseInt(slider.value);
      document.getElementById("frame-label").textContent = `帧 ${currentFrame}`;
      drawFrame(currentFrame);
      // Update metrics
      window.fetchMetrics && window.fetchMetrics(currentFrame);
    });

    drawFrame(0);
  })
  .catch(e => console.error("Failed to load pose frames:", e));

// ── Playback ─────────────────────────────────────────────
const FPS = 15;  // playback speed

function playStep(ts) {
  if (!playing) return;
  if (ts - lastTs > 1000 / FPS) {
    currentFrame = (currentFrame + 1) % Math.max(1, frames.length);
    document.getElementById("frame-slider").value = currentFrame;
    document.getElementById("frame-label").textContent = `帧 ${currentFrame}`;
    drawFrame(currentFrame);
    window.fetchMetrics && window.fetchMetrics(currentFrame);
    lastTs = ts;
  }
  animId = requestAnimationFrame(playStep);
}

document.getElementById("btn-play").addEventListener("click", () => {
  if (!playing) { playing = true; animId = requestAnimationFrame(playStep); }
});
document.getElementById("btn-pause").addEventListener("click", () => {
  playing = false; cancelAnimationFrame(animId);
});

// Initial draw
drawFrame(0);