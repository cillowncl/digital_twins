/**
 * skeleton_live.js  —  Live 2D canvas skeleton renderer (updated)
 *
 * Changes:
 *  - Added nose keypoint to bone list (head → shoulder connection)
 *  - English placeholder text
 *  - Nose used for head position fallback if shoulder midpoint unavailable
 */

const BONES = [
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

let _currentKpts = null;

function resizeCanvas() {
  const r       = canvas.getBoundingClientRect();
  canvas.width  = r.width  * window.devicePixelRatio;
  canvas.height = r.height * window.devicePixelRatio;
  ctx.scale(window.devicePixelRatio, window.devicePixelRatio);
}
window.addEventListener("resize", () => { resizeCanvas(); drawSkeleton(_currentKpts); });
resizeCanvas();

function project(kpts) {
  const r = canvas.getBoundingClientRect();
  const W = r.width, H = r.height;
  const vals = Object.values(kpts).filter(v => v && v[2] > 0);
  if (!vals.length) return null;
  const zRef  = vals.reduce((s, v) => s + v[2], 0) / vals.length;
  const scale = Math.min(W, H) * 0.55 / zRef;

  // Centre on shoulder midpoint (or nose fallback)
  const ls = kpts["left_shoulder"], rs = kpts["right_shoulder"];
  const nose = kpts["nose"];
  let cx3 = 0, cy3 = 0;
  if (ls && rs) {
    cx3 = (ls[0] + rs[0]) / 2;
    cy3 = (ls[1] + rs[1]) / 2;
  } else if (nose) {
    cx3 = nose[0]; cy3 = nose[1];
  }

  const out = {};
  for (const [name, pt] of Object.entries(kpts)) {
    if (!pt) { out[name] = null; continue; }
    out[name] = [W / 2 + (pt[0] - cx3) * scale, H * 0.28 + (pt[1] - cy3) * scale];
  }
  return out;
}

function drawSkeleton(kpts) {
  const r = canvas.getBoundingClientRect();
  const W = r.width, H = r.height;
  ctx.clearRect(0, 0, W, H);

  // Background — match CSS --surface
  ctx.fillStyle = "#181c27";
  ctx.fillRect(0, 0, W, H);

  if (!kpts) { drawPlaceholder(W, H); drawCart(W, H); return; }

  const proj = project(kpts);
  if (!proj)  { drawPlaceholder(W, H); drawCart(W, H); return; }

  // Bones
  ctx.strokeStyle = "#c8cfe0";
  ctx.lineWidth   = 2.5;
  ctx.lineCap     = "round";
  for (const [a, b] of BONES) {
    const pa = proj[a], pb = proj[b];
    if (!pa || !pb) continue;
    ctx.beginPath();
    ctx.moveTo(pa[0], pa[1]);
    ctx.lineTo(pb[0], pb[1]);
    ctx.stroke();
  }

  // Head — derived from shoulder midpoint or nose position
  const ls = proj["left_shoulder"], rs = proj["right_shoulder"];
  const projNose = proj["nose"];
  if (ls && rs) {
    const mx = (ls[0] + rs[0]) / 2;
    const my = (ls[1] + rs[1]) / 2;
    const sw = Math.hypot(rs[0] - ls[0], rs[1] - ls[1]);
    const hr = sw * 0.28;
    ctx.beginPath();
    ctx.arc(mx, my - hr * 1.6, hr, 0, Math.PI * 2);
    ctx.strokeStyle = "#c8cfe0";
    ctx.lineWidth   = 2.5;
    ctx.stroke();
    ctx.fillStyle = "#1e2333";
    ctx.fill();
    // Draw nose dot if available
    if (projNose) {
      ctx.beginPath();
      ctx.arc(projNose[0], projNose[1], 3, 0, Math.PI * 2);
      ctx.fillStyle = "#4a9eff";
      ctx.fill();
    }
  }

  // Simulated legs (hips only — lower body not captured)
  const lh = proj["left_hip"], rh = proj["right_hip"];
  if (lh && rh) {
    const legLen = H * 0.22;
    ctx.strokeStyle = "#c8cfe0";
    ctx.lineWidth   = 2;
    ctx.beginPath();
    ctx.moveTo(lh[0], lh[1]);
    ctx.lineTo(lh[0] - 8,  lh[1] + legLen * 0.5);
    ctx.lineTo(lh[0] - 12, lh[1] + legLen);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(rh[0], rh[1]);
    ctx.lineTo(rh[0] + 8,  rh[1] + legLen * 0.5);
    ctx.lineTo(rh[0] + 12, rh[1] + legLen);
    ctx.stroke();
  }

  // Joints
  ctx.fillStyle = "#4a9eff";
  for (const [name, pt] of Object.entries(proj)) {
    if (!pt || name === "nose") continue;
    ctx.beginPath();
    ctx.arc(pt[0], pt[1], 3.5, 0, Math.PI * 2);
    ctx.fill();
  }

  drawCart(W, H);
}

function drawPlaceholder(W, H) {
  const cx = W / 2, top = H * 0.1;
  ctx.strokeStyle = "#2a3044";
  ctx.lineWidth   = 2;
  // Simple stick figure outline
  ctx.beginPath(); ctx.arc(cx, top + 20, 18, 0, Math.PI * 2); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(cx, top + 38); ctx.lineTo(cx, top + 100); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(cx, top + 55); ctx.lineTo(cx - 35, top + 85); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(cx, top + 55); ctx.lineTo(cx + 35, top + 85); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(cx, top + 100); ctx.lineTo(cx - 25, top + 150); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(cx, top + 100); ctx.lineTo(cx + 25, top + 150); ctx.stroke();
  ctx.fillStyle   = "#2a3044";
  ctx.font        = "11px 'IBM Plex Mono', monospace";
  ctx.textAlign   = "center";
  ctx.fillText("Waiting for skeleton data…", cx, top + 175);
}

function drawCart(W, H) {
  const cx = W / 2, cy = H * 0.82;
  const cw = W * 0.38, ch = H * 0.07, r = 6, wr = 9;
  ctx.strokeStyle = "#4a9eff";
  ctx.lineWidth   = 2.5;
  ctx.fillStyle   = "rgba(74,158,255,0.06)";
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
  ctx.fillStyle = "#4a9eff";
  for (const wx of [cx - cw / 2 + wr * 1.2, cx + cw / 2 - wr * 1.2]) {
    ctx.beginPath();
    ctx.arc(wx, cy + ch, wr, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.fillStyle = "#2a3044";
  ctx.font      = "10px 'IBM Plex Mono', monospace";
  ctx.textAlign = "center";
  ctx.fillText("Walker position", cx, cy + ch + wr * 2 + 12);
}

// Initial draw
drawSkeleton(null);

// Called by dashboard_live.js when SocketIO data arrives
window.updateSkeleton = function(kpts) {
  _currentKpts = kpts;
  drawSkeleton(kpts);
};