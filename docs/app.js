const METHOD_META = {
  hyperbolic_fractal_true: { label: "Hyperbolic Fractal", short: "Hyp-Fractal (True)", color: "#38bdf8", isHyperbolic: true },
  hyperbolic_fractal_spectral: { label: "Hyp-Spectral (0-Label)", short: "Hyp-Spectral (Fiedler)", color: "#34d399", isHyperbolic: true },
  hyperbolic_fractal_random: { label: "Hyp-Random (Control)", short: "Hyp-Random (Control)", color: "#f87171", isHyperbolic: true },
  euclidean_fractal: { label: "Euclidean Fractal", short: "Euc-Fractal (V5)", color: "#fbbf24", isHyperbolic: false },
  flat_euclidean: { label: "Flat Euclidean", short: "Flat Euclidean", color: "#94a3b8", isHyperbolic: false },
};

const BRANCH_COLORS = ["#38bdf8", "#a78bfa", "#34d399", "#fbbf24", "#fb7185", "#22d3ee"];

let DATA = null;
let ACTIVE_METHOD = "hyperbolic_fractal_true";
let SELECTED = [];
let HOVER_IDX = -1;
let SCREEN_PTS = [];

function mobiusAdd(u, v, c = 1.0) {
  const u2 = u[0] * u[0] + u[1] * u[1];
  const v2 = v[0] * v[0] + v[1] * v[1];
  const uv = u[0] * v[0] + u[1] * v[1];
  const d = 1 + 2 * c * uv + c * c * u2 * v2;
  const a = 1 + 2 * c * uv + c * v2;
  const b = 1 - c * u2;
  return [(a * u[0] + b * v[0]) / d, (a * u[1] + b * v[1]) / d];
}

function poincareDist(u, v, c = 1.0) {
  const diff = mobiusAdd([-u[0], -u[1]], v, c);
  const norm = Math.min(Math.hypot(diff[0], diff[1]), 1 - 1e-7);
  return (2 / Math.sqrt(c)) * Math.atanh(Math.sqrt(c) * norm);
}

function drawGeodesicArc(ctx, p1, p2, cx, cy, R) {
  const cross = p1[0] * p2[1] - p1[1] * p2[0];
  const x1 = cx + p1[0] * R, y1 = cy - p1[1] * R;
  const x2 = cx + p2[0] * R, y2 = cy - p2[1] * R;
  if (Math.abs(cross) < 1e-3) {
    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(x2, y2);
    ctx.stroke();
    return;
  }
  const n1 = p1[0] * p1[0] + p1[1] * p1[1];
  const n2 = p2[0] * p2[0] + p2[1] * p2[1];
  // Orthogonal circle center in unit disk coordinates
  const ox = ((1 + n1) * p2[1] - (1 + n2) * p1[1]) / (2 * cross);
  const oy = (-(1 + n1) * p2[0] + (1 + n2) * p1[0]) / (2 * cross);
  const rad = Math.sqrt(Math.max(ox * ox + oy * oy - 1, 1e-6));
  const scx = cx + ox * R, scy = cy - oy * R;
  const a1 = Math.atan2(y1 - scy, x1 - scx);
  const a2 = Math.atan2(y2 - scy, x2 - scx);
  let diff = a2 - a1;
  while (diff > Math.PI) diff -= 2 * Math.PI;
  while (diff < -Math.PI) diff += 2 * Math.PI;
  ctx.beginPath();
  ctx.arc(scx, scy, rad * R, a1, a2, diff < 0);
  ctx.stroke();
}

function normalizeForDisplay(rawPts, isHyp) {
  if (isHyp) return rawPts;
  let maxR = 1e-6;
  for (const p of rawPts) maxR = Math.max(maxR, Math.hypot(p[0], p[1]));
  return rawPts.map(p => [(p[0] / maxR) * 0.88, (p[1] / maxR) * 0.88]);
}

function drawDisk() {
  const canvas = document.getElementById("poincareCanvas");
  const ctx = canvas.getContext("2d");
  const W = canvas.width, H = canvas.height;
  const cx = W / 2, cy = H / 2, R = W * 0.44;
  ctx.clearRect(0, 0, W, H);

  const meta = METHOD_META[ACTIVE_METHOD];
  const rawPts = DATA.embeddings[ACTIVE_METHOD];
  const pts = normalizeForDisplay(rawPts, meta.isHyperbolic);

  // Boundary disk & concentric hyperbolic radius rings
  ctx.save();
  ctx.beginPath();
  ctx.arc(cx, cy, R, 0, Math.PI * 2);
  ctx.fillStyle = "rgba(15, 23, 42, 0.5)";
  ctx.fill();
  ctx.strokeStyle = meta.isHyperbolic ? "rgba(56,189,248,0.55)" : "rgba(148,163,184,0.35)";
  ctx.lineWidth = 2;
  ctx.stroke();

  if (meta.isHyperbolic) {
    for (const d of [1, 2, 3, 4]) {
      const rNorm = Math.tanh(d / 2);
      ctx.beginPath();
      ctx.arc(cx, cy, rNorm * R, 0, Math.PI * 2);
      ctx.strokeStyle = "rgba(148,163,184,0.12)";
      ctx.lineWidth = 1;
      ctx.stroke();
    }
  }

  // Edges
  ctx.strokeStyle = meta.isHyperbolic ? "rgba(56, 189, 248, 0.25)" : "rgba(148, 163, 184, 0.28)";
  ctx.lineWidth = 1.2;
  for (const [u, v] of DATA.tree.edges) {
    if (meta.isHyperbolic) {
      drawGeodesicArc(ctx, pts[u], pts[v], cx, cy, R);
    } else {
      ctx.beginPath();
      ctx.moveTo(cx + pts[u][0] * R, cy - pts[u][1] * R);
      ctx.lineTo(cx + pts[v][0] * R, cy - pts[v][1] * R);
      ctx.stroke();
    }
  }

  // Highlight selected pair geodesic
  if (SELECTED.length === 2) {
    ctx.strokeStyle = "#fbbf24";
    ctx.lineWidth = 2.8;
    const [a, b] = SELECTED;
    if (meta.isHyperbolic) {
      drawGeodesicArc(ctx, pts[a], pts[b], cx, cy, R);
    } else {
      ctx.beginPath();
      ctx.moveTo(cx + pts[a][0] * R, cy - pts[a][1] * R);
      ctx.lineTo(cx + pts[b][0] * R, cy - pts[b][1] * R);
      ctx.stroke();
    }
  }

  // Nodes
  SCREEN_PTS = [];
  for (let i = 0; i < pts.length; i++) {
    const sx = cx + pts[i][0] * R;
    const sy = cy - pts[i][1] * R;
    SCREEN_PTS.push([sx, sy]);
    const depth = DATA.tree.depths[i];
    const l0 = DATA.tree.l0_labels[i];
    const col = i === 0 ? "#ffffff" : BRANCH_COLORS[l0 % BRANCH_COLORS.length];
    const rad = i === 0 ? 8 : Math.max(4.5, 7 - depth * 0.7);
    const isSel = SELECTED.includes(i) || HOVER_IDX === i;

    ctx.beginPath();
    ctx.arc(sx, sy, isSel ? rad + 3 : rad, 0, Math.PI * 2);
    ctx.fillStyle = col;
    ctx.fill();
    if (isSel) {
      ctx.strokeStyle = "#fbbf24";
      ctx.lineWidth = 2.5;
      ctx.stroke();
    }
  }
  ctx.restore();
}

function drawDimChart() {
  const canvas = document.getElementById("dimChart");
  const ctx = canvas.getContext("2d");
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);
  const pad = { l: 46, r: 20, t: 24, b: 36 };
  const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
  const rows = DATA.dim_sweep;
  const xPos = i => pad.l + (i / (rows.length - 1)) * pw;
  const yPos = v => pad.t + (1 - Math.max(0.3, Math.min(1.03, v) - 0.3) / 0.73) * ph;

  ctx.strokeStyle = "rgba(148,163,184,0.18)";
  ctx.fillStyle = "#94a3b8";
  ctx.font = "11px system-ui";
  for (const tick of [0.4, 0.6, 0.8, 1.0]) {
    const y = yPos(tick);
    ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(W - pad.r, y); ctx.stroke();
    ctx.fillText(tick.toFixed(1), 10, y + 4);
  }
  rows.forEach((r, i) => ctx.fillText(`d=${r.dim}`, xPos(i) - 10, H - 12));

  const series = [
    { key: "hyperbolic_fractal_true_map", color: "#38bdf8", name: "Hyperbolic Fractal" },
    { key: "flat_euclidean_map", color: "#94a3b8", name: "Flat Euclidean" },
  ];
  for (const s of series) {
    ctx.strokeStyle = s.color; ctx.lineWidth = 2.6;
    ctx.beginPath();
    rows.forEach((r, i) => {
      const x = xPos(i), y = yPos(r[s.key]);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.stroke();
    rows.forEach((r, i) => {
      const x = xPos(i), y = yPos(r[s.key]);
      ctx.fillStyle = s.color;
      ctx.beginPath(); ctx.arc(x, y, 4.5, 0, Math.PI * 2); ctx.fill();
      ctx.fillText(r[s.key].toFixed(2), x - 12, y - 9);
    });
  }
  ctx.fillStyle = "#38bdf8"; ctx.fillText("● Hyperbolic Fractal", pad.l, 14);
  ctx.fillStyle = "#94a3b8"; ctx.fillText("● Flat Euclidean", pad.l + 140, 14);
}

function drawConformalChart() {
  const canvas = document.getElementById("conformalChart");
  const ctx = canvas.getContext("2d");
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);
  const pad = { l: 46, r: 20, t: 24, b: 36 };
  const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
  const rows = DATA.conformal_curve;
  const xPos = i => pad.l + (i / (rows.length - 1)) * pw;
  const yPos = v => pad.t + (1 - (v - 0.6) / 0.42) * ph;

  ctx.strokeStyle = "rgba(148,163,184,0.18)";
  ctx.fillStyle = "#94a3b8";
  ctx.font = "11px system-ui";
  for (const tick of [0.7, 0.8, 0.9, 1.0]) {
    const y = yPos(tick);
    ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(W - pad.r, y); ctx.stroke();
    ctx.fillText(tick.toFixed(1), 10, y + 4);
  }
  rows.forEach((r, i) => ctx.fillText(`α=${r.alpha.toFixed(2)}`, xPos(i) - 18, H - 12));

  const plot = (key, color, dash = []) => {
    ctx.save(); ctx.setLineDash(dash); ctx.strokeStyle = color; ctx.lineWidth = 2.4;
    ctx.beginPath();
    rows.forEach((r, i) => {
      const x = xPos(i), y = yPos(r[key]);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.stroke(); ctx.restore();
    rows.forEach((r, i) => {
      ctx.fillStyle = color;
      ctx.beginPath(); ctx.arc(xPos(i), yPos(r[key]), 3.5, 0, Math.PI * 2); ctx.fill();
    });
  };
  plot("nominal_coverage", "#94a3b8", [5, 5]);
  plot("empirical_coverage_in_memory", "#34d399");
  plot("rejection_rate_absent", "#a78bfa");

  ctx.fillStyle = "#94a3b8"; ctx.fillText("-- Nominal 1−α", pad.l, 14);
  ctx.fillStyle = "#34d399"; ctx.fillText("● Empirical Coverage", pad.l + 100, 14);
  ctx.fillStyle = "#a78bfa"; ctx.fillText("● OOD Rejection", pad.l + 240, 14);
}

function renderDashboard() {
  const s = DATA.ablation_summary;
  const hyp = s.hyperbolic_fractal_true;
  const flat = s.flat_euclidean;
  const spec = s.hyperbolic_fractal_spectral;

  document.getElementById("kpiStrip").innerHTML = `
    <div class="kpi"><div class="label">MAP @ d=2</div><div class="val">${hyp.map_score.mean.toFixed(3)}</div><div class="sub">+${(hyp.map_score.mean - flat.map_score.mean).toFixed(3)} vs Flat (${flat.map_score.mean.toFixed(3)})</div></div>
    <div class="kpi"><div class="label">Avg Distortion ↓</div><div class="val">${hyp.avg_distortion.mean.toFixed(3)}</div><div class="sub">${(((flat.avg_distortion.mean - hyp.avg_distortion.mean) / flat.avg_distortion.mean) * 100).toFixed(1)}% lower than Flat</div></div>
    <div class="kpi"><div class="label">0-Label Spectral</div><div class="val">${spec.hierarchical_accuracy.mean.toFixed(3)}</div><div class="sub">${spec.max_distortion.mean.toFixed(2)}× mult distortion</div></div>
    <div class="kpi"><div class="label">Exact MAP = 1.000</div><div class="val">d = 3</div><div class="sub">Euclidean needs d = 6 (2×)</div></div>
  `;

  // Method tabs
  const tabsEl = document.getElementById("methodTabs");
  tabsEl.innerHTML = Object.entries(METHOD_META).map(([k, v]) =>
    `<button class="tab ${k === ACTIVE_METHOD ? "active" : ""}" data-method="${k}">${v.label}</button>`
  ).join("");
  tabsEl.querySelectorAll(".tab").forEach(btn => {
    btn.addEventListener("click", () => {
      ACTIVE_METHOD = btn.dataset.method;
      SELECTED = [];
      tabsEl.querySelectorAll(".tab").forEach(b => b.classList.toggle("active", b === btn));
      drawDisk();
    });
  });

  // Topologies
  const topoLabels = { k3_depth3_tree: "3-ary Tree (N=40)", grid_5x5: "5×5 Grid (N=25)", complete_clique_12: "Clique K₁₂ (N=12)" };
  document.getElementById("topoGrid").innerHTML = Object.entries(DATA.topologies).map(([k, t]) => `
    <div class="topo">
      <div class="name">${topoLabels[k] || k}</div>
      <div style="font-size:12px;color:#94a3b8;">δ_rel = ${t.gromov_delta_rel.toFixed(3)}<br/>κ̄_OR = ${t.mean_ollivier_ricci >= 0 ? "+" : ""}${t.mean_ollivier_ricci.toFixed(3)}<br/>λ₂ = ${t.fiedler_value.toFixed(3)}</div>
      <span class="pill ${t.recommended_geometry}">${t.recommended_geometry}</span>
    </div>
  `).join("");

  // MAP bars
  document.getElementById("mapBars").innerHTML = Object.entries(METHOD_META).map(([k, m]) => {
    const val = s[k].map_score.mean;
    return `<div class="bar-row"><span>${m.short}</span><div class="bar-track"><div class="bar-fill" style="width:${(val * 100).toFixed(1)}%;background:${m.color};"></div></div><span style="text-align:right;font-variant-numeric:tabular-nums;">${val.toFixed(4)}</span></div>`;
  }).join("");

  // Ablation table
  document.getElementById("ablationTable").innerHTML = `
    <thead><tr>
      <th>Condition</th><th class="num">Avg Dist ↓</th><th class="num">Mult Dist ↓</th>
      <th class="num">MAP ↑</th><th class="num">Hier Acc ↑</th><th class="num">Spearman ↑</th>
    </tr></thead>
    <tbody>
      ${Object.entries(METHOD_META).map(([k, m]) => {
        const r = s[k];
        const cls = (k === "hyperbolic_fractal_true" || k === "hyperbolic_fractal_spectral") ? "highlight" : "";
        return `<tr class="${cls}">
          <td><strong>${m.short}</strong></td>
          <td class="num">${r.avg_distortion.mean.toFixed(4)} <span style="color:#64748b;font-size:11px;">[${r.avg_distortion.ci_low.toFixed(3)}, ${r.avg_distortion.ci_high.toFixed(3)}]</span></td>
          <td class="num">${r.max_distortion.mean.toFixed(2)}×</td>
          <td class="num">${r.map_score.mean.toFixed(4)}</td>
          <td class="num">${r.hierarchical_accuracy.mean.toFixed(4)}</td>
          <td class="num">${r.spearman.mean.toFixed(4)}</td>
        </tr>`;
      }).join("")}
    </tbody>
  `;

  // Blackboard claims
  const claims = Object.values(DATA.sample_blackboard.claims);
  document.getElementById("blackboardList").innerHTML = claims.map(c => `
    <div class="claim">
      <div><strong>${c.claim_id}</strong> <span class="pill hyperbolic">${c.status}</span> <span style="color:#94a3b8;font-size:12px;">conformal p = ${c.conformal_p_value}</span></div>
      <div style="margin:4px 0;">${c.statement}</div>
      <div><code>bytes [${c.anchor.start_byte}, ${c.anchor.end_byte}) · sha256:${c.anchor.sha256}</code></div>
    </div>
  `).join("");

  drawDisk();
  drawDimChart();
  drawConformalChart();

  // Interactive canvas handlers
  const canvas = document.getElementById("poincareCanvas");
  const inspector = document.getElementById("diskInspector");
  const findNode = (evt) => {
    const rect = canvas.getBoundingClientRect();
    const mx = ((evt.clientX - rect.left) / rect.width) * canvas.width;
    const my = ((evt.clientY - rect.top) / rect.height) * canvas.height;
    let best = -1, bestD = 16;
    SCREEN_PTS.forEach((p, i) => {
      const d = Math.hypot(mx - p[0], my - p[1]);
      if (d < bestD) { bestD = d; best = i; }
    });
    return best;
  };
  canvas.addEventListener("mousemove", (evt) => {
    const idx = findNode(evt);
    if (idx !== HOVER_IDX) {
      HOVER_IDX = idx;
      drawDisk();
      if (idx >= 0) {
        const raw = DATA.embeddings[ACTIVE_METHOD][idx];
        const norm = Math.hypot(raw[0], raw[1]);
        const lam = METHOD_META[ACTIVE_METHOD].isHyperbolic ? (2 / Math.max(1 - norm * norm, 1e-6)).toFixed(2) : "1.00";
        inspector.textContent = `node=${DATA.tree.names[idx]} | depth=${DATA.tree.depths[idx]} | coords=(${raw[0].toFixed(3)}, ${raw[1].toFixed(3)}) | ||x||=${norm.toFixed(3)} | λ_x=${lam}`;
      }
    }
  });
  canvas.addEventListener("click", (evt) => {
    const idx = findNode(evt);
    if (idx < 0) return;
    if (SELECTED.length === 2) SELECTED = [];
    SELECTED.push(idx);
    drawDisk();
    if (SELECTED.length === 2) {
      const [a, b] = SELECTED;
      const pts = DATA.embeddings[ACTIVE_METHOD];
      const d = METHOD_META[ACTIVE_METHOD].isHyperbolic
        ? poincareDist(pts[a], pts[b], 1.0)
        : Math.hypot(pts[a][0] - pts[b][0], pts[a][1] - pts[b][1]);
      const metric = METHOD_META[ACTIVE_METHOD].isHyperbolic ? "d_Poincaré" : "d_Euclidean";
      inspector.textContent = `Selected ${DATA.tree.names[a]} ↔ ${DATA.tree.names[b]} | ${metric} = ${d.toFixed(4)} (amber arc)`;
    }
  });
}

fetch("./data.json").then(r => r.json()).then(d => {
  DATA = d;
  renderDashboard();
}).catch(err => {
  document.getElementById("diskInspector").textContent = "Failed to load data.json: " + err;
});
