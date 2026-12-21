const METHOD_META = {
  hyperbolic_fractal_true: { label: "Hyperbolic", full: "Hyperbolic fractal (true)", color: "#1649a8", isHyperbolic: true },
  hyperbolic_fractal_spectral: { label: "Spectral (0-label)", full: "Hyperbolic fractal (spectral Fiedler)", color: "#0f766e", isHyperbolic: true },
  hyperbolic_fractal_random: { label: "Random control", full: "Hyperbolic fractal (random control)", color: "#9f1239", isHyperbolic: true },
  euclidean_fractal: { label: "Euclidean fractal", full: "Euclidean fractal (Irys V5 mirror)", color: "#b45309", isHyperbolic: false },
  flat_euclidean: { label: "Flat Euclidean", full: "Flat Euclidean baseline", color: "#516278", isHyperbolic: false },
};

// Muted cartographic ink palette for branch families on paper
const BRANCH_COLORS = ["#1649a8", "#0f766e", "#b45309", "#9f1239", "#4f46e5", "#334155"];

let DATA = null;
let ACTIVE_METHOD = "hyperbolic_fractal_true";
let SELECTED = [];
let HOVER_IDX = -1;
let SCREEN_PTS = [];

function setupHiDPI(canvas, logicalW, logicalH) {
  const dpr = Math.min(window.devicePixelRatio || 1, 2.5);
  canvas.width = Math.round(logicalW * dpr);
  canvas.height = Math.round(logicalH * dpr);
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w: logicalW, h: logicalH };
}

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
  return rawPts.map((p) => [(p[0] / maxR) * 0.86, (p[1] / maxR) * 0.86]);
}

function drawDisk() {
  const canvas = document.getElementById("poincareCanvas");
  const rect = canvas.getBoundingClientRect();
  const size = Math.max(300, Math.round(rect.width || 560));
  const { ctx, w, h } = setupHiDPI(canvas, size, size);
  const cx = w / 2, cy = h / 2, R = w * 0.43;

  const meta = METHOD_META[ACTIVE_METHOD];
  const rawPts = DATA.embeddings[ACTIVE_METHOD];
  const pts = normalizeForDisplay(rawPts, meta.isHyperbolic);

  ctx.clearRect(0, 0, w, h);

  // Drafting plate boundary & degree ticks
  ctx.save();
  ctx.beginPath();
  ctx.arc(cx, cy, R, 0, Math.PI * 2);
  ctx.fillStyle = "#fafbfd";
  ctx.fill();
  ctx.strokeStyle = meta.isHyperbolic ? "#102033" : "#94a3b8";
  ctx.lineWidth = meta.isHyperbolic ? 1.5 : 1.2;
  ctx.stroke();

  // Subtle compass tick marks around ∂B²
  ctx.strokeStyle = "rgba(16, 32, 51, 0.25)";
  ctx.lineWidth = 1;
  for (let deg = 0; deg < 360; deg += 15) {
    const rad = (deg * Math.PI) / 180;
    const inner = deg % 45 === 0 ? R - 7 : R - 4;
    ctx.beginPath();
    ctx.moveTo(cx + Math.cos(rad) * inner, cy + Math.sin(rad) * inner);
    ctx.lineTo(cx + Math.cos(rad) * R, cy + Math.sin(rad) * R);
    ctx.stroke();
  }

  // Orthogonal crosshair axes
  ctx.strokeStyle = "rgba(16, 32, 51, 0.08)";
  ctx.beginPath();
  ctx.moveTo(cx - R, cy); ctx.lineTo(cx + R, cy);
  ctx.moveTo(cx, cy - R); ctx.lineTo(cx, cy + R);
  ctx.stroke();

  // Concentric hyperbolic distance circles d_c = 1, 2, 3, 4
  if (meta.isHyperbolic) {
    ctx.font = '11px "STIX Two Text", Georgia, serif';
    ctx.fillStyle = "rgba(81, 98, 120, 0.72)";
    for (const d of [1, 2, 3, 4]) {
      const rNorm = Math.tanh(d / 2);
      ctx.beginPath();
      ctx.arc(cx, cy, rNorm * R, 0, Math.PI * 2);
      ctx.strokeStyle = "rgba(22, 73, 168, 0.12)";
      ctx.lineWidth = 1;
      ctx.stroke();
      ctx.fillText(`d=${d}`, cx + rNorm * R - 18, cy - 5);
    }
  }

  // Tree edges (clipped to disk interior)
  ctx.save();
  ctx.beginPath();
  ctx.arc(cx, cy, R, 0, Math.PI * 2);
  ctx.clip();

  ctx.strokeStyle = meta.isHyperbolic ? "rgba(22, 73, 168, 0.30)" : "rgba(81, 98, 120, 0.34)";
  ctx.lineWidth = 1.15;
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

  // Active measured geodesic arc
  if (SELECTED.length === 2) {
    const [a, b] = SELECTED;
    ctx.strokeStyle = "#b45309";
    ctx.lineWidth = 2.6;
    if (meta.isHyperbolic) {
      drawGeodesicArc(ctx, pts[a], pts[b], cx, cy, R);
    } else {
      ctx.beginPath();
      ctx.moveTo(cx + pts[a][0] * R, cy - pts[a][1] * R);
      ctx.lineTo(cx + pts[b][0] * R, cy - pts[b][1] * R);
      ctx.stroke();
    }
  }
  ctx.restore();

  // Nodes
  SCREEN_PTS = [];
  for (let i = 0; i < pts.length; i++) {
    const sx = cx + pts[i][0] * R;
    const sy = cy - pts[i][1] * R;
    SCREEN_PTS.push([sx, sy]);
    const depth = DATA.tree.depths[i];
    const l0 = DATA.tree.l0_labels[i];
    const col = i === 0 ? "#102033" : BRANCH_COLORS[l0 % BRANCH_COLORS.length];
    const rad = i === 0 ? 7.5 : Math.max(4, 6.2 - depth * 0.55);
    const isActive = SELECTED.includes(i) || HOVER_IDX === i;

    ctx.beginPath();
    ctx.arc(sx, sy, isActive ? rad + 2.5 : rad, 0, Math.PI * 2);
    ctx.fillStyle = col;
    ctx.fill();
    ctx.strokeStyle = isActive ? "#b45309" : "#ffffff";
    ctx.lineWidth = isActive ? 2.4 : 1.4;
    ctx.stroke();
  }

  // Label the root node quietly
  ctx.font = 'italic 12px "STIX Two Text", Georgia, serif';
  ctx.fillStyle = "#102033";
  ctx.fillText("root (0, 0)", SCREEN_PTS[0][0] + 10, SCREEN_PTS[0][1] - 8);
  ctx.restore();
}

function drawDimChart() {
  const canvas = document.getElementById("dimChart");
  const rect = canvas.getBoundingClientRect();
  const { ctx, w, h } = setupHiDPI(canvas, Math.max(300, Math.round(rect.width || 520)), 260);
  const pad = { l: 44, r: 22, t: 18, b: 36 };
  const pw = w - pad.l - pad.r, ph = h - pad.t - pad.b;
  const rows = DATA.dim_sweep;
  const xPos = (i) => pad.l + (i / (rows.length - 1)) * pw;
  const yPos = (v) => pad.t + (1 - (Math.max(0.35, Math.min(1.04, v)) - 0.35) / 0.69) * ph;

  ctx.clearRect(0, 0, w, h);
  ctx.font = '12px "Instrument Sans", sans-serif';
  ctx.fillStyle = "#516278";

  for (const tick of [0.4, 0.6, 0.8, 1.0]) {
    const y = yPos(tick);
    ctx.strokeStyle = "#e6ebf1";
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(w - pad.r, y); ctx.stroke();
    ctx.fillText(tick.toFixed(1), 10, y + 4);
  }
  ctx.strokeStyle = "#102033";
  ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(pad.l, h - pad.b); ctx.lineTo(w - pad.r, h - pad.b); ctx.stroke();
  rows.forEach((r, i) => ctx.fillText(`d = ${r.dim}`, xPos(i) - 14, h - 14));

  const plot = (key, color, dy) => {
    ctx.strokeStyle = color; ctx.lineWidth = 2.4;
    ctx.beginPath();
    rows.forEach((r, i) => {
      const x = xPos(i), y = yPos(r[key]);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.stroke();
    rows.forEach((r, i) => {
      const x = xPos(i), y = yPos(r[key]);
      ctx.fillStyle = color;
      ctx.beginPath(); ctx.arc(x, y, 4.2, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = "#ffffff";
      ctx.beginPath(); ctx.arc(x, y, 1.6, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = color;
      ctx.fillText(r[key].toFixed(3), x - 16, y + dy);
    });
  };
  plot("flat_euclidean_map", "#64748b", 18);
  plot("hyperbolic_fractal_true_map", "#1649a8", -10);
}

function drawConformalChart() {
  const canvas = document.getElementById("conformalChart");
  const rect = canvas.getBoundingClientRect();
  const { ctx, w, h } = setupHiDPI(canvas, Math.max(300, Math.round(rect.width || 520)), 260);
  const pad = { l: 44, r: 22, t: 18, b: 36 };
  const pw = w - pad.l - pad.r, ph = h - pad.t - pad.b;
  const rows = DATA.conformal_curve;
  const xPos = (i) => pad.l + (i / (rows.length - 1)) * pw;
  const yPos = (v) => pad.t + (1 - (Math.max(0.62, Math.min(1.0, v)) - 0.62) / 0.38) * ph;

  ctx.clearRect(0, 0, w, h);
  ctx.font = '12px "Instrument Sans", sans-serif';
  ctx.fillStyle = "#516278";

  for (const tick of [0.7, 0.8, 0.9, 1.0]) {
    const y = yPos(tick);
    ctx.strokeStyle = "#e6ebf1";
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(w - pad.r, y); ctx.stroke();
    ctx.fillText(tick.toFixed(1), 10, y + 4);
  }
  ctx.strokeStyle = "#102033";
  ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(pad.l, h - pad.b); ctx.lineTo(w - pad.r, h - pad.b); ctx.stroke();
  rows.forEach((r, i) => ctx.fillText(`α = ${r.alpha.toFixed(2)}`, xPos(i) - 20, h - 14));

  const plot = (key, color, dash = []) => {
    ctx.save();
    ctx.setLineDash(dash);
    ctx.strokeStyle = color;
    ctx.lineWidth = dash.length ? 1.6 : 2.3;
    ctx.beginPath();
    rows.forEach((r, i) => {
      const x = xPos(i), y = yPos(r[key]);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.stroke();
    ctx.restore();
    if (!dash.length) {
      rows.forEach((r, i) => {
        ctx.fillStyle = color;
        ctx.beginPath(); ctx.arc(xPos(i), yPos(r[key]), 3.8, 0, Math.PI * 2); ctx.fill();
      });
    }
  };
  plot("nominal_coverage", "#64748b", [5, 5]);
  plot("empirical_coverage_in_memory", "#0f766e");
  plot("rejection_rate_absent", "#b45309");
}

function renderDashboard() {
  const s = DATA.ablation_summary;
  const hyp = s.hyperbolic_fractal_true;
  const flat = s.flat_euclidean;
  const spec = s.hyperbolic_fractal_spectral;
  const distDrop = (((flat.avg_distortion.mean - hyp.avg_distortion.mean) / flat.avg_distortion.mean) * 100).toFixed(1);

  document.getElementById("kpiStrip").innerHTML = `
    <div class="stat-row"><span class="name">MAP at d = 2 (vs ${flat.map_score.mean.toFixed(3)} flat)</span><span class="value cobalt">${hyp.map_score.mean.toFixed(3)}</span></div>
    <div class="stat-row"><span class="name">Distortion reduction vs flat</span><span class="value verdigris">−${distDrop}%</span></div>
    <div class="stat-row"><span class="name">Zero-label spectral mult. distortion</span><span class="value">${spec.max_distortion.mean.toFixed(2)}×</span></div>
    <div class="stat-row"><span class="name">Dimension for exact MAP = 1.000</span><span class="value cobalt">d = 3</span></div>
  `;

  // Method switcher
  const tabsEl = document.getElementById("methodTabs");
  const clearBtn = document.getElementById("clearSelection");
  const inspector = document.getElementById("diskInspector");
  tabsEl.innerHTML = Object.entries(METHOD_META).map(([k, v]) =>
    `<button type="button" role="tab" aria-selected="${k === ACTIVE_METHOD}" class="mode-btn ${k === ACTIVE_METHOD ? "active" : ""}" data-method="${k}">${v.label}</button>`
  ).join("");
  tabsEl.querySelectorAll(".mode-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      ACTIVE_METHOD = btn.dataset.method;
      SELECTED = [];
      clearBtn.hidden = true;
      tabsEl.querySelectorAll(".mode-btn").forEach((b) => {
        const active = b === btn;
        b.classList.toggle("active", active);
        b.setAttribute("aria-selected", active);
      });
      inspector.textContent = `Switched to ${METHOD_META[ACTIVE_METHOD].full}. Hover or click two nodes to measure distance.`;
      drawDisk();
    });
  });

  clearBtn.addEventListener("click", () => {
    SELECTED = [];
    clearBtn.hidden = true;
    inspector.textContent = "Selection cleared. Click two nodes to measure exact geodesic distance.";
    drawDisk();
  });

  // Curvature auto-classifier
  const topoLabels = {
    k3_depth3_tree: "3-ary depth-3 tree (N = 40)",
    grid_5x5: "5×5 planar grid (N = 25)",
    complete_clique_12: "Complete clique K₁₂ (N = 12)",
  };
  document.getElementById("topoGrid").innerHTML = Object.entries(DATA.topologies).map(([k, t]) => `
    <div class="classifier-item">
      <div class="topo-name">${topoLabels[k] || k}</div>
      <div class="topo-metrics">δ_rel = ${t.gromov_delta_rel.toFixed(3)}, κ̄ = ${t.mean_ollivier_ricci >= 0 ? "+" : ""}${t.mean_ollivier_ricci.toFixed(3)}, λ₂ = ${t.fiedler_value.toFixed(3)}</div>
      <span class="geom-tag ${t.recommended_geometry}">${t.recommended_geometry}</span>
    </div>
  `).join("");

  // Booktabs table
  document.getElementById("ablationTable").innerHTML = `
    <thead>
      <tr>
        <th>Embedding condition</th>
        <th class="num">Avg. distortion ↓</th>
        <th class="num">Mult. distortion ↓</th>
        <th class="num">MAP ↑</th>
        <th class="num">Hierarchical acc. ↑</th>
        <th class="num">Spearman ρ ↑</th>
      </tr>
    </thead>
    <tbody>
      ${Object.entries(METHOD_META).map(([k, m]) => {
        const r = s[k];
        const cls = (k === "hyperbolic_fractal_true" || k === "hyperbolic_fractal_spectral") ? "row-win" : "";
        return `<tr class="${cls}">
          <td>${m.full}</td>
          <td class="num">${r.avg_distortion.mean.toFixed(4)}<span class="ci">[${r.avg_distortion.ci_low.toFixed(3)}, ${r.avg_distortion.ci_high.toFixed(3)}]</span></td>
          <td class="num">${r.max_distortion.mean.toFixed(2)}×</td>
          <td class="num">${r.map_score.mean.toFixed(4)}<span class="ci">[${r.map_score.ci_low.toFixed(3)}, ${r.map_score.ci_high.toFixed(3)}]</span></td>
          <td class="num">${r.hierarchical_accuracy.mean.toFixed(4)}</td>
          <td class="num">${r.spearman.mean.toFixed(4)}</td>
        </tr>`;
      }).join("")}
    </tbody>
  `;

  // Provenance ledger
  const claims = Object.values(DATA.sample_blackboard.claims);
  document.getElementById("blackboardList").innerHTML = claims.map((c) => `
    <div class="ledger-row">
      <div>
        <div class="ledger-id">${c.claim_id}</div>
        <div class="ledger-meta">Verified, conformal p = ${c.conformal_p_value}</div>
      </div>
      <div class="ledger-body">
        <p>${c.statement}</p>
        <div class="digest">bytes [${c.anchor.start_byte}, ${c.anchor.end_byte})  sha256:${c.anchor.sha256}</div>
      </div>
      <button type="button" class="copy-btn" data-digest="${c.anchor.sha256}">Copy digest</button>
    </div>
  `).join("");

  document.querySelectorAll(".copy-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      navigator.clipboard?.writeText(btn.dataset.digest).then(() => {
        btn.textContent = "Copied";
        setTimeout(() => { btn.textContent = "Copy digest"; }, 1400);
      });
    });
  });

  drawDisk();
  drawDimChart();
  drawConformalChart();

  // Interactive Poincaré disk hover + click measurement
  const canvas = document.getElementById("poincareCanvas");
  const findNode = (evt) => {
    const rect = canvas.getBoundingClientRect();
    const mx = evt.clientX - rect.left;
    const my = evt.clientY - rect.top;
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
      if (idx >= 0 && SELECTED.length < 2) {
        const raw = DATA.embeddings[ACTIVE_METHOD][idx];
        const norm = Math.hypot(raw[0], raw[1]);
        const lam = METHOD_META[ACTIVE_METHOD].isHyperbolic
          ? (2 / Math.max(1 - norm * norm, 1e-6)).toFixed(2)
          : "1.00";
        inspector.textContent = `${DATA.tree.names[idx]} (depth ${DATA.tree.depths[idx]}): (${raw[0].toFixed(3)}, ${raw[1].toFixed(3)}), ‖x‖ = ${norm.toFixed(3)}, λ = ${lam}`;
      }
    }
  });

  canvas.addEventListener("click", (evt) => {
    const idx = findNode(evt);
    if (idx < 0) return;
    if (SELECTED.length === 2) SELECTED = [];
    SELECTED.push(idx);
    clearBtn.hidden = false;
    drawDisk();
    if (SELECTED.length === 1) {
      inspector.textContent = `Anchor set at ${DATA.tree.names[SELECTED[0]]}. Click a second node to measure geodesic distance.`;
    } else if (SELECTED.length === 2) {
      const [a, b] = SELECTED;
      const pts = DATA.embeddings[ACTIVE_METHOD];
      const d = METHOD_META[ACTIVE_METHOD].isHyperbolic
        ? poincareDist(pts[a], pts[b], 1.0)
        : Math.hypot(pts[a][0] - pts[b][0], pts[a][1] - pts[b][1]);
      const metric = METHOD_META[ACTIVE_METHOD].isHyperbolic ? "Poincaré distance" : "Euclidean distance";
      inspector.textContent = `${DATA.tree.names[a]} to ${DATA.tree.names[b]}: ${metric} = ${d.toFixed(4)} (amber arc)`;
    }
  });

  let resizeTimer = null;
  window.addEventListener("resize", () => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => {
      drawDisk();
      drawDimChart();
      drawConformalChart();
    }, 100);
  });
}

fetch("./data.json")
  .then((r) => {
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    return r.json();
  })
  .then((d) => {
    DATA = d;
    renderDashboard();
  })
  .catch((err) => {
    document.getElementById("diskInspector").textContent =
      `Could not load benchmark data (${err.message}). Run python3 benchmarks/run_benchmarks.py to regenerate docs/data.json.`;
  });
