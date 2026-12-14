"""Self-contained interactive HTML diagnostic report generator."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _safe_json_for_script(payload: dict[str, Any]) -> str:
    return json.dumps(payload, indent=None).replace("</", "<\\/")


_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>quantprobe Diagnostic Report</title>
<style>
  :root {
    --bg: #0b1017;
    --panel: #121923;
    --panel-2: #18212e;
    --border: #253244;
    --text: #e6edf5;
    --muted: #8ea0b5;
    --accent: #38bdf8;
    --accent-2: #34d399;
    --warn: #fbbf24;
    --danger: #f87171;
    --purple: #a78bfa;
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    --sans: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    padding: 24px;
    background: var(--bg);
    color: var(--text);
    font-family: var(--sans);
    line-height: 1.45;
  }
  .container { max-width: 1320px; margin: 0 auto; }
  header {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: flex-start;
    gap: 16px;
    margin-bottom: 22px;
    border-bottom: 1px solid var(--border);
    padding-bottom: 16px;
  }
  h1 { margin: 0 0 6px 0; font-size: 24px; letter-spacing: -0.02em; }
  .subtitle { color: var(--muted); font-size: 13px; font-family: var(--mono); }
  .actions { display: flex; gap: 10px; align-items: center; }
  button {
    background: var(--panel-2);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 8px 14px;
    font-size: 13px;
    cursor: pointer;
    font-weight: 500;
  }
  button:hover { border-color: var(--accent); color: var(--accent); }
  button.active { background: #123047; border-color: var(--accent); color: var(--accent); }
  .cards {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
    gap: 14px;
    margin-bottom: 22px;
  }
  .card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 14px 16px;
  }
  .card-label { font-size: 11px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); }
  .card-val { font-size: 24px; font-weight: 700; margin: 6px 0 4px 0; font-family: var(--mono); }
  .card-sub { font-size: 12px; color: var(--muted); }
  .grid-2 {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 18px;
    margin-bottom: 18px;
  }
  @media (max-width: 980px) { .grid-2 { grid-template-columns: 1fr; } }
  .panel {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 18px;
    margin-bottom: 18px;
  }
  .panel-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
    margin-bottom: 12px;
    flex-wrap: wrap;
  }
  .panel-title { font-size: 16px; font-weight: 600; margin: 0; }
  .panel-desc { font-size: 12px; color: var(--muted); margin: 0 0 12px 0; }
  .svg-box { width: 100%; overflow-x: auto; }
  svg { width: 100%; height: auto; display: block; }
  .legend { display: flex; flex-wrap: wrap; gap: 14px; font-size: 12px; color: var(--muted); margin-top: 8px; }
  .legend-item { display: inline-flex; align-items: center; gap: 6px; }
  .dot { width: 10px; height: 10px; border-radius: 50%; display: inline-block; }
  table { width: 100%; border-collapse: collapse; font-size: 12.5px; font-family: var(--mono); }
  th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); }
  th { color: var(--muted); font-weight: 600; font-size: 11px; text-transform: uppercase; }
  tr:hover td { background: var(--panel-2); }
  .num { text-align: right; }
  .pill {
    display: inline-block;
    padding: 2px 8px;
    border-radius: 999px;
    font-size: 11px;
    font-family: var(--mono);
    border: 1px solid var(--border);
  }
  .pill-good { color: var(--accent-2); border-color: #1f513f; background: #0e2920; }
  .pill-warn { color: var(--warn); border-color: #5c4616; background: #29200b; }
  .pill-bad { color: var(--danger); border-color: #612626; background: #2a1212; }
  .heatmap-wrap { overflow-x: auto; }
  .hm-grid { display: grid; gap: 4px; align-items: center; }
  .hm-cell {
    height: 26px;
    border-radius: 4px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-family: var(--mono);
    font-size: 10.5px;
    color: #f8fafc;
    border: 1px solid rgba(255,255,255,0.06);
  }
  .hm-hdr { font-family: var(--mono); font-size: 11px; color: var(--muted); text-align: center; }
  .tok-list { display: flex; flex-direction: column; gap: 6px; max-height: 280px; overflow-y: auto; }
  .tok-row {
    background: var(--panel-2);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 8px 10px;
    cursor: pointer;
    display: flex;
    justify-content: space-between;
    gap: 10px;
    font-family: var(--mono);
    font-size: 12px;
  }
  .tok-row.selected { border-color: var(--accent); background: #11283c; }
  .tier-row { display: grid; grid-template-columns: 230px 1fr 130px; gap: 12px; align-items: center; margin-bottom: 10px; font-family: var(--mono); font-size: 12px; }
  .tier-bar { display: flex; height: 22px; border-radius: 6px; overflow: hidden; border: 1px solid var(--border); background: #0d141d; }
  .code-block { background: #0d141d; border: 1px solid var(--border); border-radius: 8px; padding: 14px; font-family: var(--mono); font-size: 11.5px; line-height: 1.5; overflow-x: auto; white-space: pre; color: #dbeafe; margin: 0; max-height: 320px; }
  @media (max-width: 720px) { .tier-row { grid-template-columns: 1fr; } }
</style>
</head>
<body>
<div class="container">
  <header>
    <div>
      <h1>quantprobe Diagnostic Report</h1>
      <div class="subtitle" id="header-meta"></div>
    </div>
    <div class="actions">
      <button id="btn-export">Export JSON</button>
    </div>
  </header>

  <section class="cards" id="scorecards"></section>

  <div class="grid-2">
    <section class="panel">
      <div class="panel-head">
        <h2 class="panel-title">Surgical Mixed-Precision Pareto Frontier</h2>
        <div class="actions">
          <button class="active" data-pareto-metric="auto" id="btn-m-auto">Task / Agreement</button>
          <button data-pareto-metric="kl" id="btn-m-kl">Held-Out KL</button>
        </div>
      </div>
      <p class="panel-desc">Effective bits-per-weight vs. held-out fidelity across selection strategies.</p>
      <div class="svg-box" id="pareto-chart"></div>
      <div class="legend" id="pareto-legend"></div>
    </section>

    <section class="panel">
      <div class="panel-head">
        <h2 class="panel-title">Depth Trajectory (Residual Drift &amp; Logit-Lens KL)</h2>
      </div>
      <p class="panel-desc">Where quantization noise enters the residual stream and flips intermediate logit-lens predictions.</p>
      <div class="svg-box" id="layer-chart"></div>
      <div class="legend">
        <span class="legend-item"><span class="dot" style="background:#38bdf8"></span>Residual Rel L2</span>
        <span class="legend-item"><span class="dot" style="background:#fbbf24"></span>Logit-Lens KL</span>
      </div>
    </section>
  </div>

  <section class="panel">
    <div class="panel-head">
      <h2 class="panel-title">Layer &times; Projection Fault Heatmap</h2>
      <div class="subtitle" id="loc-corr-meta"></div>
    </div>
    <p class="panel-desc">Brighter cells contribute higher causal KL divergence when quantized (click or hover cells for exact bytes &amp; SQNR).</p>
    <div class="heatmap-wrap" id="heatmap-box"></div>
  </section>

  <div class="grid-2">
    <section class="panel">
      <div class="panel-head">
        <h2 class="panel-title">Top Sensitive Modules (Ranked)</h2>
      </div>
      <div style="overflow-x:auto; max-height:360px;">
        <table>
          <thead>
            <tr>
              <th>Module</th>
              <th class="num">KL Sens</th>
              <th class="num">Sens/MB</th>
              <th class="num">W SQNR</th>
              <th class="num">+FP16 KB</th>
            </tr>
          </thead>
          <tbody id="mod-tbody"></tbody>
        </table>
      </div>
    </section>

    <section class="panel">
      <div class="panel-head">
        <h2 class="panel-title">Worst Diverging Tokens &amp; Logit-Lens Waterfall</h2>
      </div>
      <p class="panel-desc">Select a diverging token to inspect its layer-by-layer logit-lens KL trajectory.</p>
      <div class="tok-list" id="tok-list"></div>
      <div class="svg-box" id="tok-ll-chart" style="margin-top:12px;"></div>
    </section>
  </div>

  <section class="panel" id="multitier-panel">
    <div class="panel-head">
      <h2 class="panel-title">Multi-Tier Precision Allocation</h2>
      <div class="subtitle" id="multitier-meta"></div>
    </div>
    <p class="panel-desc">Parameter allocation across INT2 / INT3 / INT4 / INT8 / FP16 tiers per Pareto configuration.</p>
    <div id="multitier-bars"></div>
    <div class="legend" id="multitier-legend"></div>
  </section>

  <section class="panel" id="export-panel">
    <div class="panel-head">
      <h2 class="panel-title">Deployment Export Recipes (llama.cpp / torchao / llm-compressor)</h2>
      <div class="actions">
        <button class="active" id="btn-exp-gguf">llama.cpp</button>
        <button id="btn-exp-torchao">torchao</button>
        <button id="btn-exp-vllm">llm-compressor</button>
        <button id="btn-copy-recipe">Copy</button>
      </div>
    </div>
    <div class="subtitle" id="export-meta" style="margin-bottom:10px;"></div>
    <pre class="code-block" id="export-code"></pre>
  </section>

  <section class="panel" id="calib-panel">
    <div class="panel-head">
      <h2 class="panel-title">Calibration Shift &amp; Outlier Channel Audit</h2>
      <div class="subtitle" id="calib-meta"></div>
    </div>
    <div style="overflow-x:auto; max-height:320px;">
      <table>
        <thead>
          <tr>
            <th>Module</th>
            <th class="num">Cal Kurt</th>
            <th class="num">Tgt Kurt</th>
            <th class="num">Max Amp</th>
            <th class="num">Overflow</th>
            <th class="num">Sal Cos</th>
            <th class="num">AWQ Gap dB</th>
          </tr>
        </thead>
        <tbody id="calib-tbody"></tbody>
      </table>
    </div>
  </section>
</div>

<script id="qp-data" type="application/json">__QUANTPROBE_DATA__</script>
<script>
const DATA = JSON.parse(document.getElementById("qp-data").textContent);

function fmt(x, d = 3) {
  if (x === null || x === undefined || Number.isNaN(x)) return "-";
  return Number(x).toFixed(d);
}
function pct(x) {
  if (x === null || x === undefined || Number.isNaN(x)) return "-";
  return (Number(x) * 100).toFixed(1) + "%";
}

// Header meta
const trace = DATA.trace || {};
const loc = DATA.localization || {};
const opt = DATA.optimization || {};
const cal = DATA.calibration || null;
document.getElementById("header-meta").textContent =
  `arch=${trace.arch_name || "?"} · quant=${trace.quant_label || opt.quant_label || "?"} · scenario=${DATA.scenario || "model-audit"} · device=${DATA.device || "-"}`;

document.getElementById("btn-export").addEventListener("click", () => {
  const blob = new Blob([JSON.stringify(DATA, null, 2)], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "quantprobe-report.json";
  a.click();
});

// Scorecards
const cardsEl = document.getElementById("scorecards");
const pts = opt.points || [];
const q0 = pts.find(p => p.target_keep_ratio === 0);
const qRef = pts.find(p => p.target_keep_ratio === 1);
const qpLow = pts
  .filter(p =>
    ["quantprobe_multitier", "quantprobe_greedy", "quantprobe"].includes(p.strategy) &&
    p.achieved_ref_fraction < 0.99 &&
    (p.target_keep_ratio > 1.0 ? p.effective_bpw <= 5.25 : p.target_keep_ratio > 0 && p.target_keep_ratio <= 0.25)
  )
  .sort((a, b) => {
    const ta = a.task_pass_rate ?? a.heldout_top1_agreement;
    const tb = b.task_pass_rate ?? b.heldout_top1_agreement;
    if (Math.abs(tb - ta) > 1e-6) return tb - ta;
    return a.heldout_kl - b.heldout_kl;
  })[0];

const cardSpecs = [
  {
    label: "Uniform Quantized",
    val: q0 ? (q0.task_pass_rate !== null ? pct(q0.task_pass_rate) : pct(q0.heldout_top1_agreement)) : pct(1 - (trace.summary?.top1_flip_rate || 0)),
    sub: q0 ? `KL ${fmt(q0.heldout_kl, 4)} · ${fmt(q0.effective_bpw, 2)} bpw` : `KL ${fmt(trace.summary?.mean_kl, 4)}`
  },
  {
    label: "Surgical Repair (quantprobe)",
    val: qpLow ? (qpLow.task_pass_rate !== null ? pct(qpLow.task_pass_rate) : pct(qpLow.heldout_top1_agreement)) : "-",
    sub: qpLow ? `Keep ${pct(qpLow.achieved_ref_fraction)} FP16 · ${fmt(qpLow.effective_bpw, 2)} bpw · KL ${fmt(qpLow.heldout_kl, 4)}` : "No budget sweep"
  },
  {
    label: "Reference Baseline",
    val: qRef ? (qRef.task_pass_rate !== null ? pct(qRef.task_pass_rate) : "100.0%") : (DATA.ref_accuracy !== undefined ? pct(DATA.ref_accuracy) : "-"),
    sub: qRef ? `${fmt(qRef.active_mb, 2)} MB · ${fmt(qRef.effective_bpw, 2)} bpw` : "Full precision"
  },
  {
    label: "Top-1 Flip / Margin Collapse",
    val: pct(trace.summary?.top1_flip_rate),
    sub: `Margin collapse ${pct(trace.summary?.margin_collapse_rate)} · Max KL ${fmt(trace.summary?.max_kl, 3)}`
  },
  {
    label: "Calib Shift (Max Amp)",
    val: cal ? `${fmt(cal.summary?.max_channel_amplification, 2)}x` : "-",
    sub: cal ? `AWQ gap ${fmt(cal.summary?.mean_awq_sqnr_gap_db, 2)} dB · Cos ${fmt(cal.summary?.mean_salience_cosine_sim, 3)}` : "Not audited"
  }
];
cardsEl.innerHTML = cardSpecs.map(c => `
  <div class="card">
    <div class="card-label">${c.label}</div>
    <div class="card-val">${c.val}</div>
    <div class="card-sub">${c.sub}</div>
  </div>
`).join("");

// Pareto SVG chart
const STRAT_COLORS = {
  quantprobe: "#34d399",
  quantprobe_multitier: "#34d399",
  quantprobe_greedy: "#2dd4bf",
  quantprobe_binary: "#60a5fa",
  mse_multitier: "#f59e0b",
  uniform_int4: "#94a3b8",
  first_last: "#38bdf8",
  weight_mse: "#fbbf24",
  random: "#f87171"
};
let paretoMode = "auto";

function renderPareto() {
  const box = document.getElementById("pareto-chart");
  const leg = document.getElementById("pareto-legend");
  if (!pts.length) {
    box.innerHTML = "<div class='subtitle'>No optimization sweep points available.</div>";
    return;
  }
  const hasTask = pts.some(p => p.task_pass_rate !== null && p.task_pass_rate !== undefined);
  const useTask = paretoMode === "auto" && hasTask;
  const useAgree = paretoMode === "auto" && !hasTask;

  const yVal = p => useTask ? p.task_pass_rate : (useAgree ? p.heldout_top1_agreement : p.heldout_kl);
  const yLabel = useTask ? "Held-Out Task Pass Rate" : (useAgree ? "Top-1 Agreement" : "Held-Out Mean KL");

  const W = 580, H = 260, pad = { l: 54, r: 20, t: 18, b: 36 };
  const xs = pts.map(p => p.effective_bpw);
  const ys = pts.map(yVal);
  const xMin = Math.min(...xs), xMax = Math.max(...xs) || xMin + 1;
  const yMin = paretoMode === "kl" ? 0 : Math.min(0, ...ys);
  const yMax = paretoMode === "kl" ? (Math.max(...ys) * 1.1 || 1.0) : Math.max(1.0, ...ys);

  const sx = x => pad.l + ((x - xMin) / Math.max(1e-6, xMax - xMin)) * (W - pad.l - pad.r);
  const sy = y => H - pad.b - ((y - yMin) / Math.max(1e-6, yMax - yMin)) * (H - pad.t - pad.b);

  let grid = "";
  for (let i = 0; i <= 4; i++) {
    const gy = pad.t + (i / 4) * (H - pad.t - pad.b);
    const val = yMax - (i / 4) * (yMax - yMin);
    grid += `<line x1="${pad.l}" y1="${gy}" x2="${W - pad.r}" y2="${gy}" stroke="#223042" stroke-dasharray="3,3" />`;
    grid += `<text x="${pad.l - 8}" y="${gy + 4}" text-anchor="end" fill="#8ea0b5" font-size="10" font-family="monospace">${paretoMode === "kl" ? fmt(val, 2) : pct(val)}</text>`;
  }
  for (let i = 0; i <= 4; i++) {
    const gx = pad.l + (i / 4) * (W - pad.l - pad.r);
    const val = xMin + (i / 4) * (xMax - xMin);
    grid += `<text x="${gx}" y="${H - 12}" text-anchor="middle" fill="#8ea0b5" font-size="10" font-family="monospace">${fmt(val, 1)} bpw</text>`;
  }

  const strategies = opt.strategies || [...new Set(pts.map(p => p.strategy))];
  let paths = "";
  for (const st of strategies) {
    const sPts = pts.filter(p => p.strategy === st).sort((a, b) => a.effective_bpw - b.effective_bpw);
    const color = STRAT_COLORS[st] || "#a78bfa";
    const d = sPts.map((p, idx) => `${idx === 0 ? "M" : "L"}${sx(p.effective_bpw).toFixed(1)},${sy(yVal(p)).toFixed(1)}`).join(" ");
    paths += `<path d="${d}" fill="none" stroke="${color}" stroke-width="2.4" />`;
    for (const p of sPts) {
      paths += `<circle cx="${sx(p.effective_bpw).toFixed(1)}" cy="${sy(yVal(p)).toFixed(1)}" r="4" fill="${color}"><title>${st} · keep=${pct(p.achieved_ref_fraction)} · ${fmt(p.effective_bpw, 2)} bpw · ${yLabel}=${paretoMode === "kl" ? fmt(yVal(p), 4) : pct(yVal(p))}</title></circle>`;
    }
  }
  box.innerHTML = `<svg viewBox="0 0 ${W} ${H}">${grid}${paths}</svg>`;
  leg.innerHTML = strategies.map(st => `<span class="legend-item"><span class="dot" style="background:${STRAT_COLORS[st] || "#a78bfa"}"></span>${st}</span>`).join("");
}

document.getElementById("btn-m-auto").addEventListener("click", (e) => {
  paretoMode = "auto";
  e.target.classList.add("active");
  document.getElementById("btn-m-kl").classList.remove("active");
  renderPareto();
});
document.getElementById("btn-m-kl").addEventListener("click", (e) => {
  paretoMode = "kl";
  e.target.classList.add("active");
  document.getElementById("btn-m-auto").classList.remove("active");
  renderPareto();
});
renderPareto();

// Depth layer chart
function renderLayerChart() {
  const box = document.getElementById("layer-chart");
  const lp = trace.layer_profile || [];
  if (!lp.length) {
    box.innerHTML = "<div class='subtitle'>No transformer blocks detected.</div>";
    return;
  }
  const W = 580, H = 260, pad = { l: 48, r: 48, t: 18, b: 34 };
  const xs = lp.map(l => l.layer_idx);
  const rels = lp.map(l => l.rel_l2);
  const lls = lp.map(l => l.logit_lens_kl ?? 0);
  const maxRel = Math.max(...rels, 1e-4) * 1.1;
  const maxLL = Math.max(...lls, 1e-4) * 1.1;

  const sx = x => pad.l + (x / Math.max(1, xs.length - 1)) * (W - pad.l - pad.r);
  const syR = y => H - pad.b - (y / maxRel) * (H - pad.t - pad.b);
  const syL = y => H - pad.b - (y / maxLL) * (H - pad.t - pad.b);

  let grid = "";
  for (let i = 0; i <= 4; i++) {
    const gy = pad.t + (i / 4) * (H - pad.t - pad.b);
    grid += `<line x1="${pad.l}" y1="${gy}" x2="${W - pad.r}" y2="${gy}" stroke="#223042" stroke-dasharray="3,3" />`;
    grid += `<text x="${pad.l - 6}" y="${gy + 4}" text-anchor="end" fill="#38bdf8" font-size="10" font-family="monospace">${fmt(maxRel * (1 - i / 4), 2)}</text>`;
    grid += `<text x="${W - pad.r + 6}" y="${gy + 4}" text-anchor="start" fill="#fbbf24" font-size="10" font-family="monospace">${fmt(maxLL * (1 - i / 4), 2)}</text>`;
  }
  lp.forEach((l, i) => {
    if (lp.length <= 12 || i % Math.ceil(lp.length / 8) === 0 || i === lp.length - 1) {
      grid += `<text x="${sx(l.layer_idx)}" y="${H - 12}" text-anchor="middle" fill="#8ea0b5" font-size="10" font-family="monospace">L${l.layer_idx}</text>`;
    }
  });
  const dRel = lp.map((l, i) => `${i === 0 ? "M" : "L"}${sx(l.layer_idx).toFixed(1)},${syR(l.rel_l2).toFixed(1)}`).join(" ");
  const dLL = lp.map((l, i) => `${i === 0 ? "M" : "L"}${sx(l.layer_idx).toFixed(1)},${syL(l.logit_lens_kl ?? 0).toFixed(1)}`).join(" ");
  box.innerHTML = `<svg viewBox="0 0 ${W} ${H}">${grid}<path d="${dRel}" fill="none" stroke="#38bdf8" stroke-width="2.4"/><path d="${dLL}" fill="none" stroke="#fbbf24" stroke-width="2.4"/></svg>`;
}
renderLayerChart();

// Heatmap
function renderHeatmap() {
  const mods = loc.modules || [];
  const box = document.getElementById("heatmap-box");
  const corrMeta = document.getElementById("loc-corr-meta");
  const corrs = loc.rank_correlations || {};
  corrMeta.textContent =
    `method=${loc.method || "?"} · Spearman(vs Taylor)=${fmt(corrs.spearman_vs_taylor, 3)} · Spearman(vs WeightMSE)=${fmt(corrs.spearman_vs_weight_mse, 3)}`;

  if (!mods.length) {
    box.innerHTML = "<div class='subtitle'>No module sensitivities recorded.</div>";
    return;
  }
  const layers = [...new Set(mods.map(m => m.layer_idx).filter(x => x !== null))].sort((a, b) => a - b);
  const projs = [...new Set(mods.map(m => m.proj_type))];
  const maxSens = Math.max(...mods.map(m => m.kl_sensitivity), 1e-9);
  const lookup = {};
  mods.forEach(m => { lookup[`${m.layer_idx}::${m.proj_type}`] = m; });

  const cols = projs.length + 1;
  let html = `<div class="hm-grid" style="grid-template-columns: 56px repeat(${projs.length}, minmax(72px, 1fr));">`;
  html += `<div class="hm-hdr">Layer</div>` + projs.map(p => `<div class="hm-hdr">${p}</div>`).join("");
  for (const l of layers) {
    html += `<div class="hm-hdr">L${l}</div>`;
    for (const p of projs) {
      const m = lookup[`${l}::${p}`];
      if (!m) {
        html += `<div class="hm-cell" style="background:#10161e">-</div>`;
      } else {
        const ratio = Math.min(1, Math.sqrt(m.kl_sensitivity / maxSens));
        const bg = `rgba(248, 113, 113, ${(0.12 + 0.78 * ratio).toFixed(2)})`;
        html += `<div class="hm-cell" style="background:${bg}" title="${m.name} · KL=${fmt(m.kl_sensitivity, 5)} · W_SQNR=${fmt(m.weight_sqnr_db, 1)}dB · +${(m.extra_fp16_bytes/1024).toFixed(0)}KB">${fmt(m.kl_sensitivity, 3)}</div>`;
      }
    }
  }
  html += "</div>";
  box.innerHTML = html;

  const tbody = document.getElementById("mod-tbody");
  tbody.innerHTML = mods.slice(0, 20).map(m => `
    <tr>
      <td>${m.name}</td>
      <td class="num">${fmt(m.kl_sensitivity, 5)}</td>
      <td class="num">${fmt(m.sensitivity_per_mb, 2)}</td>
      <td class="num">${fmt(m.weight_sqnr_db, 1)} dB</td>
      <td class="num">${(m.extra_fp16_bytes / 1024).toFixed(1)}</td>
    </tr>
  `).join("");
}
renderHeatmap();

// Worst tokens & per-token logit-lens chart
function renderTokens() {
  const toks = trace.worst_tokens || [];
  const listEl = document.getElementById("tok-list");
  const chartEl = document.getElementById("tok-ll-chart");
  if (!toks.length) {
    listEl.innerHTML = "<div class='subtitle'>No token divergences captured.</div>";
    return;
  }
  function drawTokenLL(tok) {
    const arr = tok.layer_logit_lens_kl || [];
    if (!arr.length) {
      chartEl.innerHTML = "<div class='subtitle'>Logit-lens trajectory unavailable for this token.</div>";
      return;
    }
    const W = 520, H = 140, pad = { l: 40, r: 16, t: 12, b: 26 };
    const mx = Math.max(...arr, 1e-4) * 1.1;
    const sx = i => pad.l + (i / Math.max(1, arr.length - 1)) * (W - pad.l - pad.r);
    const sy = y => H - pad.b - (y / mx) * (H - pad.t - pad.b);
    const d = arr.map((v, i) => `${i === 0 ? "M" : "L"}${sx(i).toFixed(1)},${sy(v).toFixed(1)}`).join(" ");
    chartEl.innerHTML = `<svg viewBox="0 0 ${W} ${H}">
      <line x1="${pad.l}" y1="${H-pad.b}" x2="${W-pad.r}" y2="${H-pad.b}" stroke="#253244"/>
      <path d="${d}" fill="none" stroke="#a78bfa" stroke-width="2.4"/>
      <text x="${pad.l}" y="${pad.t+8}" fill="#8ea0b5" font-size="10" font-family="monospace">max LL-KL ${fmt(mx/1.1, 3)}</text>
      <text x="${W/2}" y="${H-6}" text-anchor="middle" fill="#8ea0b5" font-size="10" font-family="monospace">Layer 0 → ${arr.length - 1}</text>
    </svg>`;
  }

  listEl.innerHTML = toks.map((t, idx) => {
    const refLbl = t.ref_top1_text !== null ? JSON.stringify(t.ref_top1_text) : `#${t.ref_top1_id}`;
    const qLbl = t.quant_top1_text !== null ? JSON.stringify(t.quant_top1_text) : `#${t.quant_top1_id}`;
    return `<div class="tok-row ${idx === 0 ? "selected" : ""}" data-idx="${idx}">
      <span>b${t.batch_idx}@${t.seq_pos}: ${refLbl} → ${qLbl}</span>
      <span>KL=${fmt(t.kl_div, 3)} | m:${fmt(t.margin_ref, 2)}→${fmt(t.margin_quant, 2)}</span>
    </div>`;
  }).join("");
  drawTokenLL(toks[0]);

  listEl.querySelectorAll(".tok-row").forEach(el => {
    el.addEventListener("click", () => {
      listEl.querySelectorAll(".tok-row").forEach(r => r.classList.remove("selected"));
      el.classList.add("selected");
      drawTokenLL(toks[Number(el.dataset.idx)]);
    });
  });
}
renderTokens();

// Calibration shift table
function renderCalibration() {
  const panel = document.getElementById("calib-panel");
  if (!cal || !(cal.modules || []).length) {
    panel.style.display = "none";
    return;
  }
  const s = cal.summary || {};
  document.getElementById("calib-meta").textContent =
    `mean kurt: ${fmt(s.mean_calib_kurtosis, 1)} → ${fmt(s.mean_target_kurtosis, 1)} · overlap=${pct(s.mean_outlier_channel_overlap)} · mean AWQ gap=${fmt(s.mean_awq_sqnr_gap_db, 2)} dB`;
  document.getElementById("calib-tbody").innerHTML = cal.modules.slice(0, 20).map(m => `
    <tr>
      <td>${m.name}</td>
      <td class="num">${fmt(m.calib_kurtosis, 1)}</td>
      <td class="num">${fmt(m.target_kurtosis, 1)}</td>
      <td class="num">${fmt(m.max_channel_amplification, 2)}x</td>
      <td class="num">${pct(m.channel_peak_overflow_rate)}</td>
      <td class="num">${fmt(m.salience_cosine_sim, 3)}</td>
      <td class="num">${fmt(m.sqnr_gap_db, 2)}</td>
    </tr>
  `).join("");
}
renderCalibration();

// Multi-tier allocation bars
function renderMultiTier() {
  const panel = document.getElementById("multitier-panel");
  const tierPts = pts.filter(p => p.tier_breakdown && Object.keys(p.tier_breakdown).length > 0);
  if (!tierPts.length) {
    panel.style.display = "none";
    return;
  }
  const TIER_COLORS = { ref: "#34d399", int8: "#38bdf8", int4: "#a78bfa", int3: "#fbbf24", int2: "#f87171" };
  const TIER_ORDER = ["ref", "int8", "int4", "int3", "int2"];
  document.getElementById("multitier-meta").textContent = `${tierPts.length} multi-tier configurations evaluated`;
  document.getElementById("multitier-bars").innerHTML = tierPts.map(p => {
    const tb = p.tier_breakdown || {};
    const tierFrac = t => {
      const v = tb[t];
      if (!v) return 0;
      return typeof v === "object" ? Number(v.weight_fraction || 0) : Number(v || 0);
    };
    const segs = TIER_ORDER.filter(t => tierFrac(t) > 0.001).map(t => {
      const w = (tierFrac(t) * 100).toFixed(1);
      return `<div style="width:${w}%;background:${TIER_COLORS[t] || '#64748b'};display:flex;align-items:center;justify-content:center;color:#0b1017;font-weight:700;font-size:10px;" title="${t}: ${w}%">${Number(w) >= 8 ? t : ""}</div>`;
    }).join("");
    const metric = p.task_pass_rate !== null && p.task_pass_rate !== undefined
      ? `${pct(p.task_pass_rate)} · KL ${fmt(p.heldout_kl, 3)}`
      : `KL ${fmt(p.heldout_kl, 3)}`;
    return `<div class="tier-row">
      <div>${p.strategy} (${fmt(p.effective_bpw, 2)} bpw)</div>
      <div class="tier-bar">${segs}</div>
      <div style="text-align:right">${metric}</div>
    </div>`;
  }).join("");
  document.getElementById("multitier-legend").innerHTML = TIER_ORDER
    .map(t => `<span class="legend-item"><span class="dot" style="background:${TIER_COLORS[t]}"></span>${t.toUpperCase()}</span>`)
    .join("");
}
renderMultiTier();

// Deployment export recipe preview
function renderExportPanel() {
  const panel = document.getElementById("export-panel");
  const codeEl = document.getElementById("export-code");
  const metaEl = document.getElementById("export-meta");
  const savedExp = DATA.exports || null;

  let recipes = null;
  if (savedExp && savedExp.llamacpp && savedExp.torchao && savedExp.llm_compressor) {
    recipes = {
      meta: savedExp.meta || {},
      gguf: savedExp.llamacpp.command || "",
      torchao: savedExp.torchao.python_snippet || "",
      vllm: JSON.stringify(savedExp.llm_compressor, null, 2)
    };
  } else if (qpLow) {
    const baseBits = (DATA.quant_config && DATA.quant_config.bits) || 4;
    const baseTier = `int${baseBits}`;
    const pMap = qpLow.precision_map || Object.fromEntries((loc.modules || []).map(m => [m.name, (qpLow.ref_modules || []).includes(m.name) ? "ref" : baseTier]));
    const GGUF_T = { ref: "f16", int8: "q8_0", int4: "q4_k", int3: "q3_k", int2: "iq2_xs" };
    const HF_PROJ = { q_proj: "attn_q", k_proj: "attn_k", v_proj: "attn_v", o_proj: "attn_output", gate_proj: "ffn_gate", up_proj: "ffn_up", down_proj: "ffn_down", c_attn: "attn_qkv", c_fc: "ffn_up" };
    const toGguf = name => {
      const clean = name.replace(/\.weight$/, "");
      if (clean === "lm_head" || clean === "output") return "output.weight";
      const m = clean.match(/(?:layers|blocks|h)\.(\d+)\./);
      const leaf = clean.split(".").pop();
      if (m) {
        const p = leaf === "c_proj" ? (clean.includes(".attn.") ? "attn_output" : "ffn_down") : (HF_PROJ[leaf] || leaf);
        return `blk.${m[1]}.${p}.weight`;
      }
      return `${clean}.weight`;
    };
    const flags = Object.entries(pMap).filter(([, t]) => t !== baseTier).sort(([a], [b]) => a.localeCompare(b))
      .map(([n, t]) => `--tensor-type ${toGguf(n)}=${GGUF_T[t] || "f16"}`);
    const basePreset = { int2: "IQ2_XS", int3: "Q3_K_M", int4: "Q4_K_M", int8: "Q8_0" }[baseTier] || "Q4_K_M";
    const stem = String(DATA.model || DATA.scenario || "model").split("/").pop().replace(/[^A-Za-z0-9._-]+/g, "-");
    const ggufCmd = ["llama-quantize", ...flags, `${stem}-f16.gguf`, `${stem}-quantprobe-${basePreset.toLowerCase()}.gguf`, basePreset].join(" \\\n  ");
    const refs = Object.entries(pMap).filter(([, t]) => t === "ref").map(([n]) => n).sort();
    const int8s = Object.entries(pMap).filter(([, t]) => t === "int8").map(([n]) => n).sort();
    const taoSnippet = `KEEP_REF_MODULES = set(${JSON.stringify(refs, null, 2)})\nINT8_MODULES = set(${JSON.stringify(int8s, null, 2)})\n# Apply Int8WeightOnlyConfig to INT8_MODULES and Int4WeightOnlyConfig elsewhere`;
    const schemeOverrides = Object.fromEntries(Object.entries(pMap).filter(([, t]) => t !== "ref").map(([n, t]) => [n, t === "int8" ? "W8A16" : (t === "int4" ? "W4A16" : t.toUpperCase())]));
    recipes = {
      meta: { strategy: qpLow.strategy, effective_bpw: qpLow.effective_bpw, overrides: flags.length },
      gguf: ggufCmd,
      torchao: taoSnippet,
      vllm: JSON.stringify({ ignore: refs, scheme_overrides: schemeOverrides }, null, 2)
    };
  }

  if (!recipes) {
    panel.style.display = "none";
    return;
  }
  let expTab = "gguf";
  const showExp = () => {
    codeEl.textContent = recipes[expTab] || "";
    const m = recipes.meta || {};
    metaEl.textContent = `strategy=${m.strategy || "?"} · effective=${fmt(m.effective_bpw, 2)} bpw · run 'quantprobe export <results.json>' to write files`;
  };
  showExp();
  const tabBtns = { gguf: "btn-exp-gguf", torchao: "btn-exp-torchao", vllm: "btn-exp-vllm" };
  Object.entries(tabBtns).forEach(([key, bid]) => {
    document.getElementById(bid).addEventListener("click", () => {
      expTab = key;
      Object.values(tabBtns).forEach(id => document.getElementById(id).classList.remove("active"));
      document.getElementById(bid).classList.add("active");
      showExp();
    });
  });
  document.getElementById("btn-copy-recipe").addEventListener("click", async () => {
    try { await navigator.clipboard.writeText(codeEl.textContent); } catch (_) {}
  });
}
renderExportPanel();
</script>
</body>
</html>
"""


def generate_report(payload: dict[str, Any], output_path: str | Path) -> Path:
    """Render a self-contained interactive HTML diagnostic report to `output_path`."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    html = _HTML_TEMPLATE.replace("__QUANTPROBE_DATA__", _safe_json_for_script(payload))
    out.write_text(html, encoding="utf-8")
    return out
