/* MMOSC web front end: Pyodide runs the mmosc Python package, Plotly draws.
 *
 * One model (the generalised, corrected one) drives every view. The
 * "Thesis 2022" case study locks the star to the thesis T Tauri parameters;
 * inside it, "Show original 2022 results" adds the published numbers for
 * comparison (dashed loops, a 2022 curve, and the comparison panel).
 */
"use strict";

const PY_FILES = ["__init__", "legendre", "stars", "thesis2022", "corrected", "extended", "api"];

// Reference dark palette (dataviz skill): categorical slots in fixed order.
const C = {
  surface: "#191919", page: "#0b0b0b", ink: "#efefef", ink2: "#9c9c9c",
  grid: "#303030", axis: "#474747",
  series: ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b"],
  star: "#d9a441",
  // neutral one-hue ramp for density, so the categorical loop colours stay legible on top
  seqGray: [[0, "#262626"], [0.5, "#6b6b6b"], [1, "#d9d9d9"]],
  diverge: [[0, "#1b64be"], [0.5, "#383838"], [1, "#eb6263"]],
};
const MODEL = { cur: C.series[0], orig: C.series[1] };   // corrected vs 2022 in comparisons

const CONTROLS = [
  { key: "mass", label: "Mass", unit: "M☉", min: 0.08, max: 5, log: true },
  { key: "radius", label: "Radius", unit: "R☉", min: 0.1, max: 6, log: true },
  { key: "t_corona", label: "Corona temperature", unit: "MK", min: 0.5e6, max: 3e7, log: true, factor: 1e6 },
  { key: "p_rot", label: "Rotation period", unit: "d", min: 0.2, max: 40, log: true },
  { key: "b_pole", label: "Polar field B★", unit: "G", min: 1, max: 5000, log: true },
  { key: "K", label: "Base pressure K (p₀ = K B²)", unit: "", min: 1e-7, max: 1e-1, log: true },
  { key: "lam", label: "Radiative loss Λ(T)", unit: "erg cm³/s", min: 3e-24, max: 3e-22, log: true },
  { key: "t_eff", label: "Photosphere T_eff (for L_bol)", unit: "K", min: 2500, max: 12000, log: false },
];
const L_NAMES = { 1: "dipole", 2: "quadrupole", 3: "octupole", 4: "hexadecapole" };

const state = {
  l: 1, preset: "ttauri", star: null, tab: "2d",
  result: null, sweep: null, rotate: true, envelope: true,
  thesis: false, showOriginal: false, original: null, comparison: null, saved: null,
};
let pyodide = null, api = null, presets = null;

// ---------------------------------------------------------------- helpers
const $ = (s) => document.querySelector(s);
function setStatus(msg, kind) {
  const el = $("#status");
  if (!msg) { el.classList.add("hidden"); return; }
  el.classList.remove("hidden");
  el.classList.toggle("error", kind === "error");
  $("#status-text").textContent = msg;
}
function fmt(v, d = 3) {
  if (v === null || v === undefined || !isFinite(v)) return "—";
  const a = Math.abs(v);
  if (a !== 0 && (a < 1e-2 || a >= 1e5)) {
    const [m, e] = v.toExponential(d - 1).split("e");
    return `${m}×10${sup(e)}`;
  }
  return Number(v.toPrecision(d)).toString();
}
function sup(e) {
  const map = { "-": "⁻", "+": "", 0: "⁰", 1: "¹", 2: "²", 3: "³", 4: "⁴", 5: "⁵", 6: "⁶", 7: "⁷", 8: "⁸", 9: "⁹" };
  return String(e).split("").map((c) => map[c] ?? c).join("");
}
function slotColor(q, l) { return C.series[Math.min(q, l - 1 - q) % C.series.length]; }
function lName(l) { return L_NAMES[l] || `multipole l = ${l}`; }
const cap = (s) => s[0].toUpperCase() + s.slice(1);
const nextFrame = () => new Promise((r) => requestAnimationFrame(() => setTimeout(r, 0)));

function baseLayout(extra = {}) {
  return Object.assign({
    paper_bgcolor: C.surface, plot_bgcolor: C.surface,
    font: { family: "system-ui, -apple-system, Segoe UI, sans-serif", color: C.ink, size: 12 },
    margin: { l: 60, r: 20, t: 36, b: 48 },
    hoverlabel: { bgcolor: "#222", bordercolor: C.axis, font: { color: C.ink } },
    uirevision: "keep",
  }, extra);
}
function axis(title, extra = {}) {
  return Object.assign({
    title: { text: title, font: { color: C.ink2 } }, gridcolor: C.grid, linecolor: C.axis,
    zerolinecolor: C.grid, tickfont: { color: C.ink2 },
  }, extra);
}
const LEGEND = { orientation: "h", y: 1.02, x: 1, xanchor: "right", yanchor: "bottom", font: { color: C.ink2 } };
const PLOT_CFG = { responsive: true, displaylogo: false, modeBarButtonsToRemove: ["lasso2d", "select2d"] };

function legendreP(l, x) {
  let p0 = 1, p1 = x;
  if (l === 0) return 1;
  for (let n = 1; n < l; n++) { const p2 = ((2 * n + 1) * x * p1 - n * p0) / (n + 1); p0 = p1; p1 = p2; }
  return p1;
}

// ---------------------------------------------------------------- boot
async function boot() {
  try {
    setStatus("Loading Python runtime (Pyodide)…");
    pyodide = await loadPyodide();
    setStatus("Loading NumPy…");
    await pyodide.loadPackage("numpy");
    setStatus("Loading model code…");
    pyodide.FS.mkdirTree("/home/pyodide/mmosc");
    const ver = Date.now();
    await Promise.all(PY_FILES.map(async (f) => {
      const res = await fetch(`mmosc/${f}.py?v=${ver}`);
      if (!res.ok) throw new Error(`could not fetch mmosc/${f}.py`);
      pyodide.FS.writeFile(`/home/pyodide/mmosc/${f}.py`, await res.text());
    }));
    pyodide.runPython("import sys; sys.path.insert(0, '/home/pyodide')");
    api = pyodide.pyimport("mmosc.api");
    presets = JSON.parse(api.presets());
    buildControls();
    applyPreset("ttauri");
  } catch (err) {
    console.error(err);
    setStatus("Failed to start: " + err.message, "error");
  }
}

// ---------------------------------------------------------------- controls
function sliderToValue(c, s) {
  const t = s / 1000;
  return c.log ? c.min * Math.pow(c.max / c.min, t) : c.min + (c.max - c.min) * t;
}
function valueToSlider(c, v) {
  v = Math.min(c.max, Math.max(c.min, v));
  const t = c.log ? Math.log(v / c.min) / Math.log(c.max / c.min) : (v - c.min) / (c.max - c.min);
  return Math.round(t * 1000);
}
function showValue(c, v) { return `${fmt(c.factor ? v / c.factor : v, 3)} ${c.unit}`.trim(); }

function buildControls() {
  const sel = $("#preset");
  sel.innerHTML = Object.entries(presets).map(([k, p]) => `<option value="${k}">${p.name}</option>`).join("");
  sel.addEventListener("change", () => applyPreset(sel.value));

  $("#sliders").innerHTML = CONTROLS.map((c) => `
    <div class="field" data-key="${c.key}">
      <div class="row"><span class="lbl">${c.label}</span><output id="out-${c.key}"></output></div>
      <input type="range" id="in-${c.key}" min="0" max="1000" step="1" aria-label="${c.label}">
    </div>`).join("");
  for (const c of CONTROLS) {
    $(`#in-${c.key}`).addEventListener("input", (e) => {
      const v = sliderToValue(c, +e.target.value);
      state.star = Object.assign({}, state.star, { [c.key]: v });
      $(`#out-${c.key}`).textContent = showValue(c, v);
      changed();
    });
  }
  $("#l").addEventListener("input", (e) => { state.l = +e.target.value; updateLLabel(); changed(false); });
  $("#reset").addEventListener("click", () => applyPreset(state.preset));

  $("#thesis-btn").addEventListener("click", () => (state.thesis ? exitThesis() : enterThesis()));
  $("#thesis-exit").addEventListener("click", exitThesis);
  $("#show-original").addEventListener("change", (e) => setShowOriginal(e.target.checked));

  document.querySelectorAll(".tabs button").forEach((b) => b.addEventListener("click", () => selectTab(b.dataset.tab)));
  $("#rotate").addEventListener("change", (e) => { state.rotate = e.target.checked; if (state.rotate) spin(); });
  $("#envelope").addEventListener("change", (e) => { state.envelope = e.target.checked; render(); });
  $("#loop-select").addEventListener("change", () => renderPressure());
  window.addEventListener("resize", resizeAll);
  buildExtControls();
}

function resizeAll() {
  for (const id of ["plot2d", "plot3d", "plotP", "plotBeta", "plotLx", "plotV", "plotCmp", "plotExt3d", "plotLC", "plotSweep"]) {
    const el = document.getElementById(id);
    if (el && el.data && el.offsetParent) Plotly.Plots.resize(el);
  }
}

function updateLLabel() { $("#l-out").textContent = `${state.l} · ${lName(state.l)}`; }

function applyPreset(key) {
  state.preset = key;
  $("#preset").value = key;
  state.star = Object.assign({}, presets[key]);
  syncSliders();
  const note = $("#preset-note");
  note.textContent = state.star.note || "";
  note.classList.toggle("warn", state.star.dynamo === false);
  $("#l").value = state.l;
  updateLLabel();
  changed();
}
function syncSliders() {
  for (const c of CONTROLS) {
    $(`#in-${c.key}`).value = valueToSlider(c, state.star[c.key]);
    $(`#out-${c.key}`).textContent = showValue(c, state.star[c.key]);
  }
}
function setLocked(locked) {
  $("#preset").disabled = locked;
  $("#reset").hidden = locked;
  $("#locked-note").hidden = !locked;
  for (const c of CONTROLS) $(`#in-${c.key}`).disabled = locked;
}

// ---------------------------------------------------------------- thesis view
async function enterThesis() {
  state.saved = { preset: state.preset, star: state.star };
  state.thesis = true;
  document.body.classList.add("thesis");
  $("#thesis-btn").setAttribute("aria-pressed", "true");
  $("#thesis-banner").hidden = false;
  applyPreset("ttauri");
  setLocked(true);
  const cmp = await ensureComparison();
  const c = cmp.corrected.logLx;
  $("#thesis-claim").textContent =
    `As the field becomes more complex, the closed corona shrinks and log Lₓ falls from ` +
    `${c[0].toFixed(1)} (dipole) to ${c[c.length - 1].toFixed(1)} (l = ${cmp.l.length}): ` +
    `more multipolar fields mean weaker X-ray emission, as the thesis argued.`;
  resizeAll();
}
function exitThesis() {
  state.thesis = false;
  document.body.classList.remove("thesis");
  $("#thesis-btn").setAttribute("aria-pressed", "false");
  $("#thesis-banner").hidden = true;
  $("#show-original").checked = false;
  setShowOriginal(false, false);
  setLocked(false);
  const s = state.saved;
  if (s) {
    applyPreset(s.preset);
    state.star = s.star;
    syncSliders();
    changed();
  }
  resizeAll();
}
async function setShowOriginal(on, rerender = true) {
  state.showOriginal = on;
  $("#compare").hidden = !on;
  if (on) {
    await ensureComparison();
    loadOriginal();
  } else {
    state.original = null;
  }
  if (rerender) { render(); renderCompare(); }
  resizeAll();
}
async function ensureComparison() {
  if (state.comparison) return state.comparison;
  setStatus("Computing thesis comparison (l = 1–10)…");
  await nextFrame();
  state.comparison = JSON.parse(api.thesis_comparison(10));
  setStatus(null);
  return state.comparison;
}
function loadOriginal() {
  state.original = (state.thesis && state.showOriginal) ? JSON.parse(api.original(state.l)) : null;
}

// ---------------------------------------------------------------- compute
let timer = null;
function changed(starChanged = true) {
  if (starChanged) state.sweep = null;
  clearTimeout(timer);
  timer = setTimeout(compute, 90);
}
async function compute() {
  try {
    const t0 = performance.now();
    state.result = JSON.parse(api.run("corrected", JSON.stringify(state.star), state.l));
    loadOriginal();
    state.ms = performance.now() - t0;
    setStatus(null);
    renderSide();
    render();
    renderCompare();
    if (state.tab === "ext") extChanged(0);
  } catch (err) {
    console.error(err);
    setStatus("Model error: " + String(err.message || err).split("\n").slice(-2).join(" "), "error");
  }
}
async function ensureSweep() {
  if (state.sweep) return state.sweep;
  setStatus("Computing l = 1–10…");
  await nextFrame();
  state.sweep = JSON.parse(api.sweep("corrected", JSON.stringify(state.star), 10));
  setStatus(null);
  return state.sweep;
}

// ---------------------------------------------------------------- side panel
function renderSide() {
  const r = state.result, d = r.derived;
  const rows = [
    ["Sound speed cₛ", `${fmt(d.cs / 1e5)} km/s`],
    ["Φg (gravity)", fmt(d.phiG)],
    ["Φc (rotation)", fmt(d.phiC)],
    ["Corotation radius", `${fmt(d.r_corot)} R★`],
    ["Closed volume", `${fmt(r.volume)} R★³`],
    ["Emission measure", `${fmt(r.EM)} cm⁻³`],
    ["log Lₓ", r.logLx === null ? "—" : `${r.logLx.toFixed(2)} erg/s`],
    ["log Lₓ/L_bol", r.Lx_Lbol > 0 ? Math.log10(r.Lx_Lbol).toFixed(2) : "—"],
    ["Compute time", `${state.ms.toFixed(0)} ms`],
  ];
  $("#derived").innerHTML = rows.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join("");

  $("#loops").innerHTML = r.loops.map((lp) => {
    const v = lp.rm <= 1.0001 ? "none" : (lp.capped ? `>${fmt(lp.rm)}` : lp.rm.toFixed(3));
    return `<li title="loop ${lp.q + 1}"><i style="background:${slotColor(lp.q, r.l)}"></i>${v}</li>`;
  }).join("");

  const sel = $("#loop-select");
  const prev = sel.value;
  sel.innerHTML = r.loops.map((lp) => `<option value="${lp.q}">loop ${lp.q + 1} (apex θ = ${(lp.theta_apex * 180 / Math.PI).toFixed(1)}°)</option>`).join("");
  sel.value = (prev !== "" && +prev < r.loops.length) ? prev : 0;

  $("#notes").textContent = r.notes.join("  ·  ");
}

// ---------------------------------------------------------------- tabs
function selectTab(tab) {
  state.tab = tab;
  document.querySelectorAll(".tabs button").forEach((b) => b.setAttribute("aria-selected", b.dataset.tab === tab));
  document.querySelectorAll(".tab").forEach((s) => (s.hidden = s.id !== `tab-${tab}`));
  render();
}
function render() {
  if (!state.result) return;
  if (state.tab === "2d") render2D();
  else if (state.tab === "3d") render3D();
  else if (state.tab === "pressure") renderPressure();
  else if (state.tab === "lx") renderLx();
  else if (state.tab === "ext") { if (extKey() !== ext.key) extChanged(0); else renderExt(); }
}

// ---------------------------------------------------------------- 2D
function render2D() {
  const r = state.result, l = r.l, traces = [];
  let ext = 1.3;
  if (r.density) {
    const dm = r.density;
    traces.push({
      type: "heatmap", x: dm.x.map((v) => -v).reverse().concat(dm.x), y: dm.z,
      z: dm.logn.map((row) => row.slice().reverse().concat(row)),
      colorscale: C.seqGray, zsmooth: "best", opacity: 0.9,
      colorbar: { title: { text: "log nₑ (cm⁻³)", side: "right", font: { color: C.ink2 } }, tickfont: { color: C.ink2 }, outlinewidth: 0, thickness: 12 },
      hovertemplate: "x %{x:.2f}, z %{y:.2f}<br>log nₑ %{z:.2f}<extra></extra>",
    });
  }
  for (const lp of r.loops) {
    if (lp.rm <= 1.0001) continue;
    const col = slotColor(lp.q, l);
    for (const f of lp.family || []) {
      for (const s of [1, -1]) traces.push({ type: "scatter", mode: "lines", x: f.x.map((v) => s * v), y: f.z, line: { color: col, width: 1 }, opacity: 0.55, hoverinfo: "skip", showlegend: false });
    }
    for (const s of [1, -1]) {
      traces.push({
        type: "scatter", mode: "lines", x: lp.x.map((v) => s * v), y: lp.z, line: { color: col, width: 2 },
        showlegend: false, hovertemplate: `loop ${lp.q + 1}, rₘ = ${lp.rm.toFixed(3)} R★<extra></extra>`,
      });
    }
    ext = Math.max(ext, ...lp.x.map(Math.abs), ...lp.z.map(Math.abs));
  }
  const o = state.original;
  if (o) {
    for (const lp of o.loops) {
      if (lp.rm === null) continue;
      for (const s of [1, -1]) {
        traces.push({
          type: "scatter", mode: "lines", x: lp.x.map((v) => s * v), y: lp.z,
          line: { color: C.ink, width: 1.5, dash: "dash" }, showlegend: false,
          hovertemplate: `2022 published, loop ${lp.q + 1}: rₘ = ${lp.rm.toFixed(3)} R★<extra></extra>`,
        });
      }
      ext = Math.max(ext, ...lp.x.map(Math.abs), ...lp.z.map(Math.abs));
    }
  }
  ext = Math.min(ext * 1.08, 32);
  const shapes = [{ type: "circle", xref: "x", yref: "y", x0: -1, y0: -1, x1: 1, y1: 1, fillcolor: C.star, opacity: 0.85, line: { width: 0 }, layer: "above" }];
  const annotations = o ? [{ xref: "paper", yref: "paper", x: 0.01, y: 0.01, xanchor: "left", yanchor: "bottom", showarrow: false,
    text: "solid: corrected · dashed white: 2022 published", font: { color: C.ink2, size: 11 } }] : [];
  Plotly.react("plot2d", traces, baseLayout({
    title: { text: `${cap(lName(l))} · ${state.star.name}`, font: { size: 14, color: C.ink }, x: 0.01, xanchor: "left" },
    xaxis: axis("x / R★", { range: [-ext, ext], zeroline: false }),
    yaxis: axis("z / R★ (rotation axis)", { range: [-ext, ext], scaleanchor: "x", zeroline: false }),
    shapes, annotations, uirevision: `2d-${l}`,
  }), PLOT_CFG);
}

// ---------------------------------------------------------------- 3D
function rotateLines(paths, nphi) {
  const X = [], Y = [], Z = [];
  for (let k = 0; k < nphi; k++) {
    const p = (2 * Math.PI * k) / nphi, c = Math.cos(p), s = Math.sin(p);
    for (const path of paths) {
      for (let i = 0; i < path.x.length; i++) { X.push(path.x[i] * c); Y.push(path.x[i] * s); Z.push(path.z[i]); }
      X.push(null); Y.push(null); Z.push(null);
    }
  }
  return { X, Y, Z };
}
function revolve(path, nphi, step) {
  const X = [], Y = [], Z = [];
  for (let i = 0; i < path.x.length; i += step) {
    const rx = [], ry = [], rz = [];
    for (let k = 0; k <= nphi; k++) {
      const p = (2 * Math.PI * k) / nphi;
      rx.push(path.x[i] * Math.cos(p)); ry.push(path.x[i] * Math.sin(p)); rz.push(path.z[i]);
    }
    X.push(rx); Y.push(ry); Z.push(rz);
  }
  return { X, Y, Z };
}
function render3D() {
  const r = state.result, l = r.l, traces = [];
  const nt = 60, np = 72, sx = [], sy = [], sz = [], sc = [];
  for (let i = 0; i <= nt; i++) {
    const th = (Math.PI * i) / nt, br = state.star.b_pole * legendreP(l, Math.cos(th));
    const rx = [], ry = [], rz = [], rc = [];
    for (let k = 0; k <= np; k++) {
      const p = (2 * Math.PI * k) / np;
      rx.push(Math.sin(th) * Math.cos(p)); ry.push(Math.sin(th) * Math.sin(p)); rz.push(Math.cos(th)); rc.push(br);
    }
    sx.push(rx); sy.push(ry); sz.push(rz); sc.push(rc);
  }
  const bmax = state.star.b_pole;
  traces.push({
    type: "surface", x: sx, y: sy, z: sz, surfacecolor: sc, colorscale: C.diverge, cmin: -bmax, cmax: bmax,
    colorbar: { title: { text: "Bᵣ (G)", font: { color: C.ink2 } }, tickfont: { color: C.ink2 }, thickness: 12, len: 0.6, outlinewidth: 0 },
    lighting: { ambient: 0.75, diffuse: 0.5, specular: 0.15 }, hovertemplate: "Bᵣ %{surfacecolor:.0f} G<extra>surface</extra>",
  });
  const groups = new Map();
  for (const lp of r.loops) {
    if (lp.rm <= 1.0001 || !lp.x.length) continue;
    const col = slotColor(lp.q, l);
    if (!groups.has(col)) groups.set(col, { outer: [], fam: [] });
    groups.get(col).outer.push({ x: lp.x, z: lp.z });
    const fam = lp.family || [];
    for (const f of fam.slice(0, -1)) groups.get(col).fam.push(f);
    if (state.envelope) {
      const s = revolve(lp, 48, Math.max(1, Math.floor(lp.x.length / 70)));
      traces.push({ type: "surface", x: s.X, y: s.Y, z: s.Z, surfacecolor: s.Z.map((row) => row.map(() => 0)),
        colorscale: [[0, col], [1, col]], showscale: false, opacity: 0.13, hoverinfo: "skip", lighting: { ambient: 1, diffuse: 0 } });
    }
  }
  for (const [col, g] of groups) {
    if (g.fam.length) {
      const f = rotateLines(g.fam, 12);
      traces.push({ type: "scatter3d", mode: "lines", x: f.X, y: f.Y, z: f.Z, line: { color: col, width: 1.5 }, opacity: 0.5, hoverinfo: "skip", showlegend: false });
    }
    const o = rotateLines(g.outer, 16);
    traces.push({ type: "scatter3d", mode: "lines", x: o.X, y: o.Y, z: o.Z, line: { color: col, width: 3.5 }, hoverinfo: "skip", showlegend: false });
  }
  const hidden = { visible: false, showbackground: false };
  Plotly.react("plot3d", traces, baseLayout({
    margin: { l: 0, r: 0, t: 10, b: 0 },
    scene: { xaxis: hidden, yaxis: hidden, zaxis: hidden, aspectmode: "data", bgcolor: C.surface,
      camera: { eye: { x: 1.15, y: 1.15, z: 0.5 } } },
    uirevision: "3d",
  }), PLOT_CFG);
  if (state.rotate) spin();
}
let spinning = false, spinAngle = 0.8;
function spin() {
  if (spinning) return;
  spinning = true;
  const el = $("#plot3d");
  const tick = () => {
    if (!state.rotate || state.tab !== "3d" || !el.layout) { spinning = false; return; }
    const eye = el.layout.scene.camera?.eye || { x: 1.15, y: 1.15, z: 0.5 };
    const rad = Math.hypot(eye.x, eye.y) || 1.6;
    spinAngle += 0.004;
    Plotly.relayout(el, { "scene.camera.eye": { x: rad * Math.cos(spinAngle), y: rad * Math.sin(spinAngle), z: eye.z } });
    requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
}
document.addEventListener("pointerdown", (e) => {
  if (e.target.closest && e.target.closest("#plot3d")) { state.rotate = false; $("#rotate").checked = false; }
});

// ---------------------------------------------------------------- pressure
function renderPressure() {
  const r = state.result;
  const q = +$("#loop-select").value || 0;
  const lp = r.loops.find((x) => x.q === q);
  if (!lp || !lp.pressure) { Plotly.purge("plotP"); Plotly.purge("plotBeta"); return; }
  const p = lp.pressure;
  const deg = p.theta.map((t) => (t * 180) / Math.PI);
  Plotly.react("plotP", [
    { type: "scatter", mode: "lines", x: deg, y: p.p_mag, name: "Magnetic pressure B²/8π", line: { color: C.series[0], width: 2 }, hovertemplate: "%{y:.3e} dyn/cm²<extra>P_mag</extra>" },
    { type: "scatter", mode: "lines", x: deg, y: p.p_gas, name: "Gas pressure (hydrostatic)", line: { color: C.series[1], width: 2 }, hovertemplate: "%{y:.3e} dyn/cm²<extra>P_gas</extra>" },
  ], baseLayout({
    title: { text: `Pressures along loop ${q + 1} (apex rₘ = ${lp.rm.toFixed(3)} R★)`, font: { size: 14 }, x: 0.01, xanchor: "left" },
    xaxis: axis("colatitude θ along the loop (°)"), yaxis: axis("pressure (dyn/cm²)", { type: "log", exponentformat: "power" }),
    legend: LEGEND, hovermode: "x unified", uirevision: `p-${r.l}-${q}`,
  }), PLOT_CFG);
  Plotly.react("plotBeta", [
    { type: "scatter", mode: "lines", x: deg, y: p.beta, line: { color: C.series[2], width: 2 }, hovertemplate: "β = %{y:.3f}<extra></extra>", showlegend: false },
  ], baseLayout({
    title: { text: "Plasma β = P_gas / P_mag", font: { size: 13 }, x: 0.01, xanchor: "left" },
    xaxis: axis("colatitude θ along the loop (°)"), yaxis: axis("β", { type: "log", exponentformat: "power" }),
    shapes: [{ type: "line", xref: "paper", x0: 0, x1: 1, y0: 1, y1: 1, line: { color: C.ink2, width: 1, dash: "dash" } }],
    annotations: [{ xref: "paper", x: 0.99, y: 0, yref: "y", yshift: 10, xanchor: "right", text: "β = 1: plasma pulls the loop open", showarrow: false, font: { color: C.ink2, size: 11 } }],
    hovermode: "x unified", uirevision: `b-${r.l}-${q}`,
  }), PLOT_CFG);
}

// ---------------------------------------------------------------- Lx vs l
async function renderLx() {
  const sw = await ensureSweep();
  const withOrig = state.thesis && state.showOriginal && state.comparison;
  const pub = withOrig ? state.comparison.published : null;
  const lx = [{ type: "scatter", mode: "lines+markers", x: sw.l, y: sw.logLx, name: "This model", line: { color: MODEL.cur, width: 2 }, marker: { size: 8 }, hovertemplate: "log Lₓ = %{y:.2f}<extra>this model</extra>" }];
  const vol = [{ type: "scatter", mode: "lines+markers", x: sw.l, y: sw.volume, name: "This model", line: { color: MODEL.cur, width: 2 }, marker: { size: 8 }, hovertemplate: "%{y:.2f} R★³<extra>this model</extra>" }];
  if (pub) {
    lx.push({ type: "scatter", mode: "lines+markers", x: sw.l, y: pub.logLx, name: "2022 published (Fig. 8.1)", line: { color: MODEL.orig, width: 2, dash: "dash" }, marker: { size: 8, symbol: "diamond" }, hovertemplate: "log Lₓ = %{y:.2f}<extra>2022 published</extra>" });
    vol.push({ type: "scatter", mode: "lines+markers", x: sw.l, y: pub.volume_table, name: "2022 published (Table 7.1)", line: { color: MODEL.orig, width: 2, dash: "dash" }, marker: { size: 8, symbol: "diamond" }, hovertemplate: "%{y:.2f} R★³<extra>2022 published</extra>" });
  }
  const common = { hovermode: "x unified", margin: { l: 60, r: 30, t: 40, b: 44 }, showlegend: !!pub, legend: LEGEND };
  Plotly.react("plotLx", lx, baseLayout(Object.assign({
    title: { text: `X-ray luminosity of the closed corona · ${state.star.name}`, font: { size: 14 }, x: 0.01, xanchor: "left" },
    xaxis: axis("multipole order l", { dtick: 1 }), yaxis: axis("log Lₓ (erg/s)"),
  }, common)), PLOT_CFG);
  Plotly.react("plotV", vol, baseLayout(Object.assign({
    title: { text: "Closed (X-ray emitting) volume", font: { size: 13 }, x: 0.01, xanchor: "left" },
    xaxis: axis("multipole order l", { dtick: 1 }), yaxis: axis("volume (R★³)", { type: "log" }),
  }, common)), PLOT_CFG);
  $("#lx-hint").textContent = pub
    ? "Thesis star, l = 1–10. Dashed: the originally published 2022 values."
    : "Current star, l = 1–10.";
  const head = pub ? "<th>l</th><th>log Lₓ</th><th>log Lₓ 2022</th><th>V (R★³)</th><th>V 2022</th><th>log Lₓ/L_bol</th>"
    : "<th>l</th><th>log Lₓ</th><th>V (R★³)</th><th>log Lₓ/L_bol</th>";
  const rows = sw.l.map((l, i) => {
    const lb = sw.Lx_Lbol[i] > 0 ? Math.log10(sw.Lx_Lbol[i]).toFixed(2) : "—";
    return pub
      ? `<tr><td>${l}</td><td>${fmt(sw.logLx[i], 4)}</td><td>${fmt(pub.logLx[i], 4)}</td><td>${fmt(sw.volume[i], 4)}</td><td>${fmt(pub.volume_table[i], 4)}</td><td>${lb}</td></tr>`
      : `<tr><td>${l}</td><td>${fmt(sw.logLx[i], 4)}</td><td>${fmt(sw.volume[i], 4)}</td><td>${lb}</td></tr>`;
  }).join("");
  $("#lx-table").innerHTML = `<table><thead><tr>${head}</tr></thead><tbody>${rows}</tbody></table>`;
}

// ---------------------------------------------------------------- comparison panel
function renderCompare() {
  if (!(state.thesis && state.showOriginal && state.comparison && state.result)) return;
  const cmp = state.comparison, l = state.l, i = l - 1;
  $("#cmp-lname").textContent = `l = ${l} (${lName(l)})`;
  const pr = cmp.published.rm[i], cr = cmp.corrected.rm[i];
  $("#cmp-rm").innerHTML = `<table><thead><tr><th>loop</th><th>2022</th><th>corrected</th><th>Δ</th></tr></thead><tbody>${
    pr.map((v, q) => {
      const c = cr[q], dd = (v != null && c != null) ? (c - v) : null;
      return `<tr><td>${q + 1}</td><td>${v == null ? "—" : v.toFixed(3)}</td><td>${c == null ? "—" : c.toFixed(3)}</td><td class="d">${dd == null ? "" : (dd >= 0 ? "+" : "") + dd.toFixed(3)}</td></tr>`;
    }).join("")}</tbody></table>`;
  Plotly.react("plotCmp", [
    { type: "scatter", mode: "lines+markers", x: cmp.l, y: cmp.corrected.logLx, name: "Corrected", line: { color: MODEL.cur, width: 2 }, marker: { size: 7 }, hovertemplate: "%{y:.2f}<extra>corrected</extra>" },
    { type: "scatter", mode: "lines+markers", x: cmp.l, y: cmp.published.logLx, name: "2022 published", line: { color: MODEL.orig, width: 2, dash: "dash" }, marker: { size: 7, symbol: "diamond" }, hovertemplate: "%{y:.2f}<extra>2022 published</extra>" },
  ], baseLayout({
    xaxis: axis("multipole order l", { dtick: 1 }), yaxis: axis("log Lₓ (erg/s)"),
    shapes: [{ type: "line", x0: l, x1: l, yref: "paper", y0: 0, y1: 1, line: { color: C.axis, width: 1, dash: "dot" } }],
    legend: Object.assign({}, LEGEND, { x: 0, xanchor: "left", y: 1.0 }), hovermode: "x unified",
    margin: { l: 52, r: 12, t: 24, b: 38 }, uirevision: "cmp",
  }), PLOT_CFG);
  $("#cmp-why").innerHTML = cmp.why.map((w) => `<li><b>${w.title}.</b> ${w.text}</li>`).join("");
}

// ---------------------------------------------------------------- extended 3D model
const EXT_CONTROLS = [
  { key: "tilt1", box: "ext-main", label: "Tilt from rotation axis", unit: "°", min: 0, max: 90, step: 1 },
  { key: "l2", box: "ext-sec", label: "Order l₂", unit: "", min: 1, max: 10, step: 1 },
  { key: "b2", box: "ext-sec", label: "Strength B₂ / B★", unit: "×", min: 0, max: 3, step: 0.05 },
  { key: "tilt2", box: "ext-sec", label: "Tilt from rotation axis", unit: "°", min: 0, max: 180, step: 1 },
  { key: "az2", box: "ext-sec", label: "Azimuth relative to main axis", unit: "°", min: 0, max: 360, step: 5 },
  { key: "r_ss", box: "ext-ssbox", label: "Source-surface radius", unit: "R★", min: 1.5, max: 10, step: 0.1 },
  { key: "incl", box: "ext-view", label: "Observer inclination i", unit: "°", min: 0, max: 90, step: 1 },
];
const ext = {
  p: { tilt1: 30, second: false, l2: 3, b2: 2, tilt2: 20, az2: 180, ss: false, r_ss: 3, lam: "star", incl: 60 },
  result: null, key: null, ms: 0, sweep: null, timer: null,
};

function buildExtControls() {
  for (const c of EXT_CONTROLS) {
    $(`#${c.box}`).insertAdjacentHTML("beforeend", `
      <div class="field"><div class="row"><span class="lbl">${c.label}</span><output id="xo-${c.key}"></output></div>
      <input type="range" id="xi-${c.key}" min="${c.min}" max="${c.max}" step="${c.step}" value="${ext.p[c.key]}" aria-label="${c.label}"></div>`);
    const show = () => { $(`#xo-${c.key}`).textContent = `${ext.p[c.key]} ${c.unit}`.trim(); };
    show();
    $(`#xi-${c.key}`).addEventListener("input", (e) => { ext.p[c.key] = +e.target.value; show(); extChanged(); });
  }
  const toggle = (id, key, box) => {
    const el = $(id);
    el.checked = ext.p[key];
    $(box).classList.toggle("off", !ext.p[key]);
    el.addEventListener("change", () => { ext.p[key] = el.checked; $(box).classList.toggle("off", !el.checked); extChanged(); });
  };
  toggle("#ext-second", "second", "#ext-sec");
  toggle("#ext-ss", "ss", "#ext-ssbox");
  $("#ext-lam").addEventListener("change", (e) => { ext.p.lam = e.target.value; extChanged(); });
  $("#ext-show-dark").addEventListener("change", renderExt);
  $("#ext-show-open").addEventListener("change", renderExt);
  $("#ext-sweep-run").addEventListener("click", runExtSweep);
}

function extConfig() {
  const p = ext.p, b = state.star.b_pole;
  return {
    components: [
      { l: state.l, b, tilt: p.tilt1, azimuth: 0 },
      { l: p.l2, b: p.second ? p.b2 * b : 0, tilt: p.tilt2, azimuth: p.az2 },
    ],
    r_ss: p.ss ? p.r_ss : 0, lam_mode: p.lam, inclination: p.incl,
  };
}
function extKey() { return JSON.stringify([state.star, state.l, ext.p]); }
function extChanged(delay = 220) {
  clearTimeout(ext.timer);
  ext.timer = setTimeout(computeExt, delay);
}
async function computeExt() {
  if (state.tab !== "ext" || !api) return;
  const key = extKey();
  if (key === ext.key && ext.result) { renderExt(); return; }
  try {
    setStatus("Tracing field lines in 3D…");
    await nextFrame();
    const t0 = performance.now();
    ext.result = JSON.parse(api.extended_run(JSON.stringify(state.star), JSON.stringify(extConfig())));
    ext.ms = performance.now() - t0;
    ext.key = key;
    ext.sweep = null;
    setStatus(null);
    renderExt();
  } catch (err) {
    console.error(err);
    setStatus("Extended model error: " + String(err.message || err).split("\n").slice(-2).join(" "), "error");
  }
}

function renderExt() {
  const r = ext.result;
  if (!r) return;
  const d = r.derived, f = r.flux, lc = r.lightcurve;
  const pct = (v) => `${(100 * v).toFixed(1)} %`;
  const rows = [
    ["log Lₓ", r.logLx === null ? "—" : `${r.logLx.toFixed(2)} erg/s`],
    ["log Lₓ/L_bol", r.Lx_Lbol > 0 ? Math.log10(r.Lx_Lbol).toFixed(2) : "—"],
    ["Bright volume", `${fmt(r.volume)} R★³`],
    ["Outermost bright loop", `${fmt(r.r_max)} R★`],
    ["Λ used", `${fmt(r.lam)} erg cm³/s`],
    ["Rotational modulation", lc.flat ? "none (axisymmetric)" : pct(lc.modulation)],
    ["Flux: X-ray bright", pct(f.bright)],
    ["Flux: closed, β > 1", pct(f.dark_closed + f.blown)],
    ["Flux: open (wind)", pct(f.open)],
    ["Corotation radius", `${fmt(d.r_corot)} R★`],
    ["Break-up period", `${fmt(d.p_break_d)} d`],
    ["Lines traced", `${r.grid.lines} · ${ext.ms.toFixed(0)} ms`],
  ];
  $("#ext-kv").innerHTML = rows.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join("");
  const w = $("#ext-warn");
  w.hidden = !r.warnings.length;
  w.textContent = r.warnings.join(" ");
  renderExt3D(r);
  renderLC(r);
  renderSweep();
}

function axisLine(n, len, color, name) {
  return { type: "scatter3d", mode: "lines", x: [-len * n[0], len * n[0]], y: [-len * n[1], len * n[1]], z: [-len * n[2], len * n[2]],
    line: { color, width: 4 }, hoverinfo: "name", name, showlegend: false };
}
function renderExt3D(r) {
  const traces = [];
  const s = r.surface;
  const bmax = Math.max(1e-9, ...s.br.map((row) => Math.max(...row.map(Math.abs))));
  traces.push({
    type: "surface", x: s.x, y: s.y, z: s.z, surfacecolor: s.br, colorscale: C.diverge, cmin: -bmax, cmax: bmax,
    colorbar: { title: { text: "Bᵣ (G)", font: { color: C.ink2 } }, tickfont: { color: C.ink2 }, thickness: 10, len: 0.45, y: 0.25, outlinewidth: 0 },
    lighting: { ambient: 0.75, diffuse: 0.5, specular: 0.15 }, hovertemplate: "Bᵣ %{surfacecolor:.0f} G<extra>surface</extra>",
  });
  const bright = { x: [], y: [], z: [], c: [] }, dark = { x: [], y: [], z: [] }, open = { x: [], y: [], z: [] };
  let lo = Infinity, hi = -Infinity;
  for (const lp of r.lines) if (lp.kind === "bright") { lo = Math.min(lo, lp.logn0); hi = Math.max(hi, lp.logn0); }
  const showDark = $("#ext-show-dark").checked, showOpen = $("#ext-show-open").checked;
  for (const lp of r.lines) {
    const t = lp.kind === "bright" ? bright : lp.kind === "dark" ? dark : open;
    if ((t === dark && !showDark) || (t === open && !showOpen)) continue;
    for (let i = 0; i < lp.x.length; i++) {
      t.x.push(lp.x[i]); t.y.push(lp.y[i]); t.z.push(lp.z[i]);
      if (t === bright) t.c.push(lp.logn0);
    }
    t.x.push(null); t.y.push(null); t.z.push(null);
    if (t === bright) t.c.push(lp.logn0);
  }
  if (dark.x.length) traces.push({ type: "scatter3d", mode: "lines", x: dark.x, y: dark.y, z: dark.z, line: { color: "#6b6b6b", width: 1.5 }, opacity: 0.45, hoverinfo: "skip", showlegend: false });
  if (open.x.length) traces.push({ type: "scatter3d", mode: "lines", x: open.x, y: open.y, z: open.z, line: { color: "#5a7fa8", width: 1.2 }, opacity: 0.35, hoverinfo: "skip", showlegend: false });
  if (bright.x.length) traces.push({
    type: "scatter3d", mode: "lines", x: bright.x, y: bright.y, z: bright.z,
    line: { color: bright.c, colorscale: [[0, "#7a3b12"], [0.5, "#e76624"], [1, "#ffd27a"]], cmin: lo, cmax: hi === lo ? lo + 1 : hi, width: 3,
      colorbar: { title: { text: "log n₀ (cm⁻³)", font: { color: C.ink2 } }, tickfont: { color: C.ink2 }, thickness: 10, len: 0.45, y: 0.75, outlinewidth: 0 } },
    hoverinfo: "skip", showlegend: false,
  });
  const ext0 = Math.max(1.6, r.r_max * 1.05);
  traces.push(axisLine([0, 0, 1], ext0, "#efefef", "rotation axis"));
  const c0 = r.config.components[0], a = (c0.tilt * Math.PI) / 180, ph = (c0.azimuth * Math.PI) / 180;
  traces.push(axisLine([Math.sin(a) * Math.cos(ph), Math.sin(a) * Math.sin(ph), Math.cos(a)], ext0 * 0.9, C.series[0], "magnetic axis"));
  const hidden = { visible: false, showbackground: false };
  Plotly.react("plotExt3d", traces, baseLayout({
    margin: { l: 0, r: 0, t: 6, b: 0 },
    scene: { xaxis: hidden, yaxis: hidden, zaxis: hidden, aspectmode: "data", bgcolor: C.surface,
      camera: { eye: { x: 1.3, y: 1.3, z: 0.6 } } },
    uirevision: "ext3d",
  }), PLOT_CFG);
}

function renderLC(r) {
  const lc = r.lightcurve;
  const x = lc.phase.concat([1]), y = lc.Lx.concat([lc.Lx[0]]).map((v) => v / r.Lx);
  Plotly.react("plotLC", [{
    type: "scatter", mode: "lines", x, y, line: { color: C.series[1], width: 2, shape: "spline" },
    hovertemplate: "phase %{x:.2f}: %{y:.1%} of Lₓ visible<extra></extra>", showlegend: false,
  }], baseLayout({
    title: { text: `X-ray light curve, i = ${ext.p.incl}° · modulation ${(100 * lc.modulation).toFixed(1)} %`, font: { size: 13 }, x: 0.01, xanchor: "left" },
    xaxis: axis("rotation phase", { range: [0, 1] }), yaxis: axis("visible Lₓ / total", { tickformat: ".0%" }),
    margin: { l: 56, r: 12, t: 34, b: 42 },
  }), PLOT_CFG);
}

const SWEEP_AXIS = {
  p_rot: { title: "rotation period (d), break-up at left", log: true },
  tilt: { title: "tilt of main axis (°)" },
  b2: { title: "second multipole strength B₂ / B★" },
  r_ss: { title: "source-surface radius (R★)" },
};
async function runExtSweep() {
  const param = $("#ext-sweep-param").value;
  try {
    setStatus("Sweeping… (several full 3D solutions)");
    await nextFrame();
    ext.sweep = JSON.parse(api.extended_sweep(JSON.stringify(state.star), JSON.stringify(extConfig()), param));
    setStatus(null);
    renderSweep();
  } catch (err) {
    console.error(err);
    setStatus("Sweep error: " + String(err.message || err).split("\n").slice(-2).join(" "), "error");
  }
}
function renderSweep() {
  const sw = ext.sweep;
  if (!sw) {
    Plotly.react("plotSweep", [], baseLayout({
      xaxis: { visible: false }, yaxis: { visible: false }, margin: { l: 10, r: 10, t: 10, b: 10 },
      annotations: [{ text: "Pick a parameter and press Run to see how Lₓ and the bright volume respond.", showarrow: false, font: { color: C.ink2, size: 12 }, xref: "paper", yref: "paper", x: 0.5, y: 0.5 }],
    }), PLOT_CFG);
    return;
  }
  const ax = SWEEP_AXIS[sw.param];
  const shapes = sw.param === "p_rot" ? [{ type: "line", x0: sw.p_break, x1: sw.p_break, yref: "paper", y0: 0, y1: 1, line: { color: C.axis, dash: "dot", width: 1 } }] : [];
  Plotly.react("plotSweep", [
    { type: "scatter", mode: "lines+markers", x: sw.x, y: sw.logLx, name: "log Lₓ", line: { color: C.series[1], width: 2 }, marker: { size: 6 }, hovertemplate: "%{y:.2f}<extra>log Lₓ</extra>" },
    { type: "scatter", mode: "lines+markers", x: sw.x, y: sw.volume, name: "bright volume", yaxis: "y2", line: { color: C.series[0], width: 2, dash: "dot" }, marker: { size: 6 }, hovertemplate: "%{y:.1f} R★³<extra>volume</extra>" },
  ], baseLayout({
    xaxis: axis(ax.title, ax.log ? { type: "log" } : {}),
    yaxis: axis("log Lₓ (erg/s)"),
    yaxis2: axis("volume (R★³)", { overlaying: "y", side: "right", showgrid: false }),
    legend: Object.assign({}, LEGEND, { x: 0, xanchor: "left" }), hovermode: "x unified", shapes,
    margin: { l: 56, r: 56, t: 30, b: 42 },
  }), PLOT_CFG);
}

boot();
