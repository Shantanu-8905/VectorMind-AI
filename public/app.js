// ---------------------------------------------------------------------------
// VectorMind — frontend controller
//
// Talks to the FastAPI backend (/api/health, /api/points, /api/upload,
// /api/ask over SSE). The inspector's vector-space view renders the real
// stored embeddings (PCA-projected server-side); asking a question runs a
// short scan, pulls the retrieved nodes together and lights them up while
// the answer streams in.
// ---------------------------------------------------------------------------
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const $ = (s) => document.querySelector(s);
const root = document.documentElement;
const app = $(".app");
const el = {
  canvas: $("#scene"), tooltip: $("#tooltip"), vizStatus: $("#viz-status"),
  thread: $("#thread"), chat: $("#chat"), welcome: $("#welcome"), title: $("#thread-title"),
  sources: $("#sources"), sourcesCount: $("#sources-count"),
  form: $("#ask-form"), query: $("#query"), send: $("#send"),
  model: $("#model-select"), modelChip: $("#model-chip"), useKb: $("#use-kb"), modeChip: $("#mode-chip"),
  fileInput: $("#file-input"), dropzone: $("#dropzone"), docList: $("#doc-list"), chunks: $("#stat-chunks"),
  status: $("#status"), statusTitle: $("#status-title"), statusSub: $("#status-sub"),
  toasts: $("#toasts"), scrim: $("#scrim"),
};

const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const lerp = (a, b, t) => a + (b - a) * t;
const easeInOut = (t) => (t < 0.5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2);
const easeOut = (t) => 1 - Math.pow(1 - t, 3);
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const store = {
  get(k) { try { return localStorage.getItem(k); } catch { return null; } },
  set(k, v) { try { localStorage.setItem(k, v); } catch {} },
};

// --- State ---
let nodes = [];               // [{id,label,home,cur}]
let idToIndex = new Map();
let highlighted = new Set();
let dataPoints = null, dustPoints = null, links = null;
let busy = false;
let controller = null;        // AbortController for the in-flight answer
let uploadsEnabled = true;
let activeCite = null;
let history = [];             // [{role, content}] sent with each question for follow-ups

// ===========================================================================
// Theme
// ===========================================================================
const darkQuery = matchMedia("(prefers-color-scheme: dark)");
const isDark = () => (root.dataset.theme ? root.dataset.theme === "dark" : darkQuery.matches);
const cssColor = (name) => new THREE.Color(getComputedStyle(root).getPropertyValue(name).trim() || "#888888");

$("#theme-toggle").addEventListener("click", () => {
  root.dataset.theme = isDark() ? "light" : "dark";
  store.set("vm-theme", root.dataset.theme);
  applySceneTheme();
});
darkQuery.addEventListener("change", () => { if (!root.dataset.theme) applySceneTheme(); });

// ===========================================================================
// Three.js — vector space
// ===========================================================================
const renderer = new THREE.WebGLRenderer({ canvas: el.canvas, antialias: true, alpha: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(46, 1, 0.1, 100);
camera.position.set(0, 0.2, 3.5);

const controls = new OrbitControls(camera, el.canvas);
Object.assign(controls, {
  enableDamping: true, dampingFactor: 0.08, enablePan: false, enableZoom: true,
  minDistance: 2.4, maxDistance: 6, rotateSpeed: 0.55, autoRotate: true, autoRotateSpeed: 0.5,
});

let BASE = cssColor("--viz-node");
let DUST = cssColor("--viz-dust");
let ACCENT = cssColor("--accent");

function discTexture() {
  const s = 64, c = document.createElement("canvas");
  c.width = c.height = s;
  const ctx = c.getContext("2d");
  const g = ctx.createRadialGradient(s / 2, s / 2, 0, s / 2, s / 2, s / 2);
  g.addColorStop(0, "rgba(255,255,255,1)");
  g.addColorStop(0.45, "rgba(255,255,255,0.8)");
  g.addColorStop(1, "rgba(255,255,255,0)");
  ctx.fillStyle = g; ctx.fillRect(0, 0, s, s);
  const t = new THREE.CanvasTexture(c); t.needsUpdate = true; return t;
}
const sprite = discTexture();

function pointMaterial(dim) {
  return new THREE.ShaderMaterial({
    uniforms: {
      uTex: { value: sprite }, uTime: { value: 0 }, uScale: { value: 300 },
      uAccent: { value: ACCENT.clone() }, uDim: { value: dim }, uScanR: { value: -1 }, uScanOn: { value: 0 },
    },
    vertexShader: `
      attribute vec3 aColor; attribute float aSize; attribute float aHi;
      uniform float uTime, uScale, uScanR, uScanOn; uniform vec3 uAccent;
      varying vec3 vColor;
      void main() {
        float rr = length(position);
        float near = (1.0 - smoothstep(0.0, 0.4, abs(rr - uScanR))) * uScanOn;
        float grow = 1.0 + aHi * 0.6 + near * 0.8;
        vColor = mix(aColor, uAccent, clamp(aHi + near * 0.7, 0.0, 1.0));
        vec4 mv = modelViewMatrix * vec4(position, 1.0);
        gl_PointSize = clamp(aSize * grow * uScale / -mv.z, 1.0, 34.0);
        gl_Position = projectionMatrix * mv;
      }
    `,
    fragmentShader: `
      uniform sampler2D uTex; uniform float uDim; varying vec3 vColor;
      void main() {
        float a = texture2D(uTex, gl_PointCoord).a;
        if (a < 0.05) discard;
        gl_FragColor = vec4(vColor, a * uDim);
      }
    `,
    transparent: true, depthWrite: false, blending: THREE.NormalBlending,
  });
}
const dataMat = pointMaterial(1.0);
const dustMat = pointMaterial(0.7);
const allMats = [dataMat, dustMat];

function pointsGeometry(positions, color, sizes) {
  const n = positions.length / 3;
  const col = new Float32Array(n * 3), hi = new Float32Array(n);
  for (let i = 0; i < n; i++) { col[i * 3] = color.r; col[i * 3 + 1] = color.g; col[i * 3 + 2] = color.b; }
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  g.setAttribute("aColor", new THREE.BufferAttribute(col, 3));
  g.setAttribute("aSize", new THREE.BufferAttribute(sizes, 1));
  g.setAttribute("aHi", new THREE.BufferAttribute(hi, 1));
  return g;
}
function recolor(points, color) {
  if (!points) return;
  const a = points.geometry.getAttribute("aColor");
  for (let i = 0; i < a.count; i++) a.setXYZ(i, color.r, color.g, color.b);
  a.needsUpdate = true;
}

// faint static depth field
(function dust() {
  const N = 200;
  const pos = new Float32Array(N * 3), size = new Float32Array(N);
  let seed = 7;
  const rnd = () => ((seed = (seed * 9301 + 49297) % 233280) / 233280);
  for (let i = 0; i < N; i++) {
    const r = 1.8 + rnd() * 2.6, th = rnd() * Math.PI * 2, ph = Math.acos(2 * rnd() - 1);
    pos[i * 3] = r * Math.sin(ph) * Math.cos(th);
    pos[i * 3 + 1] = r * Math.sin(ph) * Math.sin(th);
    pos[i * 3 + 2] = r * Math.cos(ph);
    size[i] = 0.018 + rnd() * 0.02;
  }
  dustPoints = new THREE.Points(pointsGeometry(pos, DUST, size), dustMat);
  scene.add(dustPoints);
})();

function applySceneTheme() {
  BASE = cssColor("--viz-node"); DUST = cssColor("--viz-dust"); ACCENT = cssColor("--accent");
  for (const m of allMats) m.uniforms.uAccent.value.copy(ACCENT);
  recolor(dataPoints, BASE);
  recolor(dustPoints, DUST);
  if (links) links.material.color.copy(ACCENT);
}

function buildNodes(points) {
  idToIndex = new Map(points.map((p, i) => [p.id, i]));
  highlighted.clear();
  nodes = points.map((p) => {
    const h = { x: p.x * 1.15, y: p.y * 1.15, z: p.z * 1.15 };
    return { id: p.id, label: p.label, home: h, cur: { ...h } };
  });
  if (dataPoints) { scene.remove(dataPoints); dataPoints.geometry.dispose(); dataPoints = null; }
  clearLinks();
  if (nodes.length) {
    const pos = new Float32Array(nodes.length * 3), size = new Float32Array(nodes.length).fill(0.1);
    nodes.forEach((nd, i) => { pos[i * 3] = nd.cur.x; pos[i * 3 + 1] = nd.cur.y; pos[i * 3 + 2] = nd.cur.z; });
    dataPoints = new THREE.Points(pointsGeometry(pos, BASE, size), dataMat);
    scene.add(dataPoints);
  }
  setVizStatus();
}

function writePositions() {
  if (!dataPoints) return;
  const a = dataPoints.geometry.getAttribute("position");
  nodes.forEach((nd, i) => a.setXYZ(i, nd.cur.x, nd.cur.y, nd.cur.z));
  a.needsUpdate = true;
}
function setHi(ids) {
  if (!dataPoints) return;
  const a = dataPoints.geometry.getAttribute("aHi");
  for (const i of highlighted) a.array[i] = 0;
  highlighted.clear();
  for (const id of ids) { const i = idToIndex.get(id); if (i !== undefined) { a.array[i] = 1; highlighted.add(i); } }
  a.needsUpdate = true;
}
function setVizStatus(text, active) {
  el.vizStatus.classList.toggle("busy", !!active);
  el.vizStatus.textContent = text || `${nodes.length} point${nodes.length === 1 ? "" : "s"}`;
}

function clearLinks() {
  if (links) { scene.remove(links); links.geometry.dispose(); links.material.dispose(); links = null; }
}
function setLinks(count) {
  clearLinks();
  if (!count) return;
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.BufferAttribute(new Float32Array(count * 6), 3));
  links = new THREE.LineSegments(g, new THREE.LineBasicMaterial({ color: ACCENT, transparent: true, opacity: 0 }));
  scene.add(links);
}
function centroid(idxs) {
  const c = { x: 0, y: 0, z: 0 };
  for (const i of idxs) { c.x += nodes[i].cur.x; c.y += nodes[i].cur.y; c.z += nodes[i].cur.z; }
  const k = idxs.length || 1; c.x /= k; c.y /= k; c.z /= k; return c;
}

// --- tween engine ---
let now = 0;
const tweens = [];
const tween = (dur, onUpdate, ease = easeInOut) => new Promise((res) => tweens.push({ t0: null, dur, onUpdate, ease, res }));
function stepTweens() {
  for (let i = tweens.length - 1; i >= 0; i--) {
    const tw = tweens[i];
    if (tw.t0 === null) tw.t0 = now;
    const k = clamp((now - tw.t0) / tw.dur, 0, 1);
    tw.onUpdate(tw.ease(k), k);
    if (k >= 1) { tweens.splice(i, 1); tw.res(); }
  }
}

async function scanWave() {
  setVizStatus("searching…", true);
  for (const m of allMats) m.uniforms.uScanOn.value = 1;
  await tween(700, (t) => { for (const m of allMats) m.uniforms.uScanR.value = t * 3.4; }, easeOut);
  for (const m of allMats) m.uniforms.uScanOn.value = 0;
}
async function focus(ids) {
  const idxs = ids.map((id) => idToIndex.get(id)).filter((i) => i !== undefined);
  if (!idxs.length) { setVizStatus(ids.length ? "matched" : "no retrieval", true); return; }
  setVizStatus(`${idxs.length} matched`, true);
  setHi(ids);
  setLinks(idxs.length);
  const c = centroid(idxs);
  const starts = idxs.map((i) => ({ ...nodes[i].cur }));
  await tween(650, (t) => {
    idxs.forEach((idx, k) => {
      const nd = nodes[idx], s = starts[k];
      nd.cur.x = lerp(s.x, lerp(s.x, c.x, 0.22), t);
      nd.cur.y = lerp(s.y, lerp(s.y, c.y, 0.22), t);
      nd.cur.z = lerp(s.z, lerp(s.z, c.z, 0.22), t);
    });
    writePositions();
    if (links) {
      const a = links.geometry.getAttribute("position");
      idxs.forEach((idx, k) => {
        const nd = nodes[idx];
        a.setXYZ(k * 2, nd.cur.x, nd.cur.y, nd.cur.z);
        a.setXYZ(k * 2 + 1, c.x, c.y, c.z);
      });
      a.needsUpdate = true;
      links.material.opacity = t * 0.45;
    }
  });
}
async function release(ids) {
  const idxs = ids.map((id) => idToIndex.get(id)).filter((i) => i !== undefined);
  if (idxs.length) {
    const starts = idxs.map((i) => ({ ...nodes[i].cur }));
    await tween(600, (t) => {
      idxs.forEach((idx, k) => {
        const nd = nodes[idx];
        nd.cur.x = lerp(starts[k].x, nd.home.x, t);
        nd.cur.y = lerp(starts[k].y, nd.home.y, t);
        nd.cur.z = lerp(starts[k].z, nd.home.z, t);
      });
      writePositions();
      if (links) links.material.opacity = (1 - t) * 0.45;
    });
  }
  clearLinks();
  setHi([]);
  setVizStatus();
}

// --- hover ---
const raycaster = new THREE.Raycaster();
raycaster.params.Points.threshold = 0.09;
const pointer = new THREE.Vector2();
let inside = false;
el.canvas.addEventListener("pointermove", (e) => {
  inside = true;
  const r = el.canvas.getBoundingClientRect();
  pointer.x = ((e.clientX - r.left) / r.width) * 2 - 1;
  pointer.y = -((e.clientY - r.top) / r.height) * 2 + 1;
  el.tooltip.style.left = e.clientX - r.left + "px";
  el.tooltip.style.top = e.clientY - r.top + "px";
});
el.canvas.addEventListener("pointerleave", () => { inside = false; el.tooltip.hidden = true; });
function updateHover() {
  if (!inside || !dataPoints || busy) { el.tooltip.hidden = true; return; }
  raycaster.setFromCamera(pointer, camera);
  const hit = raycaster.intersectObject(dataPoints);
  if (hit.length) {
    const nd = nodes[hit[0].index];
    el.tooltip.innerHTML = `<b>#${nd.id}</b> ${esc(nd.label || "(empty)")}`;
    el.tooltip.hidden = false;
  } else el.tooltip.hidden = true;
}

function resize() {
  const w = el.canvas.clientWidth, h = el.canvas.clientHeight;
  if (!w || !h) return;
  renderer.setSize(w, h, false);
  camera.aspect = w / h; camera.updateProjectionMatrix();
  for (const m of allMats) m.uniforms.uScale.value = h;
}
new ResizeObserver(resize).observe(el.canvas);
resize();

const clock = new THREE.Clock();
(function animate() {
  requestAnimationFrame(animate);
  if (!el.canvas.clientWidth) return; // panel hidden — skip rendering
  now = clock.getElapsedTime() * 1000;
  for (const m of allMats) m.uniforms.uTime.value = now / 1000;
  stepTweens();
  controls.autoRotate = !busy && highlighted.size === 0;
  controls.update();
  updateHover();
  renderer.render(scene, camera);
})();

// ===========================================================================
// Layout: drawers + inspector toggle
// ===========================================================================
const mqTablet = matchMedia("(max-width: 1180px)");
const mqPhone = matchMedia("(max-width: 860px)");
const inspectorBtn = $("#toggle-inspector");

function syncScrim() {
  const open = app.classList.contains("sidebar-open") || (mqTablet.matches && app.classList.contains("inspector-open"));
  el.scrim.hidden = !open;
}
function setSidebar(open) { app.classList.toggle("sidebar-open", open); syncScrim(); }
function setInspector(open) {
  if (mqTablet.matches) app.classList.toggle("inspector-open", open);
  else { app.classList.toggle("inspector-collapsed", !open); store.set("vm-inspector", open ? "1" : "0"); }
  inspectorBtn.setAttribute("aria-pressed", String(open));
  syncScrim();
  requestAnimationFrame(resize);
}
const inspectorIsOpen = () => (mqTablet.matches ? app.classList.contains("inspector-open") : !app.classList.contains("inspector-collapsed"));

$("#open-sidebar").addEventListener("click", () => setSidebar(true));
$("#close-sidebar").addEventListener("click", () => setSidebar(false));
inspectorBtn.addEventListener("click", () => setInspector(!inspectorIsOpen()));
$("#close-inspector").addEventListener("click", () => setInspector(false));
el.scrim.addEventListener("click", () => { setSidebar(false); if (mqTablet.matches) setInspector(false); });
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") { setSidebar(false); if (mqTablet.matches) setInspector(false); }
  if (e.key === "/" && document.activeElement === document.body) { e.preventDefault(); el.query.focus(); }
});
mqTablet.addEventListener("change", () => { app.classList.remove("inspector-open"); inspectorBtn.setAttribute("aria-pressed", String(inspectorIsOpen())); syncScrim(); });
mqPhone.addEventListener("change", () => setSidebar(false));
if (store.get("vm-inspector") === "0") app.classList.add("inspector-collapsed");
inspectorBtn.setAttribute("aria-pressed", String(inspectorIsOpen()));

// ===========================================================================
// Toasts
// ===========================================================================
function toast(message, kind = "info", ms = 3800) {
  const t = document.createElement("div");
  t.className = `toast ${kind}`;
  t.innerHTML = `<span class="toast-dot" aria-hidden="true"></span><span></span>`;
  t.lastChild.textContent = message;
  el.toasts.appendChild(t);
  setTimeout(() => { t.classList.add("out"); setTimeout(() => t.remove(), 220); }, ms);
}

// ===========================================================================
// API: health, points
// ===========================================================================
function setStatus(kind, title, sub) {
  el.status.className = `status ${kind}`;
  el.statusTitle.textContent = title;
  el.statusSub.textContent = sub;
}
function setUploadsEnabled(on) {
  uploadsEnabled = on;
  el.dropzone.classList.toggle("disabled", !on);
  el.dropzone.title = on ? "" : "Uploads are disabled: no persistent storage is configured.";
}

async function refreshHealth() {
  try {
    const r = await fetch("/api/health", { cache: "no-store" });
    if (!r.ok) throw new Error();
    const h = await r.json();
    if (!h.llm_ready) setStatus("err", "Model unavailable", "Check the API key configuration");
    else if (!h.uploads_enabled) setStatus("warn", "Operational · read-only", "Uploads disabled (no storage)");
    else setStatus("ok", "All systems operational", h.persistent ? "Persistent knowledge base" : "Session-only storage");
    setUploadsEnabled(!!h.uploads_enabled);
    el.chunks.textContent = `${h.chunks} chunks`;

    const prev = el.model.value;
    const preferred = store.get("vm-model");
    el.model.innerHTML = "";
    for (const m of h.models) {
      const o = document.createElement("option");
      o.value = m.name;
      o.textContent = m.name + (m.available ? "" : " (unavailable)");
      o.disabled = !m.available;
      el.model.appendChild(o);
    }
    const usable = (n) => h.models.some((m) => m.name === n && m.available);
    const first = h.models.find((m) => m.available);
    el.model.value = usable(prev) ? prev : usable(preferred) ? preferred : (first || h.models[0] || {}).name || "";
    syncModelChip();
    syncSendState();
  } catch {
    setStatus("err", "Service unreachable", "Retrying automatically…");
  }
}
async function refreshPoints() {
  try {
    const r = await fetch("/api/points", { cache: "no-store" });
    const d = await r.json();
    if (Array.isArray(d.points)) buildNodes(d.points);
  } catch {}
}

function syncModelChip() {
  el.modelChip.hidden = !el.model.value;
  el.modelChip.textContent = el.model.value;
}
el.model.addEventListener("change", () => { store.set("vm-model", el.model.value); syncModelChip(); });

function syncMode() {
  el.modeChip.textContent = el.useKb.checked ? "Knowledge base" : "General knowledge";
  el.modeChip.classList.toggle("off", !el.useKb.checked);
  store.set("vm-use-kb", el.useKb.checked ? "1" : "0");
}
// Set explicitly so the browser's form-state restore can't silently turn grounding off.
el.useKb.checked = store.get("vm-use-kb") !== "0";
el.useKb.addEventListener("change", syncMode);
el.modeChip.addEventListener("click", () => {
  el.useKb.checked = !el.useKb.checked;
  syncMode();
  toast(el.useKb.checked ? "Answers will use your documents" : "Answers will use general knowledge only", "info", 2600);
});

// ===========================================================================
// Uploads
// ===========================================================================
const CHECK = `<svg viewBox="0 0 24 24" width="16" height="16"><path d="m5 12.5 4.5 4.5L19 7.5" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg>`;
const ALERT = `<svg viewBox="0 0 24 24" width="16" height="16"><circle cx="12" cy="12" r="9" fill="none" stroke="currentColor" stroke-width="1.8"/><path d="M12 7.5v5.5M12 16.2v.3" stroke="currentColor" stroke-width="2" stroke-linecap="round"/></svg>`;

function addDocRow(file) {
  const ext = (file.name.split(".").pop() || "").toLowerCase();
  const li = document.createElement("li");
  li.className = "doc busy";
  li.innerHTML = `<span class="doc-icon ${ext === "pdf" ? "pdf" : "txt"}">${ext === "pdf" ? "PDF" : "TXT"}</span>
    <span class="doc-body"><span class="doc-name"></span><span class="doc-meta">Embedding…</span></span>
    <span class="doc-state"><span class="spinner" aria-label="Processing"></span></span>`;
  li.querySelector(".doc-name").textContent = file.name;
  li.querySelector(".doc-name").title = file.name;
  el.docList.prepend(li);
  return {
    done(meta) { li.className = "doc ok"; li.querySelector(".doc-meta").textContent = meta; li.querySelector(".doc-state").innerHTML = CHECK; },
    fail(msg) { li.className = "doc err"; li.querySelector(".doc-meta").textContent = msg; li.querySelector(".doc-state").innerHTML = ALERT; },
  };
}

async function uploadFile(file) {
  if (!file) return;
  if (!uploadsEnabled) { toast("Uploads are disabled on this deployment.", "err"); return; }
  const ext = (file.name.split(".").pop() || "").toLowerCase();
  const row = addDocRow(file);
  const fail = (msg) => { row.fail(msg); toast(`${file.name}: ${msg}`, "err", 5200); };
  if (!["pdf", "txt"].includes(ext)) return fail("Only PDF and TXT files are supported");
  if (file.size > 4 * 1024 * 1024) return fail("File is larger than 4 MB");

  const fd = new FormData(); fd.append("file", file);
  try {
    const r = await fetch("/api/upload", { method: "POST", body: fd });
    const raw = await r.text();
    let d;
    try { d = JSON.parse(raw); } catch { throw new Error(`Upload failed (HTTP ${r.status})`); }
    if (!r.ok) throw new Error(d.error || "Upload failed");
    row.done(`${d.indexed} chunks indexed`);
    toast(`${file.name} added to the knowledge base`, "ok");
    if (d.points) buildNodes(d.points); else refreshPoints();
    if (d.chunks !== undefined) el.chunks.textContent = `${d.chunks} chunks`;
  } catch (e) { fail(e.message || String(e)); }
}

el.fileInput.addEventListener("change", () => { uploadFile(el.fileInput.files[0]); el.fileInput.value = ""; });
$("#attach").addEventListener("click", () => el.fileInput.click());
el.dropzone.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); el.fileInput.click(); } });
el.dropzone.addEventListener("click", (e) => { if (!uploadsEnabled) { e.preventDefault(); toast("Uploads are disabled on this deployment.", "err"); } });
["dragover", "dragenter"].forEach((ev) => el.dropzone.addEventListener(ev, (e) => { e.preventDefault(); el.dropzone.classList.add("drag"); }));
["dragleave", "drop"].forEach((ev) => el.dropzone.addEventListener(ev, (e) => { e.preventDefault(); el.dropzone.classList.remove("drag"); }));
el.dropzone.addEventListener("drop", (e) => uploadFile(e.dataTransfer.files[0]));

// ===========================================================================
// Markdown (escape-first, so model output can never inject HTML)
// ===========================================================================
function inlineMd(s) {
  return s.split(/(`[^`\n]+`)/g).map((part) => {
    if (/^`[^`\n]+`$/.test(part)) return `<code>${part.slice(1, -1)}</code>`;
    return part
      .replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>")
      .replace(/(^|[^*\w])\*([^*\s][^*\n]*?)\*(?!\w)/g, "$1<em>$2</em>")
      .replace(/\[([^\]\n]+)\]\((https?:\/\/[^\s)]+)\)/g, '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>')
      .replace(/\[(\d{1,2})\](?!\()/g, '<button type="button" class="ref" data-n="$1">$1</button>');
  }).join("");
}
const BLOCK_START = /^\s*(```|#{1,4}\s|[-*+]\s|\d+[.)]\s|>\s?|(---|\*\*\*)\s*$)/;
function renderMarkdown(src) {
  const lines = src.replace(/\r/g, "").split("\n");
  const out = [];
  let i = 0;
  while (i < lines.length) {
    const line = lines[i];
    if (/^\s*```/.test(line)) {
      const buf = []; i++;
      while (i < lines.length && !/^\s*```/.test(lines[i])) buf.push(lines[i++]);
      i++;
      out.push(`<pre><code>${esc(buf.join("\n"))}</code></pre>`);
      continue;
    }
    if (!line.trim()) { i++; continue; }
    let m;
    if ((m = line.match(/^\s*(#{1,4})\s+(.*)$/))) {
      const n = m[1].length + 2;
      out.push(`<h${n}>${inlineMd(esc(m[2]))}</h${n}>`); i++; continue;
    }
    if (/^\s*(---|\*\*\*)\s*$/.test(line)) { out.push("<hr>"); i++; continue; }
    if (/^\s*[-*+]\s+/.test(line) || /^\s*\d+[.)]\s+/.test(line)) {
      const ordered = /^\s*\d+[.)]\s+/.test(line);
      const re = ordered ? /^\s*\d+[.)]\s+(.*)$/ : /^\s*[-*+]\s+(.*)$/;
      const items = [];
      while (i < lines.length && (m = lines[i].match(re))) { items.push(`<li>${inlineMd(esc(m[1]))}</li>`); i++; }
      out.push(ordered ? `<ol>${items.join("")}</ol>` : `<ul>${items.join("")}</ul>`);
      continue;
    }
    if (/^\s*>\s?/.test(line)) {
      const buf = [];
      while (i < lines.length && /^\s*>\s?/.test(lines[i])) buf.push(lines[i++].replace(/^\s*>\s?/, ""));
      out.push(`<blockquote>${inlineMd(esc(buf.join(" ")))}</blockquote>`);
      continue;
    }
    const buf = [line]; i++;
    while (i < lines.length && lines[i].trim() && !BLOCK_START.test(lines[i])) buf.push(lines[i++]);
    out.push(`<p>${buf.map((l) => inlineMd(esc(l))).join("<br>")}</p>`);
  }
  return out.join("");
}
const withCaret = (html) =>
  /<\/(p|li|h[3-6]|blockquote)>(<\/(ul|ol)>)?$/.test(html)
    ? html.replace(/(<\/(?:p|li|h[3-6]|blockquote)>(?:<\/(?:ul|ol)>)?)$/, '<span class="caret"></span>$1')
    : html + '<span class="caret"></span>';

// ===========================================================================
// Conversation
// ===========================================================================
const AVATAR = `<svg viewBox="0 0 32 32" width="16" height="16"><path d="M16 6.5 24.5 11.4v9.2L16 25.5l-8.5-4.9v-9.2Z" fill="none" stroke="currentColor" stroke-width="2.2"/><circle cx="16" cy="16" r="2.8" fill="currentColor"/></svg>`;
const COPY = `<svg viewBox="0 0 24 24" width="14" height="14"><rect x="8.5" y="8.5" width="11" height="11" rx="2" fill="none" stroke="currentColor" stroke-width="1.7"/><path d="M15.5 8.5V6a1.5 1.5 0 0 0-1.5-1.5H6A1.5 1.5 0 0 0 4.5 6v8A1.5 1.5 0 0 0 6 15.5h2.5" fill="none" stroke="currentColor" stroke-width="1.7"/></svg>`;

const nearBottom = () => el.thread.scrollHeight - el.thread.scrollTop - el.thread.clientHeight < 120;
const scrollToEnd = () => { el.thread.scrollTop = el.thread.scrollHeight; };
const similarity = (d) => clamp(1 - d / 2, 0, 1); // squared L2 on unit vectors → cosine

function addUser(text) {
  el.welcome.hidden = true;
  const m = document.createElement("div");
  m.className = "msg user";
  const b = document.createElement("div"); b.className = "bubble"; b.textContent = text;
  m.appendChild(b); el.chat.appendChild(m); scrollToEnd();
}
function addAssistant(model) {
  const m = document.createElement("article");
  m.className = "msg assistant";
  m.innerHTML = `<div class="avatar" aria-hidden="true">${AVATAR}</div>
    <div class="msg-main">
      <div class="msg-head"><span class="msg-name">VectorMind</span><span class="msg-meta"></span></div>
      <div class="answer"><div class="thinking"><span class="dots"><span></span><span></span><span></span></span><span>Searching the knowledge base…</span></div></div>
      <div class="msg-extra"></div>
    </div>`;
  m.querySelector(".msg-meta").textContent = model;
  el.chat.appendChild(m); scrollToEnd();
  return { root: m, answer: m.querySelector(".answer"), extra: m.querySelector(".msg-extra"), thinkingText: m.querySelector(".thinking span:last-child") };
}

function renderSources(context, focusIndex = -1) {
  el.sources.innerHTML = "";
  el.sourcesCount.textContent = context && context.length ? `${context.length} retrieved` : "";
  if (!context || !context.length) {
    el.sources.innerHTML = `<p class="sources-empty">No passages were retrieved for this answer. It was generated from the model's general knowledge.</p>`;
    return;
  }
  context.forEach((c, n) => {
    const sim = similarity(c.distance);
    const card = document.createElement("div");
    card.className = "source";
    card.id = `src-${n}`;
    card.innerHTML = `<div class="src-head"><span class="cite-n">${n + 1}</span><span class="src-id" title="chunk #${c.id}">${esc(c.source || "chunk #" + c.id)}</span>
      <span class="src-score" title="Cosine similarity (squared L2 distance ${c.distance.toFixed(3)})"><span class="meter"><span style="width:${Math.round(sim * 100)}%"></span></span>${sim.toFixed(2)}</span></div>
      <div class="src-text clamped"></div>`;
    const text = card.querySelector(".src-text");
    text.textContent = c.text;
    el.sources.appendChild(card);
    requestAnimationFrame(() => {
      if (text.scrollHeight > text.clientHeight + 2) {
        const more = document.createElement("button");
        more.className = "src-more"; more.type = "button"; more.textContent = "Show more";
        more.addEventListener("click", () => { const c2 = text.classList.toggle("clamped"); more.textContent = c2 ? "Show more" : "Show less"; });
        card.appendChild(more);
      }
    });
  });
  if (focusIndex >= 0) {
    const card = $(`#src-${focusIndex}`);
    if (card) { card.scrollIntoView({ block: "nearest", behavior: "smooth" }); card.classList.add("flash"); setTimeout(() => card.classList.remove("flash"), 1400); }
  }
}

function showSource(chip, context, n) {
  if (activeCite) activeCite.classList.remove("active");
  activeCite = chip; chip?.classList.add("active");
  renderSources(context, n);
  if (!busy) setHi(context.map((x) => x.id));
  if (!inspectorIsOpen()) setInspector(true);
}

function finalizeAssistant(msg, answer, context, { stopped = false, error = null } = {}) {
  msg.answer.innerHTML = answer ? renderMarkdown(answer) : "";
  if (error) {
    const c = document.createElement("div"); c.className = "callout"; c.setAttribute("role", "alert");
    c.textContent = error; msg.answer.appendChild(c);
  } else if (stopped) {
    const c = document.createElement("div"); c.className = "callout note"; c.textContent = "Generation stopped.";
    msg.answer.appendChild(c);
  } else if (!answer) {
    const c = document.createElement("div"); c.className = "callout note"; c.textContent = "No answer was returned.";
    msg.answer.appendChild(c);
  }

  const foot = document.createElement("div"); foot.className = "msg-foot";
  (context || []).forEach((c, n) => {
    const b = document.createElement("button");
    b.type = "button"; b.className = "cite"; b.title = c.text;
    b.innerHTML = `<span class="cite-n">${n + 1}</span><span class="cite-t"></span>`;
    b.querySelector(".cite-t").textContent = c.source && c.source !== "Sample data" ? c.source : c.text;
    b.addEventListener("click", () => showSource(b, context, n));
    foot.appendChild(b);
  });
  // Inline [n] markers in the answer jump to the same passage.
  msg.answer.querySelectorAll(".ref").forEach((r) => {
    const n = Number(r.dataset.n) - 1;
    if (context && context[n]) r.addEventListener("click", () => showSource(foot.children[n], context, n));
    else r.replaceWith(document.createTextNode(`[${n + 1}]`));
  });
  if (answer) {
    const spacer = document.createElement("span"); spacer.className = "foot-spacer"; foot.appendChild(spacer);
    const copy = document.createElement("button");
    copy.type = "button"; copy.className = "act-btn"; copy.innerHTML = `${COPY}<span>Copy</span>`;
    copy.addEventListener("click", async () => {
      try { await navigator.clipboard.writeText(answer); toast("Answer copied to clipboard", "ok", 2200); }
      catch { toast("Couldn't access the clipboard", "err"); }
    });
    foot.appendChild(copy);
  }
  if (foot.childElementCount) msg.extra.appendChild(foot);
}

function setBusy(on) {
  busy = on;
  el.send.classList.toggle("stop", on);
  el.send.setAttribute("aria-label", on ? "Stop generating" : "Send question");
  syncSendState();
}
function syncSendState() {
  el.send.disabled = !busy && (!el.query.value.trim() || !el.model.value);
}

async function ask(text) {
  if (busy) return;
  setBusy(true);
  setHi([]);
  if (el.title.textContent === "New conversation") el.title.textContent = text.length > 70 ? text.slice(0, 70) + "…" : text;
  addUser(text);
  const useKb = el.useKb.checked;
  const msg = addAssistant(el.model.value + (useKb ? "" : " · general knowledge"));
  if (!useKb) msg.thinkingText.textContent = "Thinking…";

  const fd = new FormData();
  fd.append("query", text);
  fd.append("model", el.model.value || "");
  fd.append("safe_prompt", useKb ? "false" : "true");
  fd.append("history", JSON.stringify(history.slice(-8)));

  controller = new AbortController();
  let answer = "", context = [], matchedIds = [], revealReady = false, cinematic = null, error = null, stopped = false;
  let frame = 0, finished = false;
  const paint = () => {
    frame = 0;
    if (finished) return;
    const stick = nearBottom();
    msg.answer.innerHTML = withCaret(renderMarkdown(answer));
    if (stick) scrollToEnd();
  };
  const schedulePaint = () => { if (revealReady && !frame) frame = requestAnimationFrame(paint); };

  try {
    const resp = await fetch("/api/ask", { method: "POST", body: fd, signal: controller.signal });
    if (!resp.ok) {
      const body = await resp.text();
      let detail = `HTTP ${resp.status}`;
      try { const j = JSON.parse(body); detail = j.error || (typeof j.detail === "string" ? j.detail : detail); } catch {}
      throw new Error(`The request failed (${detail}).`);
    }
    const reader = resp.body.getReader();
    const dec = new TextDecoder();
    let buf = "";
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      const blocks = buf.split("\n\n"); buf = blocks.pop();
      for (const block of blocks) {
        const ev = /event:\s*(.+)/.exec(block);
        const dt = /data:\s*([\s\S]+)/.exec(block);
        if (!ev || !dt) continue;
        const payload = JSON.parse(dt[1]);
        if (ev[1] === "meta") {
          context = payload.context || [];
          matchedIds = payload.ids || [];
          renderSources(context);
          if (useKb) msg.thinkingText.textContent = context.length ? `Found ${context.length} relevant passage${context.length === 1 ? "" : "s"}…` : "No matching passages, answering generally…";
          cinematic = (async () => {
            if (useKb) { await scanWave(); await focus(matchedIds); }
            revealReady = true;
            if (answer) paint();
          })();
        } else if (ev[1] === "token") {
          answer += payload.text;
          schedulePaint();
        } else if (ev[1] === "error") {
          error = payload.message;
        }
      }
    }
    if (cinematic) await cinematic;
  } catch (e) {
    if (e.name === "AbortError") stopped = true;
    else error = e.message || String(e);
  } finally {
    finished = true;
    if (frame) cancelAnimationFrame(frame);
    finalizeAssistant(msg, answer, context, { stopped, error });
    if (answer && !error) history.push({ role: "user", content: text }, { role: "assistant", content: answer });
    controller = null;
    if (cinematic) await cinematic.catch(() => {});
    await release(matchedIds);
    setBusy(false);
    el.query.focus();
  }
}

function newConversation() {
  if (controller) controller.abort();
  el.chat.querySelectorAll(".msg").forEach((m) => m.remove());
  el.welcome.hidden = false;
  el.title.textContent = "New conversation";
  activeCite = null;
  history = [];
  el.sourcesCount.textContent = "";
  el.sources.innerHTML = `<p class="sources-empty">Passages used to answer your question will appear here.</p>`;
  setSidebar(false);
  el.query.focus();
}
$("#new-chat").addEventListener("click", newConversation);

// composer
function autosize() { el.query.style.height = "auto"; el.query.style.height = Math.min(el.query.scrollHeight, 200) + "px"; }
el.query.addEventListener("input", () => { autosize(); syncSendState(); });
el.query.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); if (!busy) el.form.requestSubmit(); }
});
el.form.addEventListener("submit", (e) => {
  e.preventDefault();
  if (busy) { controller?.abort(); return; }
  const text = el.query.value.trim();
  if (!text || !el.model.value) return;
  el.query.value = ""; autosize(); syncSendState();
  ask(text);
});
$("#suggestions").addEventListener("click", (e) => {
  const b = e.target.closest(".suggestion");
  if (!b || busy) return;
  el.query.value = b.querySelector(".sg-text").textContent;
  syncSendState();
  el.form.requestSubmit();
});

// boot
syncMode();
refreshHealth();
refreshPoints();
setInterval(() => { if (!busy && !document.hidden) refreshHealth(); }, 30000);
