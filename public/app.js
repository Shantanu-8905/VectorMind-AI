// ---------------------------------------------------------------------------
// VectorMind — frontend controller (refined dark, contained viz)
//
// The vector-space visualization is confined to a bordered card in the right
// inspector. Nodes are the real FAISS vectors (PCA-projected by the backend).
// Asking a question runs a calm focus animation: a brief scan, matched nodes
// ease toward their centroid and light up, then the answer streams in.
// No full-screen glow, no runaway core.
// ---------------------------------------------------------------------------
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const $ = (s) => document.querySelector(s);
const canvas = $("#scene");
const tooltip = $("#tooltip");
const vizStatus = $("#viz-status");
const chatEl = $("#chat");
const sourcesEl = $("#sources");
const form = $("#ask-form");
const queryEl = $("#query");
const sendBtn = $("#send");
const modelSelect = $("#model-select");
const safeMode = $("#safe-mode");
const fileInput = $("#file-input");
const dropzone = $("#dropzone");
const uploadMsg = $("#upload-msg");
const statusEl = $("#ollama-status");
const statVectors = $("#stat-vectors");
const statChunks = $("#stat-chunks");

const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const lerp = (a, b, t) => a + (b - a) * t;
const easeInOut = (t) => (t < 0.5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2);
const easeOut = (t) => 1 - Math.pow(1 - t, 3);

// --- State ---
let nodes = [];               // [{id,label,home:{x,y,z},cur:{x,y,z}}]
let idToIndex = new Map();
let highlighted = new Set();
let dataPoints = null;
let links = null;
let busy = false;

// ===========================================================================
// Three.js — contained scene
// ===========================================================================
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(46, 1, 0.1, 100);
camera.position.set(0, 0.2, 3.5);

const controls = new OrbitControls(camera, canvas);
controls.enableDamping = true;
controls.dampingFactor = 0.08;
controls.enablePan = false;
controls.enableZoom = true;
controls.minDistance = 2.4;
controls.maxDistance = 6;
controls.rotateSpeed = 0.55;
controls.autoRotate = true;
controls.autoRotateSpeed = 0.5;

const BASE = new THREE.Color(0x6b7585);
const ACCENT = new THREE.Color(0x7c8bff);

function discTexture() {
  const s = 64, c = document.createElement("canvas");
  c.width = c.height = s;
  const ctx = c.getContext("2d");
  const g = ctx.createRadialGradient(s / 2, s / 2, 0, s / 2, s / 2, s / 2);
  g.addColorStop(0, "rgba(255,255,255,1)");
  g.addColorStop(0.4, "rgba(255,255,255,0.75)");
  g.addColorStop(1, "rgba(255,255,255,0)");
  ctx.fillStyle = g; ctx.fillRect(0, 0, s, s);
  const t = new THREE.CanvasTexture(c); t.needsUpdate = true; return t;
}
const sprite = discTexture();

function pointMaterial(dim) {
  return new THREE.ShaderMaterial({
    uniforms: {
      uTex: { value: sprite }, uTime: { value: 0 }, uScale: { value: 300 },
      uAccent: { value: ACCENT }, uDim: { value: dim }, uScanR: { value: -1 }, uScanOn: { value: 0 },
    },
    vertexShader: `
      attribute vec3 aColor; attribute float aSize; attribute float aHi;
      uniform float uTime, uScale, uScanR, uScanOn; uniform vec3 uAccent;
      varying vec3 vColor;
      void main() {
        float wave = 0.5 + 0.5 * sin(uTime * 2.4);
        float rr = length(position);
        float near = (1.0 - smoothstep(0.0, 0.4, abs(rr - uScanR))) * uScanOn;
        float grow = 1.0 + aHi * 0.5 + near * 0.8;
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
        gl_FragColor = vec4(vColor, 1.0) * a * uDim;
      }
    `,
    transparent: true, depthWrite: false, blending: THREE.NormalBlending,
  });
}
const dataMat = pointMaterial(1.0);
const dustMat = pointMaterial(0.5);
const allMats = [dataMat, dustMat];

// faint static depth field
(function dust() {
  const N = 220;
  const pos = new Float32Array(N * 3), col = new Float32Array(N * 3), size = new Float32Array(N), hi = new Float32Array(N);
  let seed = 7;
  const rnd = () => ((seed = (seed * 9301 + 49297) % 233280) / 233280);
  for (let i = 0; i < N; i++) {
    const r = 1.8 + rnd() * 2.6, th = rnd() * Math.PI * 2, ph = Math.acos(2 * rnd() - 1);
    pos[i * 3] = r * Math.sin(ph) * Math.cos(th);
    pos[i * 3 + 1] = r * Math.sin(ph) * Math.sin(th);
    pos[i * 3 + 2] = r * Math.cos(ph);
    col[i * 3] = 0.36; col[i * 3 + 1] = 0.4; col[i * 3 + 2] = 0.5;
    size[i] = 0.018 + rnd() * 0.02; hi[i] = 0;
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  g.setAttribute("aColor", new THREE.BufferAttribute(col, 3));
  g.setAttribute("aSize", new THREE.BufferAttribute(size, 1));
  g.setAttribute("aHi", new THREE.BufferAttribute(hi, 1));
  scene.add(new THREE.Points(g, dustMat));
})();

function buildNodes(points) {
  idToIndex = new Map(points.map((p, i) => [p.id, i]));
  highlighted.clear();
  nodes = points.map((p) => {
    const h = { x: p.x * 1.15, y: p.y * 1.15, z: p.z * 1.15 };
    return { id: p.id, label: p.label, home: h, cur: { ...h } };
  });

  if (dataPoints) { scene.remove(dataPoints); dataPoints.geometry.dispose(); }
  if (links) { scene.remove(links); links.geometry.dispose(); links = null; }
  if (!nodes.length) { dataPoints = null; setVizStatus(); return; }

  const n = nodes.length;
  const pos = new Float32Array(n * 3), col = new Float32Array(n * 3), size = new Float32Array(n), hi = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    pos[i * 3] = nodes[i].cur.x; pos[i * 3 + 1] = nodes[i].cur.y; pos[i * 3 + 2] = nodes[i].cur.z;
    col[i * 3] = BASE.r; col[i * 3 + 1] = BASE.g; col[i * 3 + 2] = BASE.b;
    size[i] = 0.075; hi[i] = 0;
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  g.setAttribute("aColor", new THREE.BufferAttribute(col, 3));
  g.setAttribute("aSize", new THREE.BufferAttribute(size, 1));
  g.setAttribute("aHi", new THREE.BufferAttribute(hi, 1));
  dataPoints = new THREE.Points(g, dataMat);
  scene.add(dataPoints);
  setVizStatus();
}

function writePositions() {
  if (!dataPoints) return;
  const a = dataPoints.geometry.getAttribute("position");
  for (let i = 0; i < nodes.length; i++) {
    a.array[i * 3] = nodes[i].cur.x; a.array[i * 3 + 1] = nodes[i].cur.y; a.array[i * 3 + 2] = nodes[i].cur.z;
  }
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

function setVizStatus(text, searching) {
  vizStatus.classList.toggle("searching", !!searching);
  vizStatus.textContent = text || `${nodes.length} node${nodes.length === 1 ? "" : "s"}`;
}

// centroid → accent lines connecting matched nodes
function setLinks(idxs) {
  if (links) { scene.remove(links); links.geometry.dispose(); links = null; }
  if (idxs.length < 1) return;
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.BufferAttribute(new Float32Array(idxs.length * 6), 3));
  links = new THREE.LineSegments(g, new THREE.LineBasicMaterial({ color: 0x7c8bff, transparent: true, opacity: 0 }));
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

// --- cinematic (calm, contained) ---
async function scanWave() {
  setVizStatus("searching…", true);
  for (const m of allMats) m.uniforms.uScanOn.value = 1;
  await tween(700, (t) => { for (const m of allMats) m.uniforms.uScanR.value = t * 3.4; }, easeOut);
  for (const m of allMats) m.uniforms.uScanOn.value = 0;
}
async function focus(ids) {
  const idxs = ids.map((id) => idToIndex.get(id)).filter((i) => i !== undefined);
  if (!idxs.length) { setVizStatus("no match", true); return; }
  setVizStatus(`${idxs.length} matched`);
  setHi(ids);
  setLinks(idxs);
  const c = centroid(idxs);
  const starts = idxs.map((i) => ({ ...nodes[i].cur }));
  await tween(650, (t) => {
    for (let k = 0; k < idxs.length; k++) {
      const nd = nodes[idxs[k]], s = starts[k];
      nd.cur.x = lerp(s.x, lerp(s.x, c.x, 0.22), t);
      nd.cur.y = lerp(s.y, lerp(s.y, c.y, 0.22), t);
      nd.cur.z = lerp(s.z, lerp(s.z, c.z, 0.22), t);
    }
    writePositions();
    if (links) {
      const arr = links.geometry.getAttribute("position").array;
      for (let k = 0; k < idxs.length; k++) {
        const nd = nodes[idxs[k]];
        arr[k * 6] = nd.cur.x; arr[k * 6 + 1] = nd.cur.y; arr[k * 6 + 2] = nd.cur.z;
        arr[k * 6 + 3] = c.x; arr[k * 6 + 4] = c.y; arr[k * 6 + 5] = c.z;
      }
      links.geometry.getAttribute("position").needsUpdate = true;
      links.material.opacity = t * 0.4;
    }
  });
}
async function release(ids) {
  const idxs = ids.map((id) => idToIndex.get(id)).filter((i) => i !== undefined);
  if (idxs.length) {
    const starts = idxs.map((i) => ({ ...nodes[i].cur }));
    await tween(600, (t) => {
      for (let k = 0; k < idxs.length; k++) {
        const nd = nodes[idxs[k]];
        nd.cur.x = lerp(starts[k].x, nd.home.x, t);
        nd.cur.y = lerp(starts[k].y, nd.home.y, t);
        nd.cur.z = lerp(starts[k].z, nd.home.z, t);
      }
      writePositions();
      if (links) links.material.opacity = (1 - t) * 0.4;
    });
  }
  if (links) { scene.remove(links); links.geometry.dispose(); links = null; }
  setHi([]);
  setVizStatus();
}

// --- hover ---
const raycaster = new THREE.Raycaster();
raycaster.params.Points.threshold = 0.09;
const pointer = new THREE.Vector2();
let inside = false;
canvas.addEventListener("pointermove", (e) => {
  inside = true;
  const r = canvas.getBoundingClientRect();
  pointer.x = ((e.clientX - r.left) / r.width) * 2 - 1;
  pointer.y = -((e.clientY - r.top) / r.height) * 2 + 1;
  tooltip.style.left = e.clientX - r.left + "px";
  tooltip.style.top = e.clientY - r.top + "px";
});
canvas.addEventListener("pointerleave", () => { inside = false; tooltip.hidden = true; });
function updateHover() {
  if (!inside || !dataPoints || busy) { tooltip.hidden = true; return; }
  raycaster.setFromCamera(pointer, camera);
  const hit = raycaster.intersectObject(dataPoints);
  if (hit.length) {
    const nd = nodes[hit[0].index];
    tooltip.textContent = `#${nd.id} · ${nd.label || "(empty)"}`;
    tooltip.hidden = false; canvas.style.cursor = "pointer";
  } else { tooltip.hidden = true; canvas.style.cursor = "grab"; }
}

// --- sizing (to the card, not the window) ---
function resize() {
  const w = canvas.clientWidth, h = canvas.clientHeight;
  if (!w || !h) return;
  renderer.setSize(w, h, false);
  camera.aspect = w / h; camera.updateProjectionMatrix();
  for (const m of allMats) m.uniforms.uScale.value = h;
}
new ResizeObserver(resize).observe(canvas);
resize();

const clock = new THREE.Clock();
function animate() {
  requestAnimationFrame(animate);
  now = clock.getElapsedTime() * 1000;
  const t = now / 1000;
  for (const m of allMats) m.uniforms.uTime.value = t;
  stepTweens();
  controls.autoRotate = !busy;
  controls.update();
  updateHover();
  renderer.render(scene, camera);
}
animate();

// ===========================================================================
// API
// ===========================================================================
async function refreshHealth() {
  try {
    const h = await (await fetch("/api/health")).json();
    statusEl.className = "pill " + (h.llm_ready ? "pill--up" : "pill--down");
    statusEl.querySelector(".pill-text").textContent = !h.llm_ready ? "offline"
      : !h.uploads_enabled ? "online · read-only"
      : h.persistent ? "online" : "online · ephemeral";
    statVectors.textContent = h.vectors;
    statChunks.textContent = h.chunks;
    const prev = modelSelect.value;
    modelSelect.innerHTML = "";
    for (const m of h.models) {
      const o = document.createElement("option");
      o.value = m.name;
      o.textContent = m.name + (m.available ? "" : "  · unavailable");
      o.disabled = !m.available;
      modelSelect.appendChild(o);
    }
    const first = h.models.find((m) => m.available);
    modelSelect.value = h.models.some((m) => m.name === prev && m.available) ? prev : (first ? first.name : (h.models[0] && h.models[0].name));
  } catch {
    statusEl.className = "pill pill--down";
    statusEl.querySelector(".pill-text").textContent = "no backend";
  }
}
async function refreshPoints() {
  try { buildNodes((await (await fetch("/api/points")).json()).points); } catch {}
}

// upload
async function uploadFile(file) {
  if (file.size > 4 * 1024 * 1024) { uploadMsg.hidden = false; uploadMsg.className = "upload-msg err"; uploadMsg.textContent = "File too large (4 MB max)."; return; }
  uploadMsg.hidden = false; uploadMsg.className = "upload-msg busy"; uploadMsg.textContent = `Embedding ${file.name}…`;
  const fd = new FormData(); fd.append("file", file);
  try {
    const r = await fetch("/api/upload", { method: "POST", body: fd });
    const raw = await r.text();
    let d;
    try { d = JSON.parse(raw); } catch { throw new Error(`Upload failed (HTTP ${r.status})`); }
    if (!r.ok) throw new Error(d.error || "upload failed");
    uploadMsg.className = "upload-msg ok"; uploadMsg.textContent = `Indexed ${d.indexed} chunks · ${d.vectors} vectors`;
    statVectors.textContent = d.vectors; statChunks.textContent = d.chunks;
    if (d.points) buildNodes(d.points);
  } catch (e) { uploadMsg.className = "upload-msg err"; uploadMsg.textContent = String(e.message || e); }
}
fileInput.addEventListener("change", () => fileInput.files[0] && uploadFile(fileInput.files[0]));
["dragover", "dragenter"].forEach((ev) => dropzone.addEventListener(ev, (e) => { e.preventDefault(); dropzone.classList.add("drag"); }));
["dragleave", "drop"].forEach((ev) => dropzone.addEventListener(ev, (e) => { e.preventDefault(); dropzone.classList.remove("drag"); }));
dropzone.addEventListener("drop", (e) => e.dataTransfer.files[0] && uploadFile(e.dataTransfer.files[0]));

// ===========================================================================
// Chat
// ===========================================================================
const escapeHtml = (s) => s.replace(/[&<>]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" }[c]));

function addUser(text) {
  chatEl.querySelector(".empty")?.remove();
  const m = document.createElement("div");
  m.className = "msg user";
  m.innerHTML = `<span class="role">You</span>`;
  const b = document.createElement("div"); b.className = "body"; b.textContent = text; m.appendChild(b);
  chatEl.appendChild(m); chatEl.scrollTop = chatEl.scrollHeight;
}
function addAssistant() {
  const m = document.createElement("div");
  m.className = "msg assistant";
  m.innerHTML = `<span class="role">VectorMind</span>`;
  const b = document.createElement("div"); b.className = "body pending";
  b.innerHTML = `<span class="dots"><span></span><span></span><span></span></span>`;
  m.appendChild(b); chatEl.appendChild(m); chatEl.scrollTop = chatEl.scrollHeight;
  return b;
}
function renderSources(context) {
  sourcesEl.innerHTML = "";
  if (!context || !context.length) { sourcesEl.innerHTML = `<div class="sources-empty">No vectors retrieved (safe prompt mode or empty index).</div>`; return; }
  for (const c of context) {
    const el = document.createElement("div");
    el.className = "source";
    el.innerHTML = `<div class="src-tag"><span>vector #${c.id}</span><span>L2 ${c.distance.toFixed(3)}</span></div><div class="src-text">${escapeHtml(c.text)}</div>`;
    sourcesEl.appendChild(el);
  }
}

async function ask(text) {
  if (busy) return;
  busy = true; sendBtn.disabled = true;
  setHi([]);
  addUser(text);
  const bubble = addAssistant();

  const fd = new FormData();
  fd.append("query", text);
  fd.append("model", modelSelect.value || "");
  fd.append("safe_prompt", safeMode.checked ? "true" : "false");

  let answer = "", revealReady = false, cinematic = null, matchedIds = [];
  const reveal = () => {
    bubble.classList.remove("pending");
    bubble.innerHTML = "";
    bubble.classList.add("cursor");
    bubble.textContent = answer;
    setVizStatus("answering…", true);
    chatEl.scrollTop = chatEl.scrollHeight;
  };

  try {
    const resp = await fetch("/api/ask", { method: "POST", body: fd });
    if (!resp.ok) {
      const body = await resp.text();
      let msg = `HTTP ${resp.status}`;
      try { const j = JSON.parse(body); msg = j.error || (typeof j.detail === "string" ? j.detail : msg); } catch {}
      throw new Error(`Request failed: ${msg}`);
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
          matchedIds = payload.ids || [];
          renderSources(payload.context);
          cinematic = (async () => { await scanWave(); await focus(matchedIds); revealReady = true; reveal(); })();
        } else if (ev[1] === "token") {
          answer += payload.text;
          if (revealReady) { bubble.textContent = answer; chatEl.scrollTop = chatEl.scrollHeight; }
        } else if (ev[1] === "error") {
          if (cinematic) await cinematic;
          revealReady = true; bubble.classList.remove("pending", "cursor");
          bubble.textContent = answer + (answer ? "\n\n" : "") + "⚠ " + payload.message;
        }
      }
    }
    if (cinematic) await cinematic;
    if (!revealReady) { revealReady = true; reveal(); }
  } catch (e) {
    bubble.classList.remove("pending");
    bubble.textContent = "⚠ " + (e.message || e);
  } finally {
    bubble.classList.remove("cursor");
    await release(matchedIds);
    busy = false; sendBtn.disabled = false; queryEl.focus();
  }
}

// composer
queryEl.addEventListener("input", () => { queryEl.style.height = "auto"; queryEl.style.height = Math.min(queryEl.scrollHeight, 160) + "px"; });
queryEl.addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); form.requestSubmit(); } });
form.addEventListener("submit", (e) => {
  e.preventDefault();
  const text = queryEl.value.trim();
  if (!text) return;
  queryEl.value = ""; queryEl.style.height = "auto";
  ask(text);
});

// boot
refreshHealth();
refreshPoints();
setInterval(() => { if (!busy) refreshHealth(); }, 15000);
