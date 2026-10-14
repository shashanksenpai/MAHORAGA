import * as THREE from "three";
import { OrbitControls } from "/static/vendor/OrbitControls.js";
import { EffectComposer } from "/static/vendor/jsm/postprocessing/EffectComposer.js";
import { RenderPass } from "/static/vendor/jsm/postprocessing/RenderPass.js";
import { ShaderPass } from "/static/vendor/jsm/postprocessing/ShaderPass.js";
import { UnrealBloomPass } from "/static/vendor/jsm/postprocessing/UnrealBloomPass.js";
import { OutputPass } from "/static/vendor/jsm/postprocessing/OutputPass.js";
import { Fighter, decodeStream, loadBody, loadTopology } from "/static/arena/body.js";
import { createStage } from "/static/arena/stage.js";

// ====================================================================== helpers
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const pretty = (s) => String(s ?? "").replaceAll("_", " ");
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const clamp01 = (x) => Math.max(0, Math.min(1, x));
const MAHORAGA = "#7df9ff";
const QUERY = new URLSearchParams(location.search);
const LAB = QUERY.get("lab");
const PREVIEW = QUERY.get("preview");
// 24-joint engine skeleton (SMPL order), only used by the debug overlay (key K)
const PARENTS = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21];

// ====================================================================== renderer and scene
const canvas = $("gl");
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: "high-performance" });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 1.75));
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.0;
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x010403);
const camera = new THREE.PerspectiveCamera(34, 1, 0.05, 90);
camera.position.set(0, 1.5, 6);
const controls = new OrbitControls(camera, canvas);
controls.enableDamping = true;
controls.enabled = false;
controls.target.set(0, 1, 0);
controls.maxPolarAngle = Math.PI * 0.495;

const stage = createStage(scene);

const composer = new EffectComposer(renderer);
composer.addPass(new RenderPass(scene, camera));
const bloom = new UnrealBloomPass(new THREE.Vector2(256, 256), 0.5, 0.5, 0.68);
composer.addPass(bloom);
// grade: green in the shadows, a vignette and a breath of grain
const grade = new ShaderPass({
  uniforms: { tDiffuse: { value: null }, uTime: { value: 0 }, uPunch: { value: 0 } },
  vertexShader: `varying vec2 vUv; void main(){ vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`,
  fragmentShader: `
    uniform sampler2D tDiffuse; uniform float uTime; uniform float uPunch; varying vec2 vUv;
    float hash(vec2 p){ p = fract(p * vec2(123.34, 456.21)); p += dot(p, p + 45.32); return fract(p.x * p.y); }
    void main(){
      vec2 d = vUv - 0.5;
      float r2 = dot(d, d);
      vec2 shift = d * (0.0025 + 0.012 * uPunch) * r2 * 4.0;
      vec3 c = vec3(texture2D(tDiffuse, vUv + shift).r, texture2D(tDiffuse, vUv).g, texture2D(tDiffuse, vUv - shift).b);
      float lum = dot(c, vec3(0.299, 0.587, 0.114));
      c += vec3(0.0, 0.012, 0.006) * (1.0 - smoothstep(0.0, 0.25, lum));
      c *= 1.0 - 0.55 * smoothstep(0.18, 0.62, r2);
      c += (hash(vUv * 800.0 + uTime) - 0.5) * 0.022;
      gl_FragColor = vec4(c, 1.0);
    }`,
});
composer.addPass(grade);
composer.addPass(new OutputPass());

let viewShift = 0; // px: keeps the action centred in the part of the screen the side panel leaves free
function resize() {
  const w = window.innerWidth, h = window.innerHeight;
  renderer.setSize(w, h, false);
  composer.setSize(w, h);
  camera.aspect = w / h;
  if (viewShift) camera.setViewOffset(w, h, viewShift, 0, w, h); else camera.clearViewOffset();
  camera.updateProjectionMatrix();
}
window.addEventListener("resize", resize);
resize();
function setViewShift(px) { viewShift = px; resize(); }

// ====================================================================== effects
const fx = [];
const dotTex = (() => { // soft round particle
  const c = document.createElement("canvas"); c.width = c.height = 32;
  const g = c.getContext("2d"), gr = g.createRadialGradient(16, 16, 0, 16, 16, 16);
  gr.addColorStop(0, "rgba(255,255,255,1)"); gr.addColorStop(0.35, "rgba(255,255,255,0.75)"); gr.addColorStop(1, "rgba(255,255,255,0)");
  g.fillStyle = gr; g.fillRect(0, 0, 32, 32);
  return new THREE.CanvasTexture(c);
})();
function spark(point, color, big) {
  const n = big ? 60 : 26;
  const g = new THREE.BufferGeometry();
  const pos = new Float32Array(n * 3), vel = [];
  for (let i = 0; i < n; i++) {
    pos.set(point, i * 3);
    vel.push(new THREE.Vector3(Math.random() - 0.5, Math.random() - 0.3, Math.random() - 0.5).normalize().multiplyScalar(1.5 + Math.random() * (big ? 4.2 : 2.2)));
  }
  g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  const m = new THREE.PointsMaterial({ color, map: dotTex, size: big ? 0.075 : 0.05, transparent: true, blending: THREE.AdditiveBlending, depthWrite: false });
  const pts = new THREE.Points(g, m);
  scene.add(pts);
  const ring = new THREE.Mesh(new THREE.RingGeometry(0.05, 0.078, 40), new THREE.MeshBasicMaterial({ color, transparent: true, side: THREE.DoubleSide, blending: THREE.AdditiveBlending, depthWrite: false }));
  ring.position.fromArray(point);
  scene.add(ring);
  fx.push({ pts, vel, ring, life: 0, max: big ? 0.7 : 0.5, grow: big ? 11 : 7 });
}
function floatText(point, text, color) {
  const c = document.createElement("canvas"); c.width = 256; c.height = 96;
  const g = c.getContext("2d");
  g.font = "600 54px Bahnschrift, Segoe UI, sans-serif"; g.textAlign = "center"; g.textBaseline = "middle";
  g.shadowColor = color; g.shadowBlur = 18; g.fillStyle = "#fff"; g.fillText(text, 128, 48);
  const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: new THREE.CanvasTexture(c), transparent: true, depthTest: false }));
  s.scale.set(0.34, 0.128, 1);
  s.position.fromArray(point).add(new THREE.Vector3(0, 0.16, 0));
  s.renderOrder = 10;
  scene.add(s);
  fx.push({ sprite: s, life: 0, max: 1.0 });
}
let shake = 0;
function stepFx(dt) {
  for (let i = fx.length - 1; i >= 0; i--) {
    const e = fx[i];
    e.life += dt;
    const u = e.life / e.max;
    if (e.pts) {
      const p = e.pts.geometry.attributes.position.array;
      e.vel.forEach((v, k) => { p[k * 3] += v.x * dt; p[k * 3 + 1] += v.y * dt - 2.5 * dt * e.life; p[k * 3 + 2] += v.z * dt; });
      e.pts.geometry.attributes.position.needsUpdate = true;
      e.pts.material.opacity = 1 - u;
      e.ring.scale.setScalar(1 + u * e.grow);
      e.ring.material.opacity = (1 - u) * 0.9;
      e.ring.lookAt(camera.position);
    }
    if (e.sprite) { e.sprite.position.y += dt * 0.45; e.sprite.material.opacity = 1 - u * u; }
    if (u >= 1) {
      if (e.pts) { scene.remove(e.pts, e.ring); e.pts.geometry.dispose(); e.ring.geometry.dispose(); }
      if (e.sprite) { scene.remove(e.sprite); e.sprite.material.map.dispose(); }
      fx.splice(i, 1);
    }
  }
}

// Strike trails: a ribbon behind each fist and foot, lit only when the limb is fast.
const TRAIL = 14;
class Trails {
  constructor(color) {
    this.color = new THREE.Color(color);
    this.hist = [[], [], [], []];
    this.meshes = this.hist.map(() => {
      const g = new THREE.BufferGeometry();
      g.setAttribute("position", new THREE.BufferAttribute(new Float32Array(TRAIL * 2 * 3), 3));
      g.setAttribute("color", new THREE.BufferAttribute(new Float32Array(TRAIL * 2 * 3), 3));
      const idx = [];
      for (let i = 0; i < TRAIL - 1; i++) idx.push(i * 2, i * 2 + 1, i * 2 + 2, i * 2 + 1, i * 2 + 3, i * 2 + 2);
      g.setIndex(idx);
      const m = new THREE.Mesh(g, new THREE.MeshBasicMaterial({ vertexColors: true, transparent: true, blending: THREE.AdditiveBlending, depthWrite: false, side: THREE.DoubleSide }));
      m.frustumCulled = false;
      scene.add(m);
      return m;
    });
    this.tmp = new THREE.Vector3();
  }
  update(tips, widths, rate, moving) {
    tips.forEach((tip, k) => {
      const h = this.hist[k];
      if (moving) { h.push(tip.clone()); if (h.length > TRAIL) h.shift(); }
      const n = h.length, g = this.meshes[k].geometry;
      const pa = g.attributes.position.array, ca = g.attributes.color.array;
      const sp = n > 2 ? h[n - 1].distanceTo(h[n - 3]) * 30 * rate.fps / Math.max(rate.play, 0.05) / 60 : 0;
      const on = clamp01((sp - 4.0) / 5.0);
      for (let i = 0; i < TRAIL; i++) {
        const j = Math.max(0, n - TRAIL + i), q = h[j] || tip, prev = h[Math.max(0, j - 1)] || q;
        // ribbon width across the direction of travel, facing the camera
        const dir = this.tmp.subVectors(q, prev);
        const side = dir.cross(new THREE.Vector3().subVectors(camera.position, q)).normalize().multiplyScalar(widths[k] * (i / (TRAIL - 1)));
        pa.set([q.x + side.x, q.y + side.y, q.z + side.z, q.x - side.x, q.y - side.y, q.z - side.z], i * 6);
        const a = (i / (TRAIL - 1)) ** 2 * on * 0.8;
        for (let c = 0; c < 2; c++) ca.set([this.color.r * a, this.color.g * a, this.color.b * a], i * 6 + c * 3);
      }
      g.attributes.position.needsUpdate = true;
      g.attributes.color.needsUpdate = true;
    });
  }
  reset() { this.hist.forEach((h) => (h.length = 0)); }
  dispose() { this.meshes.forEach((m) => { scene.remove(m); m.geometry.dispose(); }); }
}

// Mahoraga's wheel: it turns one notch every time he adapts.
function makeWheel(color) {
  const w = new THREE.Group();
  const m = new THREE.MeshBasicMaterial({ color });
  w.add(new THREE.Mesh(new THREE.TorusGeometry(0.17, 0.008, 8, 48), m));
  w.add(new THREE.Mesh(new THREE.TorusGeometry(0.05, 0.007, 8, 24), m));
  for (let k = 0; k < 8; k++) {
    const a = (k / 8) * Math.PI * 2;
    const sp = new THREE.Mesh(new THREE.CylinderGeometry(0.005, 0.005, 0.25, 6), m);
    sp.position.set(Math.cos(a) * 0.12, Math.sin(a) * 0.12, 0);
    sp.rotation.z = a - Math.PI / 2;
    w.add(sp);
    const knob = new THREE.Mesh(new THREE.SphereGeometry(0.014, 8, 6), m);
    knob.position.set(Math.cos(a) * 0.245, Math.sin(a) * 0.245, 0);
    w.add(knob);
  }
  const holder = new THREE.Group();
  w.rotation.x = Math.PI / 2;
  holder.add(w);
  holder.userData = { spin: w, turn: 0, target: 0 };
  return holder;
}

// ====================================================================== application state
// One fight at a time. `App.token` identifies it: every asynchronous step captures the token it
// started under and stops if the token has moved on, so nothing left over from a fight the user
// walked away from can touch the next one. Timers go through `later` and are cleared on exit.
const App = { screen: "menu", token: 0, timers: new Set(), loops: 0, leaves: 0 };
const S = {
  fighters: [], fight: null, opp: null, nRounds: 4, seed: 1, packets: [], round: null,
  frame: 0, playing: false, speed: 1, cinematic: true, camAngle: 0.6, results: [], hitIdx: 0, ctrIdx: 0,
  liveIdx: 0, stream: null, bodies: [], bodyIds: [], trails: [], wheel: null,
  phase: "idle", // idle | intro | fighting | ended | report
  slow: 0, rate: 1, time: 0, debug: null, lab: false, punch: 0, paused: false,
};
const SCREENS = ["menu", "select", "report"];
const SIDE = () => parseFloat(getComputedStyle(document.documentElement).getPropertyValue("--side")) || 420;

function later(fn, ms) {
  const id = setTimeout(() => { App.timers.delete(id); fn(); }, ms);
  App.timers.add(id);
  return id;
}
// resolves true after `ms` if the fight it belongs to is still the current one, else never
function wait(ms, tok) { return new Promise((res) => later(() => { if (tok === App.token) res(true); }, ms)); }
function clearTimers() { for (const id of App.timers) clearTimeout(id); App.timers.clear(); }
function show(screen) {
  App.screen = screen;
  for (const id of SCREENS) $(id).hidden = id !== screen;
  const inFight = screen === "fight";
  for (const id of ["hud", "mind", "transport", "topbar"]) $(id).hidden = !inFight;
  setViewShift(inFight ? SIDE() / 2 : 0);
}

async function ensureBodies(fighters) {
  const ids = fighters.map((f) => f.id);
  if (ids.join() === S.bodyIds.join() && S.bodies.length) return;
  disposeBodies();
  const topo = await loadTopology();
  const data = await Promise.all(ids.map(loadBody));
  S.bodies = fighters.map((f, k) => new Fighter(scene, topo, data[k], { color: f.color }));
  S.bodies.forEach((b, k) => b.material.uniforms.uRivalColor.value.copy(S.bodies[1 - k].color));
  S.trails = fighters.map((f) => new Trails(f.color));
  S.bodyIds = ids;
  if (ids[0] === "mahoraga") { S.wheel = makeWheel(new THREE.Color(fighters[0].color)); scene.add(S.wheel); }
}
function disposeBodies() {
  S.bodies.forEach((b) => b.dispose()); S.trails.forEach((t) => t.dispose());
  if (S.wheel) { scene.remove(S.wheel); S.wheel.traverse((o) => { o.geometry?.dispose(); o.material?.dispose(); }); }
  S.bodies = []; S.trails = []; S.bodyIds = []; S.wheel = null;
}
function clearFx() {
  for (const e of fx) {
    if (e.pts) { scene.remove(e.pts, e.ring); e.pts.geometry.dispose(); e.ring.geometry.dispose(); }
    if (e.sprite) { scene.remove(e.sprite); e.sprite.material.map.dispose(); }
  }
  fx.length = 0;
}

function decodeJoints(g) {
  const bin = atob(g.b64);
  const u8 = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
  return new Int16Array(u8.buffer);
}

// ====================================================================== text for what he learned
const pct = (x) => (x == null ? "–" : `${Math.round(x * 100)}%`);
const num = (x, d = 0) => (x == null ? "–" : Number(x).toFixed(d));
const CLASS_WORDS = { punch_high: "head punches", punch_mid: "body punches", kick_low: "low kicks", kick_mid: "body kicks", kick_high: "high kicks", close: "knees and elbows" };
const named = (x) => CLASS_WORDS[x] || pretty(x); // a technique family, or a kind of attack not told apart yet
function liveText(j) {
  // one line per learning update, filled in from the numbers the update carries
  if (j.kind === "recognition") return [`Reads <b>${esc(pretty(j.family))}</b> sooner`, `seen ${j.seen}×: told apart ${j.extra_frames} frames after noticing it`];
  if (j.kind === "defence") return [`<b>${esc(pretty(j.defence))}</b> against ${esc(named(j.against))}: ${j.worth >= 0.5 ? "kept it out" : "did not hold"}`, `belief ${num(j.belief[0], 2)} → ${num(j.belief[1], 2)} after ${j.trials} trial${j.trials === 1 ? "" : "s"}`];
  if (j.kind === "attack") return [`<b>${esc(pretty(j.strike))}</b> ${j.when === "open" ? "into an opening" : "as an opener"}: ${esc(j.outcome)}`, `belief ${num(j.belief[0], 2)} → ${num(j.belief[1], 2)} after ${j.trials} trials`];
  if (j.kind === "acquired") return [`New: <b>${esc(pretty(j.technique))}</b>`, `${esc(j.how)} · ${esc(pretty(j.why))}`];
  return [esc(j.kind), ""];
}

// ====================================================================== learning log (side panel)
function gauge(label, value, text) {
  return `<div class="gauge"><div class="lab"><span>${label}</span><b>${text}</b></div><div class="bar"><i style="width:${Math.round(clamp01(value) * 100)}%"></i></div></div>`;
}
function renderMind(p) {
  const plan = p.plan;
  const ctr = plan.spec.counters;
  $("mCounters").innerHTML = ctr.length
    ? ctr.map((c, i) => `<div class="it" data-trig="${esc(c.trigger)}" id="ctr${i}">IF <b>${esc(pretty(c.trigger))}</b> (${c.when === "start" ? "as it starts" : "as he recovers"}) → ${c.response.map((r) => esc(pretty(r))).join(" › ")}<small>${esc(pretty(c.why))}</small></div>`).join("")
    : `<div class="empty">None yet. Counter rules are found in imagined sparring between rounds.</div>`;
  const got = new Set(S.packets.filter((q) => q && q.kind === "mind").flatMap((q) => q.mind.new_moves.map((m) => m.name)));
  $("mMoves").innerHTML = [...plan.known, ...(plan.defences || [])].map((m) => `<span class="tag ${got.has(m) ? "new" : ""}">${esc(pretty(m))}</span>`).join("");
  const prev = S.packets.filter((q) => q && q.kind === "mind").at(-1)?.mind;
  $("mEyes").innerHTML = prev
    ? `Between rounds the recognizer re-read the round from the bodies: ${(prev.eyes_accuracy * 100).toFixed(1)}% of frames named exactly${prev.eyes_family_accuracy != null ? `, ${(prev.eyes_family_accuracy * 100).toFixed(1)}% in the right family` : ""}; ${prev.moves_seen} moves read.`
    : "During a round he sees what a fighter standing there would see, a little late. Between rounds the recognizer re-reads the whole round.";
  $("mLive").innerHTML = `<div class="empty">Nothing yet.</div>`;
  $("mLiveCount").textContent = "";
  S.liveIdx = 0; S.liveShown = []; S.gaugeIdx = -2;
  mindGauges();
}
function mindGauges() {
  const R = S.round;
  if (!R || !R.caution) { $("mGauges").innerHTML = ""; return; }
  const i = Math.min(Math.floor(S.frame / 30), R.caution.length - 1);
  if (i === S.gaugeIdx && $("mGauges").childElementCount) return; // once a second is enough
  S.gaugeIdx = i;
  const know = i >= 0 ? 1 - R.caution[i] : R.plan.knowledge ?? 0;
  $("mGauges").innerHTML = gauge("KNOWS HIS OPPONENT", know, pct(know)) + gauge("CAUTION", 1 - know, pct(1 - know));
}
function mindLive() {
  const R = S.round, L = R.learned_live || [];
  let changed = false;
  while (S.liveIdx < L.length && L[S.liveIdx].t <= S.frame) { S.liveShown.push(L[S.liveIdx++]); changed = true; }
  if (!changed) return;
  $("mLiveCount").textContent = `${S.liveShown.length} update${S.liveShown.length === 1 ? "" : "s"}`;
  $("mLive").innerHTML = S.liveShown.slice(-7).reverse().map((j) => { const [a, b] = liveText(j); return `<div class="it ${j.kind}">${a}<small>${b}</small></div>`; }).join("");
}

// ====================================================================== timeline
function drawTimeline() {
  const c = $("timeline"), w = c.clientWidth, h = 34, dpr = window.devicePixelRatio || 1;
  if (c.width !== Math.round(w * dpr)) { c.width = Math.round(w * dpr); c.height = h * dpr; }
  const g = c.getContext("2d"); g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, w, h);
  const R = S.round; if (!R) return;
  const X = (t) => (t / R.n_frames) * w;
  g.fillStyle = "rgba(255,255,255,0.05)"; g.fillRect(0, h / 2 - 1, w, 2);
  for (const hh of R.hits || []) {
    if (hh.outcome !== "hit") continue;
    g.fillStyle = hh.attacker === 0 ? MAHORAGA : S.opp.color;
    const up = hh.attacker === 0;
    const len = 3 + hh.damage * 1.2;
    g.fillRect(X(hh.t) - 1, up ? h / 2 - len : h / 2, 2, len);
  }
  for (const [t] of R.counters_used || []) { g.fillStyle = "#3dffa8"; g.beginPath(); g.arc(X(t), 4, 2.5, 0, 7); g.fill(); }
  for (const j of R.learned_live || []) { g.fillStyle = "rgba(255,200,87,0.8)"; g.fillRect(X(j.t), h - 4, 1.5, 4); }
  g.fillStyle = "#fff"; g.fillRect(X(S.frame) - 1, 0, 2, h);
}
$("track").addEventListener("click", (e) => {
  if (!S.round) return;
  const r = $("track").getBoundingClientRect();
  seek(((e.clientX - r.left) / r.width) * S.round.n_frames);
});

// ====================================================================== playback
async function setRound(p) {
  await ensureBodies(p.fighters);
  S.round = p;
  S.stream = decodeStream(p.rig);
  S.debug?.reset(p);
  const know = p.plan?.knowledge ?? 0;
  S.bodies[0].material.uniforms.uAura.value = S.bodyIds[0] === "mahoraga" ? clamp01(know) * 0.8 : 0;
  if (S.wheel) S.wheel.userData.target = S.wheel.userData.turn = ((p.round ?? 1) - 1) * (Math.PI / 4);
  document.documentElement.style.setProperty("--opp", p.fighters[1].color);
  S.frame = 0; S.hitIdx = 0; S.ctrIdx = 0; S.slow = 0;
  S.bodies.forEach((b) => b.resetTrail()); S.trails.forEach((t) => t.reset());
  if (p.kind === "lab") return;
  $("nameA").textContent = "MAHORAGA"; $("styleA").textContent = know >= 0.5 ? "Knows his man" : know > 0 ? "Learning" : "First contact";
  $("nameB").textContent = p.fighters[1].name.toUpperCase(); $("styleB").textContent = p.fighters[1].style;
  $("lvl").textContent = `KNOWS ${Math.round(know * 100)}%`;
  $("roundTxt").textContent = `ROUND ${p.round} / ${p.n_rounds}`;
  renderPips();
  renderMind(p);
}
function renderPips() {
  $("pips").innerHTML = Array.from({ length: S.nRounds }, (_, i) => {
    const r = S.results[i];
    return `<span class="${r == null ? "" : r === 0 ? "a" : r === 1 ? "b" : ""}"></span>`;
  }).join("");
}
function seek(f) {
  const R = S.round;
  S.frame = Math.max(0, Math.min(R.n_frames - 1, f));
  const hits = R.hits || [], ctr = R.counters_used || [];
  S.hitIdx = hits.findIndex((h) => h.t >= S.frame); if (S.hitIdx < 0) S.hitIdx = hits.length;
  S.ctrIdx = ctr.findIndex((c) => c[0] >= S.frame); if (S.ctrIdx < 0) S.ctrIdx = ctr.length;
  S.liveIdx = 0; S.liveShown = []; $("mLive").innerHTML = `<div class="empty">Nothing yet.</div>`; $("mLiveCount").textContent = "";
  S.bodies.forEach((b) => b.resetTrail()); S.trails.forEach((t) => t.reset());
  S.slow = 0;
}
function currentMove(k) {
  const L = S.round.labels[k];
  for (let i = L.length - 1; i >= 0; i--) if (L[i][0] <= S.frame) return S.frame < L[i][0] + L[i][1] ? L[i][2] : null;
  return null;
}
function hud() {
  const R = S.round;
  if (R.kind === "lab") return;
  const i = Math.min(Math.floor(S.frame / R.health_step), R.health[0].length - 1);
  const hp = [R.health[0][i], R.health[1][i]];
  $("hpA").style.width = `${Math.max(0, hp[0])}%`; $("hpB").style.width = `${Math.max(0, hp[1])}%`;
  $("hpAtxt").textContent = Math.max(0, Math.round(hp[0])); $("hpBtxt").textContent = Math.max(0, Math.round(hp[1]));
  if (R.stamina) { $("staA").style.width = `${Math.max(0, R.stamina[0][i])}%`; $("staB").style.width = `${Math.max(0, R.stamina[1][i])}%`; }
  if (R.affect) {
    const a = Math.min(Math.floor(S.frame / R.affect.step), R.affect.words[0].length - 1);
    $("moodA").textContent = R.affect.words[0][a]; $("moodB").textContent = R.affect.words[1][a];
  }
  const sec = Math.max(0, (R.n_frames - S.frame) / R.fps);
  $("clock").textContent = `${Math.floor(sec / 60)}:${String(Math.floor(sec % 60)).padStart(2, "0")}`;
  const mv = (k) => { const m = currentMove(k); return m && !["idle", "guard"].includes(m) ? `▸ <b>${esc(pretty(m))}</b>` : ""; };
  $("moveA").innerHTML = mv(0); $("moveB").innerHTML = mv(1);
  mindGauges();
  mindLive();
}
function events() {
  const R = S.round;
  const hits = R.hits || [], ctr = R.counters_used || [];
  while (S.hitIdx < hits.length && hits[S.hitIdx].t <= S.frame) {
    const h = hits[S.hitIdx++];
    const atk = S.bodies[h.attacker], def = S.bodies[1 - h.attacker];
    const hex = `#${atk.color.getHexString()}`;
    if (h.outcome === "hit") {
      const big = h.damage >= 6;
      spark(h.point, atk.color, big);
      floatText(h.point, `-${Math.round(h.damage)}`, hex);
      shake = Math.max(shake, Math.min(0.07, 0.007 * h.damage));
      def.flash(Math.min(1, 0.35 + h.damage * 0.07));
      S.punch = Math.max(S.punch, Math.min(1, h.damage / 10));
      if (big) { S.slow = Math.max(S.slow, h.damage >= 9 ? 0.55 : 0.32); stage.pulse(h.point[0], h.point[2], atk.color, Math.min(1.2, h.damage / 8)); }
    } else {
      spark(h.point, new THREE.Color(0x9fb7d8), false);
      floatText(h.point, h.outcome.toUpperCase(), "#9fb7d8");
      def.flash(0.18);
    }
  }
  while (S.ctrIdx < ctr.length && ctr[S.ctrIdx][0] <= S.frame) {
    const [, tag] = ctr[S.ctrIdx++];
    const [what, trig] = tag.split(":");
    $("counterFlash").innerHTML = what === "punish" ? `◈ PUNISHING the recovery of <b>${esc(pretty(trig))}</b>` : `◈ COUNTER · read <b>${esc(pretty(trig))}</b>`;
    $("counterFlash").classList.add("on");
    later(() => $("counterFlash").classList.remove("on"), 1300);
    document.querySelectorAll(`#mCounters .it[data-trig="${CSS.escape(trig)}"]`).forEach((el) => { el.classList.add("fired"); later(() => el.classList.remove("fired"), 1100); });
    if (S.wheel) S.wheel.userData.target += Math.PI / 4;
  }
}

function banner(a, b = "", ms = 2200, tok = App.token) {
  const el = $("banner");
  el.querySelector(".b1").textContent = a; el.querySelector(".b2").textContent = b;
  el.classList.remove("show"); void el.offsetWidth; el.classList.add("show");
  return wait(ms, tok);
}

// ====================================================================== debug overlay (key K)
// The engine's own 24-joint skeleton drawn over the bodies, to check that the two agree.
function makeDebug() {
  const lines = [0, 1].map(() => {
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(new Float32Array(23 * 6), 3));
    const l = new THREE.LineSegments(g, new THREE.LineBasicMaterial({ color: 0xffffff, depthTest: false, transparent: true, opacity: 0.9 }));
    l.renderOrder = 20; l.frustumCulled = false;
    scene.add(l);
    return l;
  });
  let j = null, T = 0;
  return {
    reset(p) { j = decodeJoints(p.joints); T = p.joints.shape[0]; },
    update(fr) {
      if (!j) return;
      const i = Math.max(0, Math.min(T - 1, Math.round(fr)));
      lines.forEach((l, k) => {
        const a = l.geometry.attributes.position.array, o = (i * 2 + k) * 72;
        for (let c = 1; c < 24; c++) {
          const p = PARENTS[c];
          for (let d = 0; d < 3; d++) { a[(c - 1) * 6 + d] = j[o + p * 3 + d] / 1000; a[(c - 1) * 6 + 3 + d] = j[o + c * 3 + d] / 1000; }
        }
        l.geometry.attributes.position.needsUpdate = true;
      });
    },
    dispose() { lines.forEach((l) => { scene.remove(l); l.geometry.dispose(); l.material.dispose(); }); },
  };
}
function toggleDebug() {
  if (S.debug) { S.debug.dispose(); S.debug = null; return; }
  S.debug = makeDebug();
  if (S.round) S.debug.reset(S.round);
}

// ====================================================================== camera
const camTarget = new THREE.Vector3(0, 1, 0);
const _pa = new THREE.Vector3(), _pb = new THREE.Vector3(), _v = new THREE.Vector3(), _want = new THREE.Vector3();
let manualCam = false;
function updateCamera(dt) {
  if (!S.bodies.length || manualCam) return;
  const pa = S.bodies[0].bone("pelvis", _pa), pb = S.bodies[1].bone("pelvis", _pb);
  const mid = _v.addVectors(pa, pb).multiplyScalar(0.5); mid.y = 0.93;
  camTarget.lerp(mid, Math.min(1, dt * 3.0));
  if (!S.cinematic) { controls.target.copy(camTarget); return; }
  const sep = Math.hypot(pa.x - pb.x, pa.z - pb.z);
  const side = Math.atan2(pb.z - pa.z, pb.x - pa.x) + Math.PI / 2;
  S.camAngle += dt * 0.07;
  const ang = side + 0.6 * Math.sin(S.camAngle);
  const r = (3.25 + sep * 1.0) * (1 - 0.12 * clamp01(S.slow * 2.5));
  _want.set(camTarget.x + Math.cos(ang) * r, 1.15 + 0.22 * Math.sin(S.camAngle * 0.7), camTarget.z + Math.sin(ang) * r);
  camera.position.lerp(_want, Math.min(1, dt * 1.6));
  if (shake > 0) { camera.position.x += (Math.random() - 0.5) * shake; camera.position.y += (Math.random() - 0.5) * shake; shake *= 0.85; if (shake < 1e-4) shake = 0; }
  camera.lookAt(camTarget);
}
$("cam").onclick = () => {
  S.cinematic = !S.cinematic; controls.enabled = !S.cinematic;
  $("cam").textContent = S.cinematic ? "◎ CINEMATIC" : "◎ FREE CAMERA";
  if (!S.cinematic) controls.target.copy(camTarget);
};

// ====================================================================== main loop
// One requestAnimationFrame loop for the life of the page. It advances the round clock only while
// `S.playing`; pausing, leaving and the end of a round all just clear that flag.
const TIPS = [["l_hand", "l_fist"], ["r_hand", "r_fist"]];
const _tips = [0, 1, 2, 3].map(() => new THREE.Vector3());
const _f1 = new THREE.Vector3(), _f2 = new THREE.Vector3(), _hd = new THREE.Vector3(), _up = new THREE.Vector3();
const _Y = new THREE.Vector3(0, 1, 0), _far = new THREE.Vector3(0, 0, 99), _black = new THREE.Color(0, 0, 0);
const _rate = { fps: 60, play: 1 }, _widths = [0.035, 0.035, 0.04, 0.04];
function pose() {
  S.bodies.forEach((b, k) => b.pose(S.stream, k, S.frame));
  S.bodies.forEach((b, k) => {
    const other = S.bodies[1 - k];
    b.material.uniforms.uRivalPos.value.copy(other.bone("spine4", _v));
    if (S.solo) b.material.uniforms.uRivalColor.value.setScalar(0);
    b.extras.forEach((e) => { e.mat.uniforms.uRivalPos.value.copy(_v); e.mat.uniforms.uRivalColor.value.copy(other.color); });
    if (S.solo && k === 1) { stage.setFighter(k, _black, _far, _far, _far); return; }
    stage.setFighter(k, b.color, b.bone("pelvis", _pa), b.bone("l_toes", _f1), b.bone("r_toes", _f2));
  });
  if (S.wheel) {
    const b = S.bodies[0], w = S.wheel.userData;
    b.landmark("head", "head_top", _hd);
    b.direction("head", [0, 1, 0], _up);
    S.wheel.position.copy(_hd).addScaledVector(_up, 0.2);
    S.wheel.quaternion.setFromUnitVectors(_Y, _up);
    w.spin.rotation.z = w.turn;
  }
}
let last = performance.now();
function loop(now) {
  const dt = Math.min(0.05, (now - last) / 1000); last = now;
  S.time += dt;
  // slow motion after a heavy hit: time crawls, then snaps back
  S.slow = Math.max(0, S.slow - dt);
  const targetRate = S.slow > 0 ? 0.16 : 1;
  S.rate += (targetRate - S.rate) * Math.min(1, dt * (S.slow > 0 ? 30 : 7));
  S.punch = Math.max(0, S.punch - dt * 2.2);
  const play = S.speed * S.rate;
  stage.update(dt, S.playing ? S.rate : 0.3);
  grade.uniforms.uTime.value = S.time;
  grade.uniforms.uPunch.value = S.punch;
  if (S.round && S.stream && S.bodies.length) {
    if (S.playing) {
      S.frame += dt * S.round.fps * play;
      if (S.frame >= S.round.n_frames - 1) {
        if (S.lab) seek(0);
        else {
          // the round clock has run out: stop here. Nothing starts the next round but the user.
          S.frame = S.round.n_frames - 1; S.playing = false; $("play").textContent = "▶";
          if (S.phase === "fighting") { S.phase = "ended"; roundOver(App.token); }
        }
      }
      events();
    }
    pose();
    _rate.fps = 1 / Math.max(dt, 1e-3); _rate.play = play;
    S.bodies.forEach((b, k) => {
      b.tick(dt, S.time, S.playing, play);
      TIPS.forEach(([bone, pt], i) => b.landmark(bone, pt, _tips[i]));
      b.bone("l_toes", _tips[2]); b.bone("r_toes", _tips[3]);
      S.trails[k].update(_tips, _widths, _rate, S.playing);
    });
    if (S.wheel) { const w = S.wheel.userData; w.turn += (w.target - w.turn) * Math.min(1, dt * 4); }
    S.debug?.update(S.frame);
    if (App.screen === "fight") { hud(); drawTimeline(); }
  }
  stepFx(dt);
  updateCamera(dt);
  if (!S.cinematic && !manualCam) controls.update();
  composer.render();
  requestAnimationFrame(loop);
}
App.loops++;
requestAnimationFrame(loop);

function setPlaying(on) {
  if (!S.round || (S.phase !== "fighting" && S.phase !== "replay" && !S.lab)) return;
  S.playing = on; $("play").textContent = on ? "❚❚" : "▶";
}
$("play").onclick = () => setPlaying(!S.playing);
$("speed").onchange = (e) => (S.speed = +e.target.value);
window.addEventListener("keydown", (e) => {
  if (/INPUT|SELECT/.test(document.activeElement.tagName)) return;
  if (e.code === "Escape") {
    if (!$("confirm").hidden) return closeConfirm(false);
    if (!$("pause").hidden) return resume();
    if (App.screen === "fight" && !S.lab) return pause();
  }
  if (App.screen !== "fight" || !S.round || !$("pause").hidden || !$("confirm").hidden) return;
  if (e.code === "Space") { e.preventDefault(); setPlaying(!S.playing); }
  if (e.code === "ArrowRight") seek(S.frame + 1);
  if (e.code === "ArrowLeft") seek(S.frame - 1);
  if (e.code === "KeyK") toggleDebug();
});

// ====================================================================== server
async function api(url, body) {
  const r = await fetch(url, body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : {});
  if (!r.ok) { let m = await r.text(); try { m = JSON.parse(m).detail ?? m; } catch { /* plain */ } throw new Error(m); }
  return r.json();
}
// Packet `i` of the current fight, polling until it exists. Resolves null if the fight was left.
async function packet(i, tok, onWait) {
  const fight = S.fight;
  for (;;) {
    const st = await api(`/api/arena/${fight}/status`);
    if (tok !== App.token) return null;
    if (st.error) throw new Error(st.error);
    if (st.available > i) break;
    if (st.done) throw new Error("the fight ended before this round was computed");
    onWait?.(st.stage);
    await wait(700, tok);
  }
  const p = await api(`/api/arena/${fight}/packet/${i}`);
  if (tok !== App.token) return null;
  S.packets[i] = p;
  return p;
}
function stageText(st) {
  if (!st) return "";
  return {
    fighting: `SIMULATING ROUND ${st.round}…`,
    watching: "RE-READING THE ROUND THROUGH THE RECOGNIZER…",
    calibrating: "CALIBRATING HIS PICTURE OF THE OPPONENT…",
    sparring: `IMAGINED SPARRING · GENERATION ${st.gen ?? 0}/${st.gens ?? "?"}${st.best != null ? ` · BEST NET ${st.best >= 0 ? "+" : ""}${st.best}` : ""}`,
    ready: "READY",
  }[st.stage] || st.stage.toUpperCase();
}
function stageProgress(st) {
  if (!st) return 0;
  if (st.stage === "watching") return 0.12;
  if (st.stage === "calibrating") return 0.22;
  if (st.stage === "sparring") return 0.25 + 0.6 * ((st.gen || 0) / (st.gens || 8));
  if (st.stage === "fighting") return 0.92;
  return 1;
}

// ====================================================================== fight flow
async function beginFight() {
  const tok = ++App.token; // from here on, anything started before this call is stale
  clearTimers();
  $("selErr").hidden = true; $("go").disabled = true;
  try {
    S.nRounds = +$("nRounds").value; S.seed = +$("seed").value;
    $("loading").hidden = false; $("loadTxt").textContent = "SIMULATING ROUND 1…";
    const { fight } = await api("/api/arena/start", { opponent: S.opp.id, rounds: S.nRounds, seed: S.seed });
    if (tok !== App.token) { fetch(`/api/arena/${fight}/stop`, { method: "POST" }); return; }
    S.fight = fight; S.packets = []; S.results = []; S.lab = false;
    const p = await packet(0, tok, (st) => ($("loadTxt").textContent = stageText(st)));
    if (!p) return;
    $("loading").hidden = true;
    await playRound(p, tok);
  } catch (e) {
    if (tok !== App.token) return;
    $("loading").hidden = true; show("select");
    $("selErr").hidden = false; $("selErr").textContent = e.message;
    $("go").disabled = !S.opp;
  }
}
async function playRound(p, tok) {
  S.phase = "intro"; S.playing = false; S.paused = false;
  await setRound(p);
  if (tok !== App.token) return;
  show("fight");
  const know = p.plan.knowledge ?? 0;
  if (!(await banner(`ROUND ${p.round}`, p.round === 1 ? "MAHORAGA HAS NEVER SEEN THIS STYLE" : `HE KNOWS ${Math.round(know * 100)}% OF WHAT THIS OPPONENT THROWS`, 2000, tok))) return;
  if (!(await banner("FIGHT", "", 900, tok))) return;
  if (S.paused) return; // paused during the intro: resume() starts it
  S.phase = "fighting"; setPlaying(true);
}
async function roundOver(tok) {
  const R = S.round, w = R.result.winner;
  S.results[R.round - 1] = w;
  renderPips();
  const ko = R.result.ko != null;
  const title = w === 0 ? (ko ? "K.O. · MAHORAGA" : "MAHORAGA WINS") : w === 1 ? (ko ? `K.O. · ${S.opp.name.split(" ")[0].toUpperCase()}` : "ROUND LOST") : "DRAW";
  if (!(await banner(title, `${Math.max(0, Math.round(R.result.hp[0]))} — ${Math.max(0, Math.round(R.result.hp[1]))}`, 2100, tok))) return;
  await showReport(R, tok);
}

// ---------------------------------------------------------------------- the post-round report
const arrow = (now, prev, lowerIsBetter = false, d = 0) => {
  if (prev == null || now == null) return "";
  const diff = now - prev;
  if (Math.abs(diff) < 10 ** -d / 2) return `<small> same</small>`;
  const better = lowerIsBetter ? diff < 0 : diff > 0;
  return ` <small class="${better ? "up" : "down"}">${diff > 0 ? "▲" : "▼"} ${Math.abs(diff).toFixed(d)}</small>`;
};
function table(head, rows, empty) {
  if (!rows.length) return `<div class="empty">${empty}</div>`;
  return `<table><tr>${head.map((h) => `<th class="${h[1] || ""}">${h[0]}</th>`).join("")}</tr>${rows.map((r) => `<tr>${r.map((c, i) => `<td class="${head[i][1] || ""}">${c}</td>`).join("")}</tr>`).join("")}</table>`;
}
const est = (e) => (e ? `${num(e.frames, 0)} <small>(${num(e.lo, 0)}–${num(e.hi, 0)}, n=${e.n})</small>` : "–");
function renderReport(R) {
  const r = R.report, m = r.metrics, pv = r.previous, w = R.result.winner;
  const last = R.round >= R.n_rounds;
  $("rTitle").textContent = last ? `ROUND ${R.round} REPORT · FIGHT OVER` : `ROUND ${R.round} REPORT`;
  $("rResult").innerHTML = `Round ${R.round}: <b class="${w === 0 ? "win" : "loss"}">${w === 0 ? "WON" : w === 1 ? "LOST" : "DRAW"}</b> · Mahoraga ${Math.max(0, Math.round(R.result.hp[0]))} HP, ${esc(S.opp.name)} ${Math.max(0, Math.round(R.result.hp[1]))} HP${R.result.ko != null ? " · knockout" : ""}`;
  $("rHead").innerHTML = r.headline.map((h, i) => `<div class="it ${h.kind}" style="animation-delay:${i * 70}ms">${esc(h.text)} <span class="badge ${h.sure ? "sure" : "unsure"}">${h.sure ? "measured" : "few samples"}</span><small>${esc(h.evidence)}</small></div>`).join("") || `<div class="empty">Too little happened to say anything.</div>`;
  $("rVs").textContent = pv ? "change from the round before" : "first round: nothing to compare with yet";
  const P = (k, sub) => (pv ? (sub ? pv[k]?.[sub] : pv[k]) : null);
  const rows = [
    ["Health difference at the end", `${m.net_hp > 0 ? "+" : ""}${num(m.net_hp)}${arrow(m.net_hp, P("net_hp"))}`],
    ["Damage taken per minute", `${num(m.damage_taken_per_min)}${arrow(m.damage_taken_per_min, P("damage_taken_per_min"), true)}`],
    ["Clean hits taken", `${m.clean_hits_taken}${arrow(m.clean_hits_taken, P("clean_hits_taken"), true)}`],
    ["Attacks kept out by a defence", `${pct(m.defence_success)} <small>of ${m.attacks_faced} faced</small>${arrow((m.defence_success ?? 0) * 100, pv ? (P("defence_success") ?? 0) * 100 : null)}`],
    ["… of those he was free to answer", `${pct(m.defence_success_when_free)} <small>${m.attacks_while_committed} came while he was mid-action</small>${arrow((m.defence_success_when_free ?? 0) * 100, pv ? (P("defence_success_when_free") ?? 0) * 100 : null)}`],
    ["Next attack predicted", m.prediction.made ? `${pct(m.prediction.accuracy)} <small>${m.prediction.right} of ${m.prediction.made}</small>${arrow((m.prediction.accuracy ?? 0) * 100, pv && pv.prediction.made ? pv.prediction.accuracy * 100 : null)}` : `– <small>no pattern to predict from yet</small>`],
    ["Frames to tell an attack apart", `${num(m.read_frames, 1)}${arrow(m.read_frames, P("read_frames"), true, 1)}`],
    ["Error of his recovery estimates", m.recovery_error_frames ? `${num(m.recovery_error_frames.mean, 1)} frames <small>n=${m.recovery_error_frames.n}</small>${arrow(m.recovery_error_frames.mean, pv?.recovery_error_frames?.mean, true, 1)}` : "–"],
    ["Counters into his recovery", m.counters.tried ? `${m.counters.landed} of ${m.counters.tried} landed${arrow((m.counters.success ?? 0) * 100, pv && pv.counters.tried ? pv.counters.success * 100 : null)}` : "none tried"],
    ["His own strikes landing", `${pct(m.strike_accuracy)} <small>of ${m.strikes_thrown}</small>${arrow((m.strike_accuracy ?? 0) * 100, pv ? (pv.strike_accuracy ?? 0) * 100 : null)}`],
    ["Throws of a strike that never landed", `${m.repeated_ineffective}${arrow(m.repeated_ineffective, P("repeated_ineffective"), true)}`],
    ["Damage dealt per stamina spent", `${num(m.damage_per_stamina, 2)}${arrow(m.damage_per_stamina, P("damage_per_stamina"), false, 2)}`],
    ["Covered before an attack began", m.anticipation.covered ? `${m.anticipation.covered}× <small>an attack came ${m.anticipation.attack_came}×</small>` : "not yet"],
  ];
  $("rMetrics").innerHTML = table([["", ""], ["", "n"]], rows, "");
  $("rAttacks").innerHTML = table(
    [["Attack"], ["Seen", "n"], ["Read (frames)", "n"], ["To contact", "n"], ["Recovery", "n"], ["Cost", "n"]],
    r.attacks.map((a) => [`${esc(a.label)} ${a.familiar ? `<span class="badge sure">familiar</span>` : ""}`, `${a.seen} <small>/ ${a.seen_total}</small>`, num(a.read_frames, 0), est(a.startup), est(a.recovery), `${num(a.cost_hp)} HP`]),
    "He threw nothing in range.");
  $("rSeq").innerHTML = table([["After"], ["Then"], ["How often", "n"]], r.sequences.map((s) => [esc(s.after), esc(s.then), `${s.seen} of ${s.out_of} <small>${pct(s.probability)}</small>`]), "No sequence seen twice yet.");
  $("rDefence").innerHTML = table(
    [["Against"], ["Defence"], ["Kept out", "n"], ["Believed worth", "n"], [""]],
    r.defence.map((d) => [esc(d.against), esc(d.defence), `${d.kept_out} of ${d.tried}`, d.belief ? `${num(d.belief.worth, 2)} <small>n=${d.belief.trials}</small>` : "–", `<span class="badge ${d.status}">${d.status}</span>`]),
    "No attack was answered with a defence this round.") + (r.unanswered.length ? `<div class="sub" style="margin-top:8px">Not answered in time: ${r.unanswered.map((u) => `${esc(u.against)} ${u.times}×`).join(", ")}</div>` : "");
  $("rOpenings").innerHTML = table(
    [["After his"], ["Recovery window (frames)", "n"], ["Countered", "n"], ["Best"], [""]],
    r.openings.map((o) => [esc(o.after), est(o.window), o.tried ? `${num(o.landed)} of ${o.tried}` : "not tried", o.best_strike ? esc(o.best_strike) : "–", `<span class="badge ${o.status}">${o.status}</span>`]),
    "No recovery measured yet.");
  $("rFailed").innerHTML = table([["What"], ["Tried", "n"], ["Worked", "n"], ["Hit while doing it", "n"]], r.failed.map((f) => [esc(f.what), f.tried, f.landed, f.countered]), "Nothing failed three times or more.");
  $("rUncertain").innerHTML = r.uncertain.length ? r.uncertain.map((u) => `<div class="sub">· ${esc(u)}</div>`).join("") : `<div class="empty">Nothing stands out.</div>`;
}
function renderChanges(m) {
  const c = m.changes, out = [];
  c.acquired.forEach((a) => out.push(`<div class="it acquired"><span class="tag new">${esc(a.how.toUpperCase())}</span> <b>${esc(pretty(a.name))}</b> <small>${esc(a.kind)} · ${esc(pretty(a.why))}</small></div>`));
  c.counters_new.forEach((r) => out.push(`<div class="it">New counter: IF <b>${esc(pretty(r.trigger))}</b> (${r.when === "start" ? "as it starts" : "as he recovers"}) → ${r.response.map((x) => esc(pretty(x))).join(" › ")}<small>${esc(pretty(r.why))}</small></div>`));
  c.preferences.forEach((p) => out.push(`<div class="it">${p.after > p.before ? "Trusts" : "Trusts less"}: <b>${esc(p.strike)}</b> ${p.when === "open" ? "into an opening" : "as an opener"}<small>believed worth ${num(p.before, 2)} → ${num(p.after, 2)} after ${p.trials} trials</small></div>`));
  c.plan.forEach((p) => out.push(`<div class="it">Plan: ${esc(p.what)} ${num(p.before, 2)} → ${num(p.after, 2)}</div>`));
  if (c.sparring) out.push(`<div class="it">Imagined sparring: ${c.sparring.baseline >= 0 ? "+" : ""}${c.sparring.baseline} → ${c.sparring.best >= 0 ? "+" : ""}${c.sparring.best} net damage<small>${esc(c.sparring.note)}; a simulation of his belief, not a result</small></div>`);
  if (!c.acquired.length && !c.counters_new.length && !c.preferences.length) out.unshift(`<div class="it">Nothing new earned its place this time: the plan stays as it was.</div>`);
  $("rChanges").innerHTML = out.join("");
}
function renderFight() {
  const rounds = S.packets.filter((p) => p && p.kind !== "mind");
  $("rFightBox").hidden = false;
  const c = $("rChart"), g = c.getContext("2d"), W = c.width, H = c.height;
  g.clearRect(0, 0, W, H);
  const nets = rounds.map((p) => p.result.hp[0] - p.result.hp[1]);
  const mx = Math.max(40, ...nets.map(Math.abs));
  g.strokeStyle = "rgba(255,255,255,0.2)"; g.beginPath(); g.moveTo(0, H / 2); g.lineTo(W, H / 2); g.stroke();
  g.font = "15px Bahnschrift, sans-serif"; g.textAlign = "center";
  nets.forEach((v, i) => {
    const x = (i + 0.5) * (W / nets.length), bh = (v / mx) * (H / 2 - 26);
    g.fillStyle = v >= 0 ? MAHORAGA : S.opp.color; g.shadowColor = g.fillStyle; g.shadowBlur = 12;
    g.fillRect(x - 30, H / 2 - Math.max(bh, 0), 60, Math.abs(bh)); g.shadowBlur = 0;
    g.fillStyle = "#e4eef6"; g.fillText(`R${i + 1}  ${v >= 0 ? "+" : ""}${v.toFixed(0)}`, x, v >= 0 ? H / 2 - bh - 8 : H / 2 - bh + 20);
  });
  const wins = S.results.filter((r) => r === 0).length, losses = S.results.filter((r) => r === 1).length;
  const ms = rounds.map((p) => p.report.metrics);
  const row = (label, f) => [label, ...ms.map(f)];
  $("rFight").innerHTML = `<div class="result" style="margin:10px 0">Rounds: Mahoraga <b class="${wins > losses ? "win" : "loss"}">${wins}</b> — <b class="${losses > wins ? "win" : "loss"}">${losses}</b> ${esc(S.opp.name)}</div>` +
    table([[""], ...ms.map((_, i) => [`R${i + 1}`, "n"])], [
      row("Health difference", (m) => `${m.net_hp > 0 ? "+" : ""}${num(m.net_hp)}`),
      row("Damage taken / min", (m) => num(m.damage_taken_per_min)),
      row("Kept out by a defence", (m) => pct(m.defence_success)),
      row("… when free to answer", (m) => pct(m.defence_success_when_free)),
      row("Damage dealt", (m) => num(m.damage_dealt)),
      row("Next attack predicted", (m) => (m.prediction.made ? pct(m.prediction.accuracy) : "–")),
      row("Frames to tell apart", (m) => num(m.read_frames, 1)),
      row("His strikes landing", (m) => pct(m.strike_accuracy)),
    ], "") + `<div class="sub" style="margin-top:8px">One fight, one opponent, ${ms.length} rounds: read these as what happened here, not as proof. <code>python -m fightkit.arena.evaluate</code> repeats it over opponents and seeds.</div>`;
}
async function showReport(R, tok) {
  S.phase = "report";
  renderReport(R);
  const last = R.round >= R.n_rounds;
  $("rFightBox").hidden = true;
  $("rChanges").innerHTML = last ? `<div class="it">The fight is over: nothing left to prepare for.</div>` : `<div class="empty">Working it out…</div>`;
  $("next").disabled = true;
  $("next").textContent = last ? "REMATCH ▸" : "BEGIN NEXT ROUND ▸";
  $("rStage").textContent = ""; $("rProg").style.width = "0%";
  show("report");
  $("report").scrollTop = 0;
  if (last) {
    renderFight();
    $("rStage").textContent = "FIGHT OVER"; $("rProg").style.width = "100%";
    $("next").disabled = false;
    $("next").onclick = () => { teardown(); beginFight(); };
    return;
  }
  const upd = (st) => { $("rStage").textContent = stageText(st); $("rProg").style.width = `${stageProgress(st) * 100}%`; };
  try {
    const mindP = await packet(2 * R.round - 1, tok, upd);
    if (!mindP) return;
    renderChanges(mindP.mind);
    if (S.wheel) S.wheel.userData.target += Math.PI / 2;
    const nextP = await packet(2 * R.round, tok, upd);
    if (!nextP) return;
    // The next round is ready. It starts when the user says so, and not before.
    $("rStage").textContent = `ROUND ${R.round + 1} IS READY · TAKE YOUR TIME`; $("rProg").style.width = "100%";
    $("next").disabled = false;
    $("next").onclick = () => { if (tok !== App.token || $("next").disabled) return; $("next").disabled = true; playRound(nextP, tok); };
  } catch (e) {
    if (tok !== App.token) return;
    $("rStage").textContent = `STOPPED: ${e.message}`;
  }
}
$("replay").onclick = () => { // look at the round again; the report waits
  if (!S.round) return;
  S.phase = "replay"; show("fight"); seek(0); setPlaying(true);
  $("menuBtn").textContent = "◂ BACK TO THE REPORT";
};

// ====================================================================== navigation
// Leaving a fight: stop the clock, drop every pending timer and callback, tell the server to stop
// computing, free the bodies. Nothing of the fight survives.
function teardown() {
  App.token++; App.leaves++;
  clearTimers();
  S.playing = false; S.phase = "idle"; S.paused = false;
  if (S.fight) { fetch(`/api/arena/${S.fight}/stop`, { method: "POST", keepalive: true }).catch(() => {}); S.fight = null; }
  S.round = null; S.stream = null; S.packets = []; S.results = [];
  S.debug?.dispose(); S.debug = null;
  clearFx(); disposeBodies();
  $("banner").classList.remove("show"); $("counterFlash").classList.remove("on");
  $("loading").hidden = true; $("pause").hidden = true; $("confirm").hidden = true;
  $("menuBtn").textContent = "☰ MAIN MENU"; $("play").textContent = "▶";
}
let confirmDone = null;
function confirmLeave(text) {
  return new Promise((res) => { $("cText").textContent = text; $("confirm").hidden = false; confirmDone = res; $("cNo").focus(); });
}
function closeConfirm(yes) { $("confirm").hidden = true; const f = confirmDone; confirmDone = null; f?.(yes); }
$("cYes").onclick = () => closeConfirm(true);
$("cNo").onclick = () => closeConfirm(false);
async function toMenu(ask = true) {
  if (S.phase === "replay") { // from a replay the way back is the report
    S.playing = false; S.phase = "report"; $("menuBtn").textContent = "☰ MAIN MENU"; show("report"); return;
  }
  const live = S.fight && S.phase !== "idle";
  if (live && ask) {
    const was = S.playing;
    S.playing = false;
    const over = S.round && S.round.round >= S.round.n_rounds && S.phase === "report";
    const yes = over || (await confirmLeave(S.phase === "report" ? "The fight is not finished. Leaving discards it, with everything Mahoraga has learned in it." : "The round in progress will be discarded, with everything Mahoraga has learned in this fight."));
    if (!yes) { if (was && S.phase === "fighting" && $("pause").hidden) setPlaying(true); return; }
  }
  teardown();
  show("menu");
}
function pause() {
  if (S.lab || App.screen !== "fight") return;
  S.paused = true; S.playing = false; $("play").textContent = "▶"; $("pause").hidden = false; $("resume").focus();
}
function resume() {
  $("pause").hidden = true; S.paused = false;
  if (S.phase === "intro") { S.phase = "fighting"; }
  if (S.phase === "fighting" || S.phase === "replay") setPlaying(true);
}
$("menuBtn").onclick = () => toMenu(true);
$("pauseBtn").onclick = pause;
$("resume").onclick = resume;
$("pMenu").onclick = async () => { $("pause").hidden = true; await toMenu(true); if (S.fight && App.screen === "fight") $("pause").hidden = false; };
$("restart").onclick = async () => {
  if (!(await confirmLeave("Restart from round 1? Everything Mahoraga has learned in this fight is discarded."))) return;
  teardown(); beginFight();
};
$("rMenu").onclick = () => toMenu(true);
$("toSelect").onclick = () => openSelect();
$("backMenu").onclick = () => show("menu");
$("toRules").onclick = () => { $("rules").hidden = !$("rules").hidden; };
$("go").onclick = beginFight;

async function openSelect() {
  show("select");
  $("selErr").hidden = true; $("go").disabled = !S.opp;
  if (S.fighters.length) return;
  try {
    const { fighters } = await api("/api/arena/fighters");
    S.fighters = fighters;
    const bar = (label, v) => `<span>${label}</span><span class="t"><i style="width:${Math.round(clamp01(v) * 100)}%"></i></span>`;
    $("cards").innerHTML = fighters.filter((f) => f.id !== "mahoraga").map((f) => `
      <button class="card" data-id="${f.id}" style="--c:${f.color}">
        <b>${esc(f.name)}</b><div class="st">${esc(f.style.toUpperCase())}</div>
        <div class="ab">${esc(f.about)}</div>
        <div class="tr">${bar("KICKS", f.traits.kicks)}${bar("RANGE", (f.traits.range - 0.8) / 0.5)}${bar("PRESSURE", f.traits.pressure)}${bar("COUNTERS", f.traits.counter)}${bar("LATERAL", f.traits.lateral / 0.4)}${bar("RISK", f.traits.risk)}</div>
      </button>`).join("");
    document.querySelectorAll(".card").forEach((el) => (el.onclick = () => {
      document.querySelectorAll(".card").forEach((x) => x.classList.toggle("on", x === el));
      S.opp = S.fighters.find((f) => f.id === el.dataset.id);
      $("go").disabled = false;
    }));
  } catch (e) { $("selErr").hidden = false; $("selErr").textContent = e.message; }
}
// closing the tab mid-fight also stops the computing
window.addEventListener("pagehide", () => { if (S.fight) navigator.sendBeacon?.(`/api/arena/${S.fight}/stop`); });

// ====================================================================== move lab and test hooks
// /arena?lab=jab,cross&fighter=kade&opponent=sombat plays a scripted sequence on a loop.
async function startLab() {
  for (const id of SCREENS) $(id).hidden = true;
  const q = new URLSearchParams({ fighter: QUERY.get("fighter") || "mahoraga", moves: LAB, opponent: QUERY.get("opponent") || "kade", level: QUERY.get("level") || "1" });
  if (QUERY.get("distance")) q.set("distance", QUERY.get("distance"));
  const p = await api(`/api/arena/lab?${q}`);
  S.lab = true;
  S.opp = p.fighters[1];
  await setRound(p);
  $("transport").hidden = false;
  if (QUERY.get("solo")) { const o = S.bodies[1]; [o.mesh, ...o.extras.map((e) => e.root)].forEach((m) => (m.visible = false)); o.ghosts.length = 0; S.trails[1].dispose(); S.solo = true; }
  S.playing = true; $("play").textContent = "❚❚";
}
// /arena?preview=kade&seed=1 plays round 1 of a matchup on a loop, HUD and all, with no learning step.
async function startPreview() {
  for (const id of SCREENS) $(id).hidden = true;
  $("loading").hidden = false; $("loadTxt").textContent = "SIMULATING ROUND 1…";
  const p = await api(`/api/arena/preview?opponent=${encodeURIComponent(PREVIEW)}&seed=${+(QUERY.get("seed") || 1)}`);
  $("loading").hidden = true;
  S.lab = true;
  S.opp = p.fighters[1];
  S.nRounds = p.n_rounds;
  S.packets = [p];
  await setRound(p);
  show("fight"); $("topbar").hidden = true;
  S.playing = true; $("play").textContent = "❚❚";
}
window.__arena = {
  ready: () => !!(S.round && S.bodies.length),
  seekPause(f) { seek(f); S.playing = false; },
  play(on = true) { S.playing = on; },
  info: () => ({ frame: S.frame, n: S.round?.n_frames, labels: S.round?.labels, error: S.round?.rig?.error_cm, hits: (S.round?.hits || []).map((h) => [h.t, h.attacker, h.tech, h.outcome]), gl: { ...renderer.info.memory, programs: renderer.info.programs?.length, calls: renderer.info.render.calls, triangles: renderer.info.render.triangles, fx: fx.length } }),
  // what the application is doing: used to check the round flow and that leaving leaves nothing behind
  state: () => ({ screen: App.screen, phase: S.phase, token: App.token, loops: App.loops, timers: App.timers.size, leaves: App.leaves, playing: S.playing, fight: S.fight, round: S.round?.round ?? null, frame: Math.floor(S.frame), bodies: S.bodies.length, nextDisabled: $("next").disabled }),
  // fixed camera for captures: position and target in metres; pass nothing to release it
  cam(pos, target) {
    manualCam = !!pos;
    if (!pos) return;
    camera.position.set(...pos); camera.lookAt(new THREE.Vector3(...target));
  },
  // camera relative to a fighter's pelvis: azimuth (deg, 0 = from his front), elevation, distance
  camOn(k, az, el, dist, height = 1.0) {
    const b = S.bodies[k], p = b.bone("pelvis", new THREE.Vector3());
    const f = b.direction("pelvis", [1, 0, 0], new THREE.Vector3());
    const yaw = Math.atan2(f.z, f.x) + (az * Math.PI) / 180, e = (el * Math.PI) / 180;
    manualCam = true;
    camera.position.set(p.x + Math.cos(yaw) * Math.cos(e) * dist, height + Math.sin(e) * dist, p.z + Math.sin(yaw) * Math.cos(e) * dist);
    camera.lookAt(new THREE.Vector3(p.x, height, p.z));
    return { pos: camera.position.toArray(), target: [p.x, height, p.z] };
  },
  hud(on) { for (const id of ["hud", "mind", "transport", "topbar"]) $(id).style.visibility = on ? "" : "hidden"; setViewShift(on ? SIDE() / 2 : 0); },
  debug: toggleDebug,
  // jump to the last second of the round (to test what happens when the clock runs out)
  nearEnd() { if (S.round) seek(S.round.n_frames - 20); },
  // replay the loaded round as if it were the next one (exercises the round switch)
  reround: (level) => setRound({ ...S.round, round: (S.round.round || 1) + 1, plan: { ...S.round.plan, knowledge: Math.min(1, (level - 1) / 3) } }).then(() => true),
};

// ====================================================================== start
(async () => {
  try {
    if (LAB) return await startLab();
    if (PREVIEW) return await startPreview();
    show("menu");
  } catch (e) { $("err").hidden = false; $("err").textContent = e.message; }
})();
