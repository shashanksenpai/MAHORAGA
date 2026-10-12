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

// ====================================================================== fight state
const S = {
  fighters: [], fight: null, opp: null, nRounds: 4, packets: [], round: null,
  frame: 0, playing: false, speed: 1, cinematic: true, camAngle: 0.6, results: [], hitIdx: 0, ctrIdx: 0,
  stream: null, bodies: [], bodyIds: [], trails: [], wheel: null, awaitingEnd: false,
  slow: 0, rate: 1, time: 0, debug: null, lab: false, punch: 0,
};

async function ensureBodies(fighters) {
  const ids = fighters.map((f) => f.id);
  if (ids.join() === S.bodyIds.join() && S.bodies.length) return;
  S.bodies.forEach((b) => b.dispose()); S.trails.forEach((t) => t.dispose());
  if (S.wheel) scene.remove(S.wheel);
  const topo = await loadTopology();
  const data = await Promise.all(ids.map(loadBody));
  S.bodies = fighters.map((f, k) => new Fighter(scene, topo, data[k], { color: f.color }));
  S.bodies.forEach((b, k) => b.material.uniforms.uRivalColor.value.copy(S.bodies[1 - k].color));
  S.trails = fighters.map((f) => new Trails(f.color));
  S.bodyIds = ids;
  S.wheel = null;
  if (ids[0] === "mahoraga") { S.wheel = makeWheel(new THREE.Color(fighters[0].color)); scene.add(S.wheel); }
}

function decodeJoints(g) {
  const bin = atob(g.b64);
  const u8 = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
  return new Int16Array(u8.buffer);
}

// ====================================================================== mind panel
function bar(v) { return `<div class="bar"><i style="width:${Math.round(clamp01(v) * 100)}%"></i></div>`; }
function renderMind(p) {
  const plan = p.plan, mind = p.mind;
  const sk = plan.skill;
  $("mSkill").innerHTML = `<div class="skill">
    <div><b>${sk.level}</b><span>LEVEL</span></div><div><b>${sk.react_frames}f</b><span>REACTION</span></div>
    <div><b>${Math.round(sk.defence_cap * 100)}%</b><span>DEFENCE</span></div><div><b>${sk.tempo.toFixed(2)}</b><span>TEMPO</span></div></div>`;
  if (!mind) {
    $("mInsights").innerHTML = `<div class="empty">First contact. No data on ${esc(S.opp.name)} yet: observing.</div>`;
    $("mCounters").innerHTML = `<div class="empty">None. Fighting on instinct: ${plan.known.map(pretty).join(", ")}.</div>`;
    $("mMoves").innerHTML = `<div class="empty">Basic kit only.</div>`;
    $("mEvo").textContent = "no sparring yet";
    $("mEyes").textContent = "recognizer ready (41 techniques)";
    drawEvo(null);
    return;
  }
  $("mInsights").innerHTML = mind.insights.map((x) => `<div class="it ${x.kind}">${esc(x.text)}${bar(x.score)}</div>`).join("") || `<div class="empty">nothing clear yet</div>`;
  const ctr = plan.spec.counters;
  $("mCounters").innerHTML = ctr.length
    ? ctr.map((c, i) => `<div class="it" data-trig="${esc(c.trigger)}" id="ctr${i}">IF <b>${esc(pretty(c.trigger))}</b> (${c.when}) → ${c.response.map((r) => esc(pretty(r))).join(" › ")}<small>${esc(c.why)}</small></div>`).join("")
    : `<div class="empty">no rule earned its place in sparring</div>`;
  const ev = mind.evolution;
  $("mEvo").textContent = `net dmg vs believed opponent: ${ev.baseline >= 0 ? "+" : ""}${ev.baseline} → ${ev.best >= 0 ? "+" : ""}${ev.best} (${ev.history.length} generations)`;
  drawEvo(ev.history);
  const learned = S.packets.filter((q) => q.kind === "mind").flatMap((q) => q.mind.new_moves);
  $("mMoves").innerHTML = learned.length
    ? learned.map((m) => `<div class="it opening"><span class="tag new">${m.how.toUpperCase()}</span> <b>${esc(pretty(m.name))}</b><small>${esc(m.why)}</small></div>`).join("")
    : `<div class="empty">nothing new yet</div>`;
  $("mEyes").textContent = `recognizer frame accuracy on his moves: ${(mind.eyes_accuracy * 100).toFixed(1)}% · ${mind.moves_seen} moves read`;
}
function drawEvo(hist) {
  const c = $("evoChart"), w = c.clientWidth, h = 90, dpr = window.devicePixelRatio || 1;
  c.width = w * dpr; c.height = h * dpr;
  const g = c.getContext("2d"); g.scale(dpr, dpr); g.clearRect(0, 0, w, h);
  g.strokeStyle = "rgba(125,249,255,0.12)"; g.lineWidth = 1;
  for (let y = 0; y <= 4; y++) { g.beginPath(); g.moveTo(0, (y / 4) * (h - 1) + 0.5); g.lineTo(w, (y / 4) * (h - 1) + 0.5); g.stroke(); }
  if (!hist || !hist.length) return;
  const vals = hist.flatMap((x) => [x.best, x.mean]);
  const lo = Math.min(...vals, 0), hi = Math.max(...vals, 1);
  const X = (i) => 6 + (i / Math.max(hist.length - 1, 1)) * (w - 12), Y = (v) => h - 8 - ((v - lo) / (hi - lo || 1)) * (h - 16);
  g.strokeStyle = "rgba(255,255,255,0.2)"; g.setLineDash([3, 3]); g.beginPath(); g.moveTo(0, Y(0)); g.lineTo(w, Y(0)); g.stroke(); g.setLineDash([]);
  const line = (key, col, wd) => { g.strokeStyle = col; g.lineWidth = wd; g.beginPath(); hist.forEach((x, i) => (i ? g.lineTo(X(i), Y(x[key])) : g.moveTo(X(i), Y(x[key])))); g.stroke(); };
  line("mean", "rgba(125,249,255,0.35)", 1.5);
  g.shadowColor = "#7df9ff"; g.shadowBlur = 8; line("best", "#7df9ff", 2); g.shadowBlur = 0;
}

// ====================================================================== timeline
function drawTimeline() {
  const c = $("timeline"), w = c.clientWidth, h = 34, dpr = window.devicePixelRatio || 1;
  c.width = w * dpr; c.height = h * dpr;
  const g = c.getContext("2d"); g.scale(dpr, dpr); g.clearRect(0, 0, w, h);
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
  const lvl = p.plan?.skill.level ?? 1;
  S.bodies[0].material.uniforms.uAura.value = S.bodyIds[0] === "mahoraga" ? clamp01((lvl - 1) / 4) * 0.8 : 0;
  if (S.wheel) S.wheel.userData.target = S.wheel.userData.turn = ((p.round ?? 1) - 1) * (Math.PI / 4);
  document.documentElement.style.setProperty("--opp", p.fighters[1].color);
  S.frame = 0; S.hitIdx = 0; S.ctrIdx = 0; S.slow = 0;
  S.bodies.forEach((b) => b.resetTrail()); S.trails.forEach((t) => t.reset());
  if (p.kind === "lab") return;
  $("nameA").textContent = "MAHORAGA"; $("styleA").textContent = lvl > 1 ? "Adapting" : "Beginner";
  $("nameB").textContent = p.fighters[1].name.toUpperCase(); $("styleB").textContent = p.fighters[1].style;
  $("lvl").textContent = `LV ${lvl}`;
  $("roundTxt").textContent = `ROUND ${p.round} / ${p.n_rounds}`;
  renderPips();
  renderMind(p);
  S.awaitingEnd = true;
  $("hud").hidden = $("mind").hidden = $("transport").hidden = false;
  setViewShift(190);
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
  const sec = Math.max(0, (R.n_frames - S.frame) / R.fps);
  $("clock").textContent = `${Math.floor(sec / 60)}:${String(Math.floor(sec % 60)).padStart(2, "0")}`;
  const mv = (k) => { const m = currentMove(k); return m && !["idle", "guard"].includes(m) ? `▸ <b>${esc(pretty(m))}</b>` : ""; };
  $("moveA").innerHTML = mv(0); $("moveB").innerHTML = mv(1);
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
    const trig = tag.split(":")[1];
    $("counterFlash").innerHTML = `◈ COUNTER · read <b>${esc(pretty(trig))}</b>`;
    $("counterFlash").classList.add("on");
    setTimeout(() => $("counterFlash").classList.remove("on"), 1300);
    document.querySelectorAll(`#mCounters .it[data-trig="${CSS.escape(trig)}"]`).forEach((el) => { el.classList.add("fired"); setTimeout(() => el.classList.remove("fired"), 1100); });
    if (S.wheel) S.wheel.userData.target += Math.PI / 4;
  }
}

function banner(a, b = "", ms = 2200) {
  const el = $("banner");
  el.querySelector(".b1").textContent = a; el.querySelector(".b2").textContent = b;
  el.classList.remove("show"); void el.offsetWidth; el.classList.add("show");
  return sleep(ms);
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
    dispose() { lines.forEach((l) => { scene.remove(l); l.geometry.dispose(); }); },
  };
}
function toggleDebug() {
  if (S.debug) { S.debug.dispose(); S.debug = null; return; }
  S.debug = makeDebug();
  if (S.round) S.debug.reset(S.round);
}

// ====================================================================== camera
const camTarget = new THREE.Vector3(0, 1, 0);
const _pa = new THREE.Vector3(), _pb = new THREE.Vector3(), _v = new THREE.Vector3();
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
  const want = new THREE.Vector3(camTarget.x + Math.cos(ang) * r, 1.15 + 0.22 * Math.sin(S.camAngle * 0.7), camTarget.z + Math.sin(ang) * r);
  camera.position.lerp(want, Math.min(1, dt * 1.6));
  if (shake > 0) { camera.position.x += (Math.random() - 0.5) * shake; camera.position.y += (Math.random() - 0.5) * shake; shake *= 0.85; if (shake < 1e-4) shake = 0; }
  camera.lookAt(camTarget);
}
$("cam").onclick = () => {
  S.cinematic = !S.cinematic; controls.enabled = !S.cinematic;
  $("cam").textContent = S.cinematic ? "◎ CINEMATIC" : "◎ FREE CAMERA";
  if (!S.cinematic) controls.target.copy(camTarget);
};

// ====================================================================== main loop
const TIPS = [["l_hand", "l_fist"], ["r_hand", "r_fist"]];
const _tips = [0, 1, 2, 3].map(() => new THREE.Vector3());
const _f1 = new THREE.Vector3(), _f2 = new THREE.Vector3(), _hd = new THREE.Vector3(), _up = new THREE.Vector3();
function pose() {
  S.bodies.forEach((b, k) => b.pose(S.stream, k, S.frame));
  S.bodies.forEach((b, k) => {
    const other = S.bodies[1 - k];
    b.material.uniforms.uRivalPos.value.copy(other.bone("spine4", _v));
    if (S.solo) b.material.uniforms.uRivalColor.value.setScalar(0);
    b.extras.forEach((e) => { e.mat.uniforms.uRivalPos.value.copy(_v); e.mat.uniforms.uRivalColor.value.copy(other.color); });
    if (S.solo && k === 1) { stage.setFighter(k, new THREE.Color(0, 0, 0), _pa.set(0, 0, 99), _pa, _pa); return; }
    stage.setFighter(k, b.color, b.bone("pelvis", _pa), b.bone("l_toes", _f1), b.bone("r_toes", _f2));
  });
  if (S.wheel) {
    const b = S.bodies[0], w = S.wheel.userData;
    b.landmark("head", "head_top", _hd);
    b.direction("head", [0, 1, 0], _up);
    S.wheel.position.copy(_hd).addScaledVector(_up, 0.2);
    S.wheel.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), _up);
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
        else { S.frame = S.round.n_frames - 1; S.playing = false; if (S.awaitingEnd) { S.awaitingEnd = false; roundOver(); } }
      }
      events();
    }
    pose();
    S.bodies.forEach((b, k) => {
      b.tick(dt, S.time, S.playing, play);
      TIPS.forEach(([bone, pt], i) => b.landmark(bone, pt, _tips[i]));
      b.bone("l_toes", _tips[2]); b.bone("r_toes", _tips[3]);
      S.trails[k].update(_tips, [0.035, 0.035, 0.04, 0.04], { fps: 1 / Math.max(dt, 1e-3), play }, S.playing);
    });
    if (S.wheel) { const w = S.wheel.userData; w.turn += (w.target - w.turn) * Math.min(1, dt * 4); }
    S.debug?.update(S.frame);
    hud();
    drawTimeline();
  }
  stepFx(dt);
  updateCamera(dt);
  if (!S.cinematic && !manualCam) controls.update();
  composer.render();
  requestAnimationFrame(loop);
}
requestAnimationFrame(loop);

$("play").onclick = () => { if (!S.round) return; S.playing = !S.playing; $("play").textContent = S.playing ? "❚❚" : "▶"; };
$("speed").onchange = (e) => (S.speed = +e.target.value);
window.addEventListener("keydown", (e) => {
  if (!S.round || /INPUT|SELECT/.test(document.activeElement.tagName)) return;
  if (e.code === "Space") { e.preventDefault(); $("play").click(); }
  if (e.code === "ArrowRight") seek(S.frame + 1);
  if (e.code === "ArrowLeft") seek(S.frame - 1);
  if (e.code === "KeyK") toggleDebug();
});

// ====================================================================== server flow
async function api(url, body) {
  const r = await fetch(url, body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : {});
  if (!r.ok) { let m = await r.text(); try { m = JSON.parse(m).detail ?? m; } catch { /* plain */ } throw new Error(m); }
  return r.json();
}
async function packet(i, onWait) {
  for (;;) {
    const st = await api(`/api/arena/${S.fight}/status`);
    if (st.error) throw new Error(st.error);
    if (st.available > i) break;
    onWait?.(st.stage);
    await sleep(700);
  }
  const p = await api(`/api/arena/${S.fight}/packet/${i}`);
  S.packets[i] = p;
  return p;
}
function stageText(st) {
  if (!st) return "";
  return {
    fighting: `SIMULATING ROUND ${st.round}…`,
    watching: "WATCHING THE REPLAY THROUGH HIS EYES (RECOGNIZER)…",
    calibrating: "CALIBRATING HIS PICTURE OF THE OPPONENT…",
    sparring: `SPARRING IN HIS MIND · GENERATION ${st.gen ?? 0}/${st.gens ?? "?"}${st.best != null ? ` · BEST NET ${st.best >= 0 ? "+" : ""}${st.best}` : ""}`,
    ready: "READY",
  }[st.stage] || st.stage.toUpperCase();
}
function stageProgress(st) {
  if (!st) return 0;
  if (st.stage === "watching") return 0.12;
  if (st.stage === "calibrating") return 0.22;
  if (st.stage === "sparring") return 0.25 + 0.6 * ((st.gen || 0) / (st.gens || 8));
  if (st.stage === "fighting") return 0.9;
  return 1;
}

async function beginFight() {
  $("err").hidden = true;
  $("go").disabled = true;
  try {
    S.nRounds = +$("nRounds").value;
    const { fight } = await api("/api/arena/start", { opponent: S.opp.id, rounds: S.nRounds, seed: +$("seed").value });
    S.fight = fight; S.packets = []; S.results = [];
    $("loading").hidden = false; $("loadTxt").textContent = "SIMULATING ROUND 1…";
    const p = await packet(0, (st) => ($("loadTxt").textContent = stageText(st)));
    $("loading").hidden = true;
    $("start").hidden = true;
    await playRound(p);
  } catch (e) {
    $("loading").hidden = true; $("start").hidden = false;
    $("err").hidden = false; $("err").textContent = e.message;
    $("go").disabled = false;
  }
}
async function playRound(p) {
  await setRound(p);
  S.playing = false;
  await banner(`ROUND ${p.round}`, p.round === 1 ? "MAHORAGA HAS NEVER SEEN THIS STYLE" : `MAHORAGA · LEVEL ${p.plan.skill.level}`, 1900);
  await banner("FIGHT", "", 900);
  S.playing = true; $("play").textContent = "❚❚";
}
async function roundOver() {
  const R = S.round, w = R.result.winner;
  S.results[R.round - 1] = w;
  renderPips();
  const ko = R.result.ko != null;
  const title = w === 0 ? (ko ? "K.O. · MAHORAGA" : "MAHORAGA WINS") : w === 1 ? (ko ? `K.O. · ${S.opp.name.split(" ")[0].toUpperCase()}` : "ROUND LOST") : "DRAW";
  await banner(title, `${Math.max(0, Math.round(R.result.hp[0]))} — ${Math.max(0, Math.round(R.result.hp[1]))}`, 2300);
  if (R.round >= R.n_rounds) return summary();
  await adaptScreen(R.round);
}
async function adaptScreen(k) {
  const R = S.round, w = R.result.winner;
  $("adapt").hidden = false;
  $("next").disabled = true;
  $("aResult").innerHTML = `ROUND ${k}: <b class="${w === 0 ? "win" : "loss"}">${w === 0 ? "WON" : w === 1 ? "LOST" : "DRAW"}</b> · ${Math.max(0, Math.round(R.result.hp[0]))} vs ${Math.max(0, Math.round(R.result.hp[1]))}`;
  $("aInsights").innerHTML = ""; $("aPlan").innerHTML = "";
  const upd = (st) => { $("aStage").textContent = stageText(st); $("aProg").style.width = `${stageProgress(st) * 100}%`; };
  const mindP = await packet(2 * k - 1, upd);
  const m = mindP.mind;
  $("aInsights").innerHTML = m.insights.map((x, i) => `<div class="it ${x.kind}" style="animation-delay:${i * 90}ms">${esc(x.text)}${bar(x.score)}</div>`).join("");
  const after = m.after, plan = [];
  m.new_moves.forEach((n) => plan.push(`<div class="it opening"><span class="tag new">${n.how.toUpperCase()}</span> <b>${esc(pretty(n.name))}</b><small>${esc(n.why)}</small></div>`));
  after.counters.forEach((c) => plan.push(`<div class="it">IF <b>${esc(pretty(c.trigger))}</b> (${c.when}) → ${c.response.map((r) => esc(pretty(r))).join(" › ")}<small>${esc(c.why)}</small></div>`));
  plan.push(`<div class="it">Range ${after.range[0]} m · aggression ${after.aggression} · reaction ${m.skill.react_frames} frames · defence up to ${Math.round(m.skill.defence_cap * 100)}%<small>imagined sparring: ${m.evolution.baseline >= 0 ? "+" : ""}${m.evolution.baseline} → ${m.evolution.best >= 0 ? "+" : ""}${m.evolution.best} net damage vs his believed opponent</small></div>`);
  $("aPlan").innerHTML = plan.map((h, i) => h.replace('class="it', `style="animation-delay:${(i + 3) * 120}ms" class="it`)).join("");
  if (S.wheel) S.wheel.userData.target += Math.PI / 2;
  const nextP = await packet(2 * k, upd);
  upd({ stage: "ready" });
  $("aStage").textContent = "ADAPTATION COMPLETE";
  $("next").disabled = false;
  await new Promise((res) => {
    let n = 12;
    const tick = setInterval(() => { n--; $("next").textContent = `NEXT ROUND ▸ (${n})`; if (n <= 0) { clearInterval(tick); res(); } }, 1000);
    $("next").onclick = () => { clearInterval(tick); res(); };
  });
  $("next").textContent = "NEXT ROUND ▸";
  $("adapt").hidden = true;
  await playRound(nextP);
}
function summary() {
  $("summary").hidden = false;
  const rounds = S.packets.filter((p) => p && p.kind !== "mind");
  const wins = S.results.filter((r) => r === 0).length, losses = S.results.filter((r) => r === 1).length;
  $("sResult").innerHTML = `MAHORAGA <b class="${wins > losses ? "win" : "loss"}">${wins}</b> — <b class="${losses > wins ? "win" : "loss"}">${losses}</b> ${esc(S.opp.name.toUpperCase())}`;
  const c = $("sChart"), g = c.getContext("2d"), W = c.width, H = c.height;
  g.clearRect(0, 0, W, H);
  const nets = rounds.map((p) => p.result.hp[0] - p.result.hp[1]);
  const m = Math.max(40, ...nets.map(Math.abs));
  g.strokeStyle = "rgba(255,255,255,0.2)"; g.beginPath(); g.moveTo(0, H / 2); g.lineTo(W, H / 2); g.stroke();
  g.font = "12px Bahnschrift, sans-serif"; g.textAlign = "center";
  nets.forEach((v, i) => {
    const x = (i + 0.5) * (W / nets.length), bh = (v / m) * (H / 2 - 22);
    g.fillStyle = v >= 0 ? MAHORAGA : S.opp.color; g.shadowColor = g.fillStyle; g.shadowBlur = 12;
    g.fillRect(x - 26, H / 2 - Math.max(bh, 0), 52, Math.abs(bh)); g.shadowBlur = 0;
    g.fillStyle = "#d9e7f2"; g.fillText(`R${i + 1}  ${v >= 0 ? "+" : ""}${v.toFixed(0)}`, x, v >= 0 ? H / 2 - bh - 6 : H / 2 - bh + 16);
  });
  const minds = S.packets.filter((p) => p && p.kind === "mind").map((p) => p.mind);
  const learned = minds.flatMap((m) => m.new_moves);
  $("sNotes").innerHTML = [
    `<div class="it">Health difference at the end of each round (Mahoraga minus opponent): he starts as a beginner and adapts between rounds.</div>`,
    `<div class="it">Reached level ${rounds.at(-1).plan.skill.level}; reaction ${rounds.at(-1).plan.skill.react_frames} frames; ${rounds.at(-1).plan.spec.counters.length} counter rules in the final round.</div>`,
    ...learned.map((n) => `<div class="it opening"><span class="tag new">${n.how.toUpperCase()}</span> <b>${esc(pretty(n.name))}</b><small>${esc(n.why)}</small></div>`),
  ].join("");
}
$("again").onclick = () => { $("summary").hidden = true; $("start").hidden = false; $("go").disabled = !S.opp; $("hud").hidden = $("mind").hidden = $("transport").hidden = true; setViewShift(0); };
$("replay").onclick = () => { $("summary").hidden = true; seek(0); S.playing = true; };
$("go").onclick = beginFight;

// ====================================================================== move lab and test hooks
// /arena?lab=jab,cross&fighter=kade&opponent=sombat plays a scripted sequence on a loop.
async function startLab() {
  $("start").hidden = true;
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
// /arena?preview=kade&seed=1 plays round 1 of a matchup on a loop, HUD and all, with no learning.
async function startPreview() {
  $("start").hidden = true;
  $("loading").hidden = false; $("loadTxt").textContent = "SIMULATING ROUND 1…";
  const p = await api(`/api/arena/preview?opponent=${encodeURIComponent(PREVIEW)}&seed=${+(QUERY.get("seed") || 1)}`);
  $("loading").hidden = true;
  S.lab = true;
  S.opp = p.fighters[1];
  S.nRounds = p.n_rounds;
  await setRound(p);
  S.awaitingEnd = false;
  S.playing = true; $("play").textContent = "❚❚";
}
window.__arena = {
  ready: () => !!(S.round && S.bodies.length),
  seekPause(f) { seek(f); S.playing = false; },
  play(on = true) { S.playing = on; },
  info: () => ({ frame: S.frame, n: S.round?.n_frames, labels: S.round?.labels, error: S.round?.rig?.error_cm, hits: (S.round?.hits || []).map((h) => [h.t, h.attacker, h.tech, h.outcome]), gl: { ...renderer.info.memory, programs: renderer.info.programs?.length, calls: renderer.info.render.calls, triangles: renderer.info.render.triangles, fx: fx.length } }),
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
  hud(show) { for (const id of ["hud", "mind", "transport"]) $(id).style.visibility = show ? "" : "hidden"; setViewShift(show ? 190 : 0); },
  debug: toggleDebug,
  // replay the loaded round as if it were the next one at a given level (exercises the round switch)
  reround: (level) => setRound({ ...S.round, round: (S.round.round || 1) + 1, plan: { ...S.round.plan, skill: { ...S.round.plan.skill, level } } }).then(() => true),
};

// ====================================================================== start screen
(async () => {
  try {
    if (LAB) return await startLab();
    if (PREVIEW) return await startPreview();
    const { fighters } = await api("/api/arena/fighters");
    S.fighters = fighters;
    $("cards").innerHTML = fighters.filter((f) => f.id !== "mahoraga").map((f) => `
      <div class="card" data-id="${f.id}" style="--c:${f.color}">
        <b>${esc(f.name)}</b><div class="st">${esc(f.style.toUpperCase())}</div>
        <div class="mv">${f.moves.map(pretty).join(" · ")}</div>
      </div>`).join("");
    document.querySelectorAll(".card").forEach((el) => (el.onclick = () => {
      document.querySelectorAll(".card").forEach((x) => x.classList.toggle("on", x === el));
      S.opp = S.fighters.find((f) => f.id === el.dataset.id);
      $("go").disabled = false;
    }));
  } catch (e) { $("err").hidden = false; $("err").textContent = e.message; }
})();
