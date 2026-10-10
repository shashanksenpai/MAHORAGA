import * as THREE from "three";
import { OrbitControls } from "/static/vendor/OrbitControls.js";

// ------------------------------------------------------------------ state
const $ = (id) => document.getElementById(id);
const S = { R: null, caps: [], fi: 0, frame: 0, playing: false, speed: 1, tab: "moves", src: "synthetic", last: 0 };
const PART_COL = {
  a: { torso: 0x2f6fb0, head: 0xd7b49c, l_arm: 0xc0392b, r_arm: 0xa93226, l_leg: 0x1f4e79, r_leg: 0x1b4468 },
  b: { torso: 0xd9772b, head: 0xd7b49c, l_arm: 0x2c3e50, r_arm: 0x34495e, l_leg: 0x7a4a1c, r_leg: 0x6b4119 },
};
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const fmt = (x, d = 1) => (x == null || Number.isNaN(x) ? "n/a" : Number(x).toFixed(d));
const sec = (f) => (f / (S.R?.fps || 30)).toFixed(1) + " s";

// ------------------------------------------------------------------ three.js stage
const canvas = $("view");
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(42, 1.6, 0.1, 100);
camera.position.set(3.2, 1.9, 4.6);
const controls = new OrbitControls(camera, canvas);
controls.target.set(0, 1, 0);
controls.enableDamping = true;
scene.add(new THREE.HemisphereLight(0xffffff, 0x8899aa, 1.1));
const sun = new THREE.DirectionalLight(0xffffff, 1.4);
sun.position.set(3, 6, 4);
scene.add(sun);
const grid = new THREE.GridHelper(14, 28, 0x8a94a6, 0xb7bfcc);
grid.material.transparent = true;
grid.material.opacity = 0.45;
scene.add(grid);
let rigs = [];

function resize() {
  const w = $("stage").clientWidth, h = $("stage").clientHeight;
  renderer.setSize(w, h, false);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  drawTimeline();
}
new ResizeObserver(resize).observe($("stage"));

function decode(g) {
  const bin = atob(g.b64);
  const u8 = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
  const i16 = new Int16Array(u8.buffer);
  const f = new Float32Array(i16.length);
  for (let i = 0; i < i16.length; i++) f[i] = i16[i] / 1000;
  return { data: f, T: g.shape[0], C: g.shape[1] };
}

function buildRigs(R) {
  rigs.forEach((r) => scene.remove(r.group));
  rigs = [];
  S.caps = R.fighters.map((f) => decode(f.geometry));
  R.fighters.forEach((f, k) => {
    const cap = S.caps[k];
    const group = new THREE.Group();
    const pal = PART_COL[k === 0 ? "a" : "b"];
    const parts = [];
    for (let c = 0; c < cap.C; c++) {
      const o = c * 8;
      const r0 = Math.max(cap.data[o + 6], 0.005), r1 = Math.max(cap.data[o + 7], 0.005);
      const mat = new THREE.MeshStandardMaterial({ color: pal[R.capsule_parts[c][1]] ?? 0x888888, roughness: 0.75 });
      const cyl = new THREE.Mesh(new THREE.CylinderGeometry(r1, r0, 1, 14, 1), mat);
      const s0 = new THREE.Mesh(new THREE.SphereGeometry(1, 14, 10), mat);
      const s1 = new THREE.Mesh(new THREE.SphereGeometry(1, 14, 10), mat);
      s0.scale.setScalar(r0);
      s1.scale.setScalar(r1);
      group.add(cyl, s0, s1);
      parts.push({ cyl, s0, s1 });
    }
    scene.add(group);
    rigs.push({ group, parts });
  });
}

const UP = new THREE.Vector3(0, 1, 0), p0v = new THREE.Vector3(), p1v = new THREE.Vector3(), dv = new THREE.Vector3();
function pose(frame) {
  const f = Math.max(0, Math.min(S.R.n_frames - 1, Math.round(frame)));
  const mid = new THREE.Vector3();
  rigs.forEach((rig, k) => {
    const cap = S.caps[k];
    const base = f * cap.C * 8;
    rig.parts.forEach((p, c) => {
      const o = base + c * 8;
      p0v.set(cap.data[o], cap.data[o + 1], cap.data[o + 2]);
      p1v.set(cap.data[o + 3], cap.data[o + 4], cap.data[o + 5]);
      dv.subVectors(p1v, p0v);
      const len = dv.length();
      p.s0.position.copy(p0v);
      p.s1.position.copy(p1v);
      if (len < 1e-4) { p.cyl.visible = false; return; }
      p.cyl.visible = true;
      p.cyl.position.copy(p0v).addScaledVector(dv, 0.5);
      p.cyl.scale.set(1, len, 1);
      p.cyl.quaternion.setFromUnitVectors(UP, dv.multiplyScalar(1 / len));
    });
    mid.x += cap.data[base] / rigs.length;
    mid.z += cap.data[base + 2] / rigs.length;
  });
  controls.target.lerp(new THREE.Vector3(mid.x, 1.0, mid.z), 0.15);
}

function frameCamera() {
  // look at the fighters from the side: perpendicular to the line between them
  const c = S.caps.map((cap) => [cap.data[0], cap.data[2]]);
  const mid = [c.reduce((a, p) => a + p[0], 0) / c.length, c.reduce((a, p) => a + p[1], 0) / c.length];
  let n = [0, 1];
  if (c.length > 1) { const d = [c[1][0] - c[0][0], c[1][1] - c[0][1]], L = Math.hypot(d[0], d[1]) || 1; n = [-d[1] / L, d[0] / L]; }
  camera.position.set(mid[0] + n[0] * 5.2, 1.7, mid[1] + n[1] * 5.2);
  controls.target.set(mid[0], 1.0, mid[1]);
}

// ------------------------------------------------------------------ timeline
const tl = $("timeline");
const hue = (name) => { let h = 0; for (const ch of name) h = (h * 31 + ch.charCodeAt(0)) % 360; return h; };
function drawTimeline() {
  const R = S.R;
  const w = tl.clientWidth, dpr = window.devicePixelRatio || 1;
  tl.width = w * dpr; tl.height = 64 * dpr;
  const ctx = tl.getContext("2d");
  ctx.scale(dpr, dpr);
  const cs = getComputedStyle(document.documentElement);
  ctx.clearRect(0, 0, w, 64);
  if (!R) return;
  const rows = R.fighters.length, rh = 64 / rows;
  R.fighters.forEach((f, k) => {
    (f.moves || []).forEach((m) => {
      if (m.name === "idle") return;
      const x0 = (m.start / R.n_frames) * w, x1 = ((m.end + 1) / R.n_frames) * w;
      ctx.fillStyle = `hsl(${hue(m.name)} 55% 55%)`;
      ctx.fillRect(x0, k * rh + 4, Math.max(x1 - x0, 2), rh - 8);
      if (m.novel) { ctx.strokeStyle = cs.getPropertyValue("--bad") || "red"; ctx.lineWidth = 2; ctx.strokeRect(x0, k * rh + 3, Math.max(x1 - x0, 2), rh - 6); }
    });
  });
  ctx.fillStyle = cs.getPropertyValue("--ink") || "#000";
  ctx.fillRect((S.frame / R.n_frames) * w - 1, 0, 2, 64);
}
tl.addEventListener("click", (e) => {
  if (!S.R) return;
  seek(Math.round(((e.clientX - tl.getBoundingClientRect().left) / tl.clientWidth) * S.R.n_frames));
});

// ------------------------------------------------------------------ playback
function seek(f) {
  S.frame = Math.max(0, Math.min(S.R.n_frames - 1, f));
  $("scrub").value = Math.round(S.frame);
  update();
}
function update() {
  if (!S.R) return;
  pose(S.frame);
  $("clock").textContent = `${sec(S.frame)} / ${sec(S.R.n_frames)}`;
  if (S.R.health) {
    const i = Math.min(Math.floor(S.frame / S.R.health_step), S.R.health[0].length - 1);
    [0, 1].forEach((k) => { const v = S.R.health[k][i]; $(`hp${k}`).style.width = v + "%"; $(`hp${k}`).style.background = v < 30 ? "var(--bad)" : "var(--good)"; });
  }
  drawTimeline();
  renderPanel(true);
  renderLabels();
}
function renderLabels() {
  const R = S.R;
  $("labels").innerHTML = R.fighters.map((f, k) => {
    const m = (f.moves || []).find((m) => S.frame >= m.start && S.frame <= m.end);
    const act = R.ai_actions && k === 0 ? [...R.ai_actions].reverse().find((a) => a.t <= S.frame) : null;
    const nm = m ? (m.display || m.provisional || m.name) : act ? act.action : "";
    return `<div class="${k ? "lb" : "la"}">${esc(f.name)} <small>${esc(nm)}</small></div>`;
  }).join("");
}
$("play").onclick = () => { S.playing = !S.playing; $("play").textContent = S.playing ? "Pause" : "Play"; S.last = performance.now(); };
$("scrub").oninput = (e) => seek(+e.target.value);
$("speed").onchange = (e) => (S.speed = +e.target.value);
window.addEventListener("keydown", (e) => {
  if (!S.R || /INPUT|SELECT|TEXTAREA/.test(document.activeElement.tagName)) return;
  if (e.code === "Space") { e.preventDefault(); $("play").click(); }
  if (e.code === "ArrowRight") seek(S.frame + 1);
  if (e.code === "ArrowLeft") seek(S.frame - 1);
});
function loop(now) {
  if (S.playing && S.R) {
    S.frame += ((now - S.last) / 1000) * S.R.fps * S.speed;
    if (S.frame >= S.R.n_frames - 1) { S.frame = 0; }
    $("scrub").value = Math.round(S.frame);
    update();
  }
  S.last = now;
  controls.update();
  renderer.render(scene, camera);
  requestAnimationFrame(loop);
}
requestAnimationFrame(loop);

// ------------------------------------------------------------------ panels
function cur(list, key = "start", end = "end") {
  return list.findIndex((m) => S.frame >= m[key] && S.frame <= m[end]);
}
let panelKey = "";
function renderPanel(fromTick = false) {
  const R = S.R;
  if (!R) return;
  const f = R.fighters[S.fi];
  const t = S.tab;
  // panels that depend on time re-render on their own cadence; the rest only on change
  const key = [t, S.fi, R.id, t === "moves" ? cur(f.moves || []) : t === "forecast" ? forecastIdx(f) : t === "counters" ? counterIdx(f) : ""].join("|");
  if (fromTick && key === panelKey) return;
  panelKey = key;
  const html = { moves, forecast, habits, weak, counters, plan, cards }[t];
  $("panel").innerHTML = f.moves || R.source !== "sim" ? html(f, R) : simPanel(R);
  if (t === "moves") bindMoves();
}
function simPanel(R) {
  const w = R.winner;
  return `<h3>Result</h3><p>${w == null ? "Draw" : esc(R.fighters[w].name) + " wins"}; final health ${R.final_health.map((x) => fmt(x, 0)).join(" vs ")}.</p>
  <h3>AI actions</h3><table><tr><th>Time</th><th>Action</th></tr>${R.ai_actions.map((a) => `<tr class="clickable ${a.t <= S.frame ? "" : "muted"}" data-f="${a.t}"><td>${sec(a.t)}</td><td>${esc(a.action)}</td></tr>`).join("")}</table>`;
}
function moves(f) {
  const ci = cur(f.moves);
  const rows = f.moves.filter((m) => m.name !== "idle").map((m) => {
    const prov = m.provisional
      ? `<input class="rn" data-p="${esc(m.provisional)}" placeholder="${esc(m.display || m.provisional)}" aria-label="Rename ${esc(m.provisional)}"> <button class="rb" data-p="${esc(m.provisional)}">Save</button>`
      : "";
    const nov = m.novel ? `<span class="badge" title="Mahalanobis ${m.novelty_score}; closest known: ${esc(m.closest_known)}">novel?</span> ` : "";
    return `<tr class="clickable ${f.moves[ci] === m ? "cur" : ""}" data-f="${m.start}"><td>${sec(m.start)}</td><td>${esc(m.display || m.provisional || m.name)} ${nov}${prov}</td><td>${fmt(m.confidence * 100, 0)}%</td></tr>`;
  }).join("");
  return `<table><tr><th>Time</th><th>Move</th><th>Conf.</th></tr>${rows}</table>
  <p class="muted">${f.moves.filter((m) => m.novel).length} moves flagged as unlike any known technique (red outline on the timeline). Flags that cluster get a provisional name you can replace.</p>
  ${f.frame_accuracy_vs_truth != null ? `<p class="muted">Frame accuracy against the generator's ground truth: ${fmt(f.frame_accuracy_vs_truth * 100, 1)}%.</p>` : ""}`;
}
function bindMoves() {
  document.querySelectorAll("#panel button.rb").forEach((b) => b.addEventListener("click", async () => {
    const inp = document.querySelector(`input.rn[data-p="${b.dataset.p}"]`);
    if (!inp.value.trim()) return;
    const r = await fetch("/api/rename", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ provisional: b.dataset.p, name: inp.value.trim() }) });
    if (!r.ok) return showErr(await r.text());
    S.R.fighters.forEach((f) => f.moves.forEach((m) => { if (m.provisional === b.dataset.p) m.display = inp.value.trim(); }));
    panelKey = ""; renderPanel(); renderLabels();
  }));
}
function forecastIdx(f) {
  let k = -1;
  (f.forecast || []).forEach((x, i) => { if (x.t <= S.frame) k = i; });
  return k;
}
function forecast(f) {
  const k = forecastIdx(f);
  if (k < 0) return `<p class="muted">No forecast yet: it starts once the first action has been seen.</p>`;
  const x = f.forecast[k];
  const next = f.forecast[k + 1];
  const started = next && S.frame >= next.t + 1;
  const mv = f.moves.find((m) => m.name === x.actual && m.start >= x.t - 2 && m.start <= S.frame);
  const rows = x.top.map((o) => `<div class="row ${mv && o.name === x.actual ? "hit" : ""}"><span>${esc(o.name)}</span><div class="b"><i style="width:${o.p * 100}%"></i></div><span>${fmt(o.p * 100, 0)}%</span></div>`).join("");
  return `<h3>Next move after ${sec(x.t)} (${k} actions seen)</h3><div class="bars">${rows}</div>
  <p class="muted">Expected gap before it: about ${fmt(x.gap_frames, 0)} frames. ${mv ? `It was <b>${esc(x.actual)}</b>.` : started ? "" : "Not thrown yet."}</p>
  <p class="muted">Online mixture over style prototypes, updated after every action of this fighter.</p>`;
}
function habits(f) {
  const p = f.habits?.patterns || [];
  if (!p.length) return `<p class="muted">No pattern reached the support and probability thresholds (${f.tokens_observed} actions seen).</p>`;
  return `<h3>${f.tokens_observed} actions observed</h3><table><tr><th>Pattern</th><th>Lift</th></tr>${p.map((x) => `<tr><td>${esc(x.text)}</td><td>${fmt(x.lift, 1)}x</td></tr>`).join("")}</table>
  <p class="muted">Lift: how much likelier than the fighter's overall rate for that move.</p>`;
}
function weak(f) {
  const w = f.weaknesses?.weaknesses || [];
  const all = f.weaknesses?.all_checked || [];
  const body = w.length
    ? w.map((x) => `<h3>${esc(x.name.replaceAll("_", " "))} <span class="muted">(${fmt(x.confidence * 100, 0)}%)</span></h3><ul>${(x.evidence || []).slice(0, 4).map((e) => `<li class="clickable" data-f="${e.start_frame}">${sec(e.start_frame)}: ${esc(e.note)}</li>`).join("")}</ul>`).join("")
    : `<p class="muted">Nothing reached 50% confidence in this clip. One clip is a small sample; the detectors pool evidence over fights.</p>`;
  return body + `<h3>All checks</h3><table>${all.map((x) => `<tr><td>${esc(x.name.replaceAll("_", " "))}</td><td>${fmt(x.confidence * 100, 0)}%</td></tr>`).join("")}</table>`;
}
function counterIdx(f) {
  let k = -1;
  (f.counters || []).forEach((c, i) => { if (c.frame <= S.frame) k = i; });
  return k;
}
function counters(f, R) {
  const other = R.fighters.length > 1 ? R.fighters[1 - S.fi].name : "a hypothetical opponent";
  const list = f.counters || [];
  if (!list.length) return `<p class="muted">No attacks to counter in this clip.</p>`;
  const k = Math.max(counterIdx(f), 0);
  const c = list[k];
  const row = (x) => `<tr><td>${esc(x.counter)}</td><td>${fmt(x.expected_net_damage, 1)}</td><td>${x.start_after_opponent_onset_frames[0]} to ${x.start_after_opponent_onset_frames[1]} frames</td></tr>`;
  return `<h3>${esc(f.name)} throws <b>${esc(c.opponent_technique)}</b> at ${sec(c.frame)} from ${fmt(c.distance_m, 2)} m</h3>
  <p class="muted">What ${esc(other)} could have used (simulated expected net damage, start window relative to the attack's onset; negative means before it lands):</p>
  <table><tr><th>Counter</th><th>EV</th><th>Start window</th></tr>${c.counters.map(row).join("")}</table>
  <h3>All attacks</h3><table>${list.map((x, i) => `<tr class="clickable ${i === k ? "cur" : ""}" data-f="${x.frame}"><td>${sec(x.frame)}</td><td>${esc(x.opponent_technique)}</td><td>${esc(x.counters[0]?.counter ?? "")}</td></tr>`).join("")}</table>`;
}
function plan(f) {
  const p = f.game_plan;
  if (!p) return `<p class="muted">Not enough actions observed.</p>`;
  const ex = (p.exploits || []).map((e) => `<tr><td>${esc(e.trigger)}</td><td>${(e.counters || []).slice(0, 2).map((c) => `${esc(c.counter)} (${c.start_after_opponent_onset_frames.join(" to ")})`).join(", ")}</td></tr>`).join("");
  const rg = (p.ranges_to_hold || []).map((r) => `<tr><td>${esc(r.range)} (${fmt(r.distance_m, 2)} m)</td><td>${esc(r.best_counter)}, EV ${fmt(r.expected_net_damage, 1)}</td></tr>`).join("");
  const av = (p.techniques_to_avoid || []).map((a) => `<tr><td>${esc(a.technique)}</td><td>${esc(a.why)} (EV ${fmt(a.expected_net_damage, 1)})</td></tr>`).join("");
  return `<h3>Top exploits</h3><table>${ex || "<tr><td class='muted'>none yet</td></tr>"}</table>
  <h3>Ranges to hold</h3><table>${rg || "<tr><td class='muted'>none</td></tr>"}</table>
  <h3>Techniques to avoid</h3><table>${av || "<tr><td class='muted'>none</td></tr>"}</table>`;
}
function cards(f, R) {
  const c = f.card, sp = c.speed, ag = c.agility, pw = c.power;
  const cell = (v, l, u = "") => `<div><b>${v}${u}</b><span>${l}</span></div>`;
  const rec = Object.entries(c.recovery || {}).map(([k, v]) => cell(fmt(v.mean_frames, 1), `${k} recovery (frames, n=${v.n})`)).join("");
  const bias = R.source === "video" ? `<p class="muted">From video these are biased high: pose noise inflates peak speeds (Phase 6 report).</p>` : "";
  return `<div class="kv">
    ${cell(fmt(sp.peak_wrist_speed), "peak wrist speed", " m/s")}${cell(fmt(sp.mean_wrist_speed), "mean wrist speed (moving)", " m/s")}
    ${cell(fmt(sp.peak_ankle_speed), "peak ankle speed", " m/s")}${cell(fmt(ag.direction_changes_per_min, 0), "direction changes / min")}
    ${cell(fmt(ag.steps_per_s, 2), "steps per second")}${cell(fmt(pw.mean, 0), "relative power index, mean")}
    ${cell(fmt(pw.p90, 0), "relative power index, p90")}${cell(fmt((c.guard_open_fraction ?? 0) * 100, 1), "guard open", "%")}
    ${cell(c.reaction ? fmt(c.reaction.median_frames, 0) : "n/a", "reaction (frames)")}${rec}</div>
  <p class="muted">Power index is relative (100 = a median jab), not newtons. Speeds assume a ${R.assumed_height_m ?? 1.75} m fighter.</p>${bias}`;
}

// ------------------------------------------------------------------ loading
function showErr(msg) {
  let m = msg;
  try { m = JSON.parse(msg).detail ?? msg; } catch { /* plain text */ }
  $("err").hidden = false; $("err").textContent = m;
}
function busy(on, text = "working") { $("busy").hidden = !on; $("busytext").textContent = text; }
function show(R) {
  $("err").hidden = true;
  S.R = R; S.fi = 0; S.frame = 0; S.playing = false; $("play").textContent = "Play"; panelKey = "";
  buildRigs(R);
  frameCamera();
  $("scrub").max = R.n_frames - 1;
  $("export").hidden = false; $("export").href = `/api/export/${R.id}`;
  $("notes").innerHTML = (R.notes || []).map((n) => `<p>${esc(n)}</p>`).join("");
  $("fsel").innerHTML = R.fighters.map((f, k) => `<button data-k="${k}" class="${k ? "fb" : ""} ${k === 0 ? "on" : ""}">${esc(f.name)}</button>`).join("");
  document.querySelectorAll("#fsel button").forEach((b) => (b.onclick = () => { S.fi = +b.dataset.k; document.querySelectorAll("#fsel button").forEach((x) => x.classList.toggle("on", x === b)); panelKey = ""; renderPanel(); }));
  const sim = R.source === "sim";
  $("health").hidden = !sim;
  if (sim) { $("hn0").textContent = R.fighters[0].name; $("hn1").textContent = R.fighters[1].name; }
  const tabs = $("tabs"); tabs.hidden = sim; if (sim) S.tab = "moves";
  seek(0);
  renderPanel();
  resize();
}
async function post(url, body, raw = false) {
  const r = await fetch(url, { method: "POST", headers: raw ? {} : { "Content-Type": "application/json" }, body: raw ? body : JSON.stringify(body) });
  if (!r.ok) throw new Error(await r.text());
  return r.json();
}
async function run(fn, text) {
  busy(true, text);
  try { show(await fn()); } catch (e) { showErr(e.message); } finally { busy(false); }
}
$("form-synthetic").onsubmit = (e) => {
  e.preventDefault();
  const fd = new FormData(e.target);
  run(() => post("/api/synthetic", { seed: +fd.get("seed"), style_a: fd.get("style_a") || null, style_b: fd.get("style_b") || null, frames: +fd.get("frames") }), "simulating and analyzing");
};
$("form-sim").onsubmit = (e) => {
  e.preventDefault();
  const fd = new FormData(e.target);
  run(() => post("/api/sim", { style: fd.get("style"), d: +fd.get("d"), seed: +fd.get("seed"), frames: 900 }), "running the fight");
};
$("form-sim").elements.d.oninput = (e) => ($("dval").textContent = (+e.target.value).toFixed(2));
$("form-bvh").onsubmit = (e) => {
  e.preventDefault();
  const file = new FormData(e.target).get("file");
  if (!file || !file.size) return showErr("choose a .bvh file");
  run(async () => post(`/api/bvh?name=${encodeURIComponent(file.name)}`, await file.text(), true), "importing and analyzing");
};
$("form-video").onsubmit = async (e) => {
  e.preventDefault();
  const fd = new FormData(e.target);
  const file = fd.get("file");
  if (!file || !file.size) return showErr("choose a video file");
  busy(true, "uploading");
  try {
    const { job } = await post(`/api/video?name=${encodeURIComponent(file.name)}&height=${fd.get("height")}`, file, true);
    for (;;) {
      await new Promise((r) => setTimeout(r, 1000));
      const j = await (await fetch(`/api/job/${job}`)).json();
      busy(true, `pose detection ${Math.round(j.progress * 100)}%`);
      if (j.state === "error") throw new Error(j.error);
      if (j.state === "done") { show(await (await fetch(`/api/result/${j.result}`)).json()); break; }
    }
  } catch (err) { showErr(err.message); } finally { busy(false); }
};
$("sources").addEventListener("click", (e) => {
  const b = e.target.closest("button[data-src]");
  if (!b) return;
  S.src = b.dataset.src;
  document.querySelectorAll("#sources button").forEach((x) => x.classList.toggle("on", x === b));
  ["synthetic", "video", "bvh", "sim"].forEach((k) => ($(`form-${k}`).hidden = k !== S.src));
});
$("tabs").addEventListener("click", (e) => {
  const b = e.target.closest("button[data-tab]");
  if (!b) return;
  S.tab = b.dataset.tab;
  document.querySelectorAll("#tabs button").forEach((x) => x.classList.toggle("on", x === b));
  panelKey = ""; renderPanel();
});
$("panel").addEventListener("click", (e) => {
  if (e.target.closest("input,button")) return;
  const el = e.target.closest("[data-f]");
  if (el) seek(+el.dataset.f);
});

(async () => {
  try {
    const st = await (await fetch("/api/status")).json();
    const missing = Object.entries(st).filter(([, v]) => !v).map(([k]) => k);
    if (missing.length) showErr(`Missing: ${missing.join(", ")}. See the README setup section.`);
    const { styles } = await (await fetch("/api/styles")).json();
    const opts = styles.map((s) => `<option value="${s}">${s.replaceAll("_", " ")}</option>`).join("");
    ["style_a", "style_b"].forEach((n) => $("form-synthetic").elements[n].insertAdjacentHTML("beforeend", opts));
    $("form-sim").elements.style.innerHTML = opts;
  } catch { /* the status call already explains what is missing */ }
})();
