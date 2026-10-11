import * as THREE from "three";
import { OrbitControls } from "/static/vendor/OrbitControls.js";
import { EffectComposer } from "/static/vendor/jsm/postprocessing/EffectComposer.js";
import { RenderPass } from "/static/vendor/jsm/postprocessing/RenderPass.js";
import { UnrealBloomPass } from "/static/vendor/jsm/postprocessing/UnrealBloomPass.js";
import { OutputPass } from "/static/vendor/jsm/postprocessing/OutputPass.js";

// ====================================================================== helpers
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const pretty = (s) => String(s ?? "").replaceAll("_", " ");
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const CYAN = new THREE.Color(0x7df9ff);
// 24-joint skeleton (SMPL order)
const J = { pelvis: 0, l_hip: 1, r_hip: 2, spine1: 3, l_knee: 4, r_knee: 5, spine2: 6, l_ankle: 7, r_ankle: 8, spine3: 9, l_foot: 10, r_foot: 11, neck: 12, l_collar: 13, r_collar: 14, head: 15, l_shoulder: 16, r_shoulder: 17, l_elbow: 18, r_elbow: 19, l_wrist: 20, r_wrist: 21, l_hand: 22, r_hand: 23 };
const PARENTS = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21];

// ====================================================================== renderer and scene
const canvas = $("gl");
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: "high-performance" });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 1.75));
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.05;
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x03050a);
scene.fog = new THREE.FogExp2(0x03050a, 0.055);
const camera = new THREE.PerspectiveCamera(38, 1, 0.05, 80);
camera.position.set(0, 1.7, 6);
const controls = new OrbitControls(camera, canvas);
controls.enableDamping = true;
controls.enabled = false;
controls.target.set(0, 1, 0);
controls.maxPolarAngle = Math.PI * 0.49;

scene.add(new THREE.HemisphereLight(0x9fc6ff, 0x05070c, 0.55));
const key = new THREE.DirectionalLight(0xd8ecff, 1.4);
key.position.set(3, 7, 4);
scene.add(key);
const rimA = new THREE.PointLight(0x7df9ff, 14, 9, 1.6);
const rimB = new THREE.PointLight(0xff5a36, 14, 9, 1.6);
scene.add(rimA, rimB);

const composer = new EffectComposer(renderer);
composer.addPass(new RenderPass(scene, camera));
const bloom = new UnrealBloomPass(new THREE.Vector2(256, 256), 0.62, 0.5, 0.3);
composer.addPass(bloom);
composer.addPass(new OutputPass());

function resize() {
  const w = window.innerWidth, h = window.innerHeight;
  renderer.setSize(w, h, false);
  composer.setSize(w, h);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
}
window.addEventListener("resize", resize);
resize();

// ---------------------------------------------------------------------- arena floor
const floorMat = new THREE.ShaderMaterial({
  uniforms: { uTime: { value: 0 }, uA: { value: CYAN.clone() }, uB: { value: new THREE.Color(0xff5a36) } },
  vertexShader: `varying vec3 vPos; void main(){ vPos=(modelMatrix*vec4(position,1.)).xyz; gl_Position=projectionMatrix*viewMatrix*vec4(vPos,1.); }`,
  fragmentShader: `
    uniform float uTime; uniform vec3 uA; uniform vec3 uB; varying vec3 vPos;
    float grid(vec2 p, float s){ vec2 q=p/s; vec2 g=abs(fract(q-0.5)-0.5)/fwidth(q); return 1.0-min(min(g.x,g.y),1.0); }
    void main(){
      vec2 p=vPos.xz; float r=length(p);
      float fade=1.0-smoothstep(2.5,9.0,r);
      vec3 col=vec3(0.010,0.016,0.028)*(1.0-0.5*smoothstep(0.0,9.0,r));
      col+=vec3(0.22,0.75,0.95)*(grid(p,1.0)*0.20+grid(p,0.25)*0.05)*fade;
      float ring=smoothstep(0.035,0.0,abs(r-4.2)); col+=vec3(0.45,0.95,1.0)*ring*1.1;
      col+=vec3(0.35,0.55,1.0)*smoothstep(0.012,0.0,abs(r-4.36))*0.7;
      float ang=atan(p.y,p.x); float ticks=step(0.985,cos(ang*48.0))*smoothstep(0.12,0.0,abs(r-4.55));
      col+=vec3(0.4,0.9,1.0)*ticks*0.6;
      float pulse=smoothstep(0.10,0.0,abs(r-mod(uTime*1.1,9.0)))*0.14*fade; col+=vec3(0.3,0.85,1.0)*pulse;
      float cen=smoothstep(0.5,0.0,r)*0.06; col+=vec3(0.4,0.9,1.0)*cen;
      gl_FragColor=vec4(col,1.0);
    }`,
});
const floor = new THREE.Mesh(new THREE.CircleGeometry(12, 160), floorMat);
floor.rotation.x = -Math.PI / 2;
scene.add(floor);
// pylons around the ring
for (let k = 0; k < 8; k++) {
  const a = (k / 8) * Math.PI * 2 + Math.PI / 8;
  const p = new THREE.Mesh(new THREE.CylinderGeometry(0.025, 0.025, 1.1, 8), new THREE.MeshBasicMaterial({ color: 0x7df9ff }));
  p.position.set(Math.cos(a) * 4.9, 0.55, Math.sin(a) * 4.9);
  scene.add(p);
}
// drifting particles
const dustN = 500;
const dustGeo = new THREE.BufferGeometry();
const dustPos = new Float32Array(dustN * 3);
for (let i = 0; i < dustN; i++) {
  const r = 1.5 + Math.random() * 9, a = Math.random() * Math.PI * 2;
  dustPos.set([Math.cos(a) * r, Math.random() * 6, Math.sin(a) * r], i * 3);
}
dustGeo.setAttribute("position", new THREE.BufferAttribute(dustPos, 3));
const dust = new THREE.Points(dustGeo, new THREE.PointsMaterial({ color: 0x7df9ff, size: 0.025, transparent: true, opacity: 0.55, blending: THREE.AdditiveBlending, depthWrite: false }));
scene.add(dust);

// soft contact shadow texture
const shadowTex = (() => {
  const c = document.createElement("canvas"); c.width = c.height = 64;
  const g = c.getContext("2d"); const gr = g.createRadialGradient(32, 32, 0, 32, 32, 32);
  gr.addColorStop(0, "rgba(0,0,0,0.75)"); gr.addColorStop(1, "rgba(0,0,0,0)");
  g.fillStyle = gr; g.fillRect(0, 0, 64, 64);
  return new THREE.CanvasTexture(c);
})();

// ====================================================================== mannequin
function rimMaterial(rim, base = 0x0b111d) {
  const m = new THREE.MeshStandardMaterial({ color: base, metalness: 0.55, roughness: 0.36 });
  m.onBeforeCompile = (sh) => {
    sh.uniforms.rimColor = { value: new THREE.Color(rim) };
    sh.fragmentShader = "uniform vec3 rimColor;\n" + sh.fragmentShader.replace(
      "#include <opaque_fragment>",
      `float rimF = 1.0 - abs(dot(normal, normalize(vViewPosition)));
       outgoingLight += rimColor * pow(rimF, 3.0) * 0.85;
       #include <opaque_fragment>`);
  };
  return m;
}

function taperedCapsule(r0, r1, len, seg = 14) {
  const pts = [];
  for (let i = 0; i <= 6; i++) { const t = -Math.PI / 2 + (i / 6) * (Math.PI / 2); pts.push(new THREE.Vector2(Math.max(r0 * Math.cos(t), 1e-4), r0 * Math.sin(t))); }
  for (let i = 0; i <= 6; i++) { const t = (i / 6) * (Math.PI / 2); pts.push(new THREE.Vector2(Math.max(r1 * Math.cos(t), 1e-4), len + r1 * Math.sin(t))); }
  return new THREE.LatheGeometry(pts, seg);
}

const UP = new THREE.Vector3(0, 1, 0);
const _a = new THREE.Vector3(), _b = new THREE.Vector3(), _d = new THREE.Vector3(), _x = new THREE.Vector3(), _y = new THREE.Vector3(), _z = new THREE.Vector3();
const _m = new THREE.Matrix4(), _q = new THREE.Quaternion();
const jv = (J3, i, out) => out.set(J3[i * 3], J3[i * 3 + 1], J3[i * 3 + 2]);

class Mannequin {
  constructor(color, first, isMahoraga) {
    this.color = new THREE.Color(color);
    this.group = new THREE.Group();
    scene.add(this.group);
    const body = rimMaterial(this.color);
    const glove = new THREE.MeshStandardMaterial({ color: this.color.clone().multiplyScalar(0.35), emissive: this.color, emissiveIntensity: 0.35, metalness: 0.3, roughness: 0.4 });
    const glow = new THREE.MeshBasicMaterial({ color: this.color });
    const len = (a, b) => jv(first, a, _a).distanceTo(jv(first, b, _b));
    // limbs: [joint a, joint b, r0, r1]
    const L = [
      ["l_shoulder", "l_elbow", 0.056, 0.046], ["r_shoulder", "r_elbow", 0.056, 0.046],
      ["l_elbow", "l_wrist", 0.045, 0.036], ["r_elbow", "r_wrist", 0.045, 0.036],
      ["l_hip", "l_knee", 0.086, 0.062], ["r_hip", "r_knee", 0.086, 0.062],
      ["l_knee", "l_ankle", 0.06, 0.043], ["r_knee", "r_ankle", 0.06, 0.043],
      ["neck", "head", 0.048, 0.05],
    ];
    this.limbs = L.map(([a, b, r0, r1]) => {
      const mesh = new THREE.Mesh(taperedCapsule(r0, r1, len(J[a], J[b])), body);
      this.group.add(mesh);
      return { a: J[a], b: J[b], mesh };
    });
    const ell = (sx, sy, sz, mat = body) => { const m = new THREE.Mesh(new THREE.SphereGeometry(1, 24, 16), mat); m.scale.set(sx, sy, sz); this.group.add(m); return m; };
    this.chest = ell(0.19, 0.16, 0.115);
    this.abs = ell(0.145, 0.13, 0.1);
    this.hips = ell(0.165, 0.1, 0.115);
    this.head = ell(0.094, 0.118, 0.104);
    this.delts = [ell(0.066, 0.066, 0.066), ell(0.066, 0.066, 0.066)];
    this.fists = [ell(0.052, 0.05, 0.068, glove), ell(0.052, 0.05, 0.068, glove)];
    this.feet = [0, 1].map(() => { const m = new THREE.Mesh(new THREE.BoxGeometry(0.085, 0.055, 1), glove); this.group.add(m); return m; });
    this.visor = new THREE.Mesh(new THREE.BoxGeometry(0.15, 0.028, 0.03), glow);
    this.group.add(this.visor);
    this.balls = ["l_elbow", "r_elbow", "l_knee", "r_knee", "l_wrist", "r_wrist", "l_hip", "r_hip"].map((n) => {
      const m = new THREE.Mesh(new THREE.SphereGeometry(0.022, 10, 8), glow); this.group.add(m); return { i: J[n], m };
    });
    // diagram overlay: the skeleton as thin glowing lines
    const lg = new THREE.BufferGeometry();
    this.linePos = new Float32Array(23 * 6);
    lg.setAttribute("position", new THREE.BufferAttribute(this.linePos, 3));
    this.lines = new THREE.LineSegments(lg, new THREE.LineBasicMaterial({ color: this.color, transparent: true, opacity: 0.35, depthTest: false }));
    this.lines.renderOrder = 5;
    this.group.add(this.lines);
    this.shadow = new THREE.Mesh(new THREE.PlaneGeometry(1.1, 1.1), new THREE.MeshBasicMaterial({ map: shadowTex, transparent: true, depthWrite: false }));
    this.shadow.rotation.x = -Math.PI / 2;
    scene.add(this.shadow);
    // the wheel: Mahoraga turns it one notch every time he adapts
    if (isMahoraga) {
      const w = new THREE.Group();
      const ringM = new THREE.MeshBasicMaterial({ color: this.color });
      w.add(new THREE.Mesh(new THREE.TorusGeometry(0.17, 0.008, 8, 48), ringM));
      w.add(new THREE.Mesh(new THREE.TorusGeometry(0.05, 0.007, 8, 24), ringM));
      for (let k = 0; k < 8; k++) {
        const a = (k / 8) * Math.PI * 2;
        const sp = new THREE.Mesh(new THREE.CylinderGeometry(0.005, 0.005, 0.25, 6), ringM);
        sp.position.set(Math.cos(a) * 0.12, Math.sin(a) * 0.12, 0);
        sp.rotation.z = a - Math.PI / 2;
        w.add(sp);
        const knob = new THREE.Mesh(new THREE.SphereGeometry(0.014, 8, 6), ringM);
        knob.position.set(Math.cos(a) * 0.245, Math.sin(a) * 0.245, 0);
        w.add(knob);
      }
      w.rotation.x = Math.PI / 2;
      this.wheel = w;
      this.wheelTurn = 0;
      this.wheelTarget = 0;
      this.group.add(w);
    }
  }

  orient(mesh, a, b) {
    _d.subVectors(b, a).normalize();
    mesh.position.copy(a);
    mesh.quaternion.setFromUnitVectors(UP, _d);
  }

  basis(mesh, center, right, up) {
    _x.copy(right).normalize();
    _y.copy(up).addScaledVector(_x, -_x.dot(up)).normalize();
    _z.crossVectors(_x, _y);
    _m.makeBasis(_x, _y, _z);
    mesh.quaternion.setFromRotationMatrix(_m);
    mesh.position.copy(center);
  }

  update(P, dt) {
    const v = (i) => new THREE.Vector3(P[i * 3], P[i * 3 + 1], P[i * 3 + 2]);
    for (const l of this.limbs) this.orient(l.mesh, v(l.a), v(l.b));
    const pel = v(J.pelvis), s1 = v(J.spine1), s2 = v(J.spine2), s3 = v(J.spine3), neck = v(J.neck), head = v(J.head);
    const ls = v(J.l_shoulder), rs = v(J.r_shoulder), lh = v(J.l_hip), rh = v(J.r_hip);
    const shRight = rs.clone().sub(ls), hipRight = rh.clone().sub(lh);
    this.basis(this.chest, s3.clone().lerp(s2, 0.25).add(new THREE.Vector3(0, 0.02, 0)), shRight, neck.clone().sub(s2));
    this.basis(this.abs, s1.clone().lerp(s2, 0.55), shRight.clone().lerp(hipRight, 0.5), s2.clone().sub(s1));
    this.basis(this.hips, pel.clone().lerp(s1, 0.15), hipRight, s1.clone().sub(pel));
    const hUp = head.clone().sub(neck).normalize();
    const hc = head.clone().addScaledVector(hUp, 0.055);
    this.basis(this.head, hc, shRight, hUp);
    const fwd = new THREE.Vector3().crossVectors(hUp, shRight).normalize();
    this.basis(this.visor, hc.clone().addScaledVector(fwd, 0.088).addScaledVector(hUp, 0.012), shRight, hUp);
    this.delts[0].position.copy(ls); this.delts[1].position.copy(rs);
    [["l_wrist", "l_hand"], ["r_wrist", "r_hand"]].forEach(([w, h], k) => {
      const W = v(J[w]), H = v(J[h]);
      this.fists[k].position.copy(W.clone().lerp(H, 0.65));
      _d.subVectors(H, W).normalize();
      this.fists[k].quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), _d);
    });
    [["l_ankle", "l_foot"], ["r_ankle", "r_foot"]].forEach(([a, f], k) => {
      const A = v(J[a]), F = v(J[f]);
      const d = F.clone().sub(A); const L = d.length();
      const m = this.feet[k];
      m.scale.set(1, 1, L + 0.06);
      m.position.copy(A.clone().lerp(F, 0.45)).add(new THREE.Vector3(0, -0.025, 0));
      m.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), d.normalize());
    });
    for (const b of this.balls) b.m.position.copy(v(b.i));
    for (let c = 1; c < 24; c++) {
      const p = PARENTS[c];
      this.linePos.set([P[p * 3], P[p * 3 + 1], P[p * 3 + 2], P[c * 3], P[c * 3 + 1], P[c * 3 + 2]], (c - 1) * 6);
    }
    this.lines.geometry.attributes.position.needsUpdate = true;
    this.shadow.position.set(pel.x, 0.003, pel.z);
    if (this.wheel) {
      this.wheelTurn += (this.wheelTarget - this.wheelTurn) * Math.min(1, dt * 4);
      this.wheel.position.copy(hc).addScaledVector(hUp, 0.3);
      this.wheel.rotation.z = this.wheelTurn;
    }
  }

  turnWheel(n = 1) { if (this.wheel) this.wheelTarget += n * (Math.PI / 4); }

  dispose() {
    scene.remove(this.group, this.shadow);
    this.group.traverse((o) => { if (o.geometry) o.geometry.dispose(); });
  }
}

// ====================================================================== effects
const fx = [];
function spark(point, color, big) {
  const n = big ? 46 : 22;
  const g = new THREE.BufferGeometry();
  const pos = new Float32Array(n * 3), vel = [];
  for (let i = 0; i < n; i++) {
    pos.set(point, i * 3);
    const d = new THREE.Vector3(Math.random() - 0.5, Math.random() - 0.3, Math.random() - 0.5).normalize().multiplyScalar(1.5 + Math.random() * (big ? 3.5 : 2));
    vel.push(d);
  }
  g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  const m = new THREE.PointsMaterial({ color, size: big ? 0.05 : 0.035, transparent: true, blending: THREE.AdditiveBlending, depthWrite: false });
  const pts = new THREE.Points(g, m);
  scene.add(pts);
  const ring = new THREE.Mesh(new THREE.RingGeometry(0.05, 0.075, 40), new THREE.MeshBasicMaterial({ color, transparent: true, side: THREE.DoubleSide, blending: THREE.AdditiveBlending, depthWrite: false }));
  ring.position.fromArray(point);
  scene.add(ring);
  fx.push({ pts, vel, ring, life: 0, max: 0.55 });
}
function floatText(point, text, color) {
  const c = document.createElement("canvas"); c.width = 256; c.height = 96;
  const g = c.getContext("2d");
  g.font = "600 54px Bahnschrift, Segoe UI, sans-serif"; g.textAlign = "center"; g.textBaseline = "middle";
  g.shadowColor = color; g.shadowBlur = 18; g.fillStyle = "#fff"; g.fillText(text, 128, 48);
  const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: new THREE.CanvasTexture(c), transparent: true, depthTest: false }));
  s.scale.set(0.3, 0.113, 1);
  s.position.fromArray(point).add(new THREE.Vector3(0, 0.15, 0));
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
      e.ring.scale.setScalar(1 + u * 7);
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
// strike trails for fists and feet
class Trails {
  constructor(color) {
    this.color = new THREE.Color(color);
    this.tips = [J.l_hand, J.r_hand, J.l_foot, J.r_foot];
    this.hist = this.tips.map(() => []);
    this.lines = this.tips.map(() => {
      const g = new THREE.BufferGeometry();
      g.setAttribute("position", new THREE.BufferAttribute(new Float32Array(12 * 3), 3));
      g.setAttribute("color", new THREE.BufferAttribute(new Float32Array(12 * 3), 3));
      const l = new THREE.Line(g, new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, blending: THREE.AdditiveBlending, depthWrite: false }));
      scene.add(l);
      return l;
    });
  }
  update(P, speedScale) {
    this.tips.forEach((t, k) => {
      const h = this.hist[k];
      h.push([P[t * 3], P[t * 3 + 1], P[t * 3 + 2]]);
      if (h.length > 12) h.shift();
      const n = h.length;
      const sp = n > 1 ? Math.hypot(h[n - 1][0] - h[n - 2][0], h[n - 1][1] - h[n - 2][1], h[n - 1][2] - h[n - 2][2]) * 60 * speedScale : 0;
      const on = Math.min(1, Math.max(0, (sp - 3.0) / 3.0));
      const g = this.lines[k].geometry;
      const pa = g.attributes.position.array, ca = g.attributes.color.array;
      for (let i = 0; i < 12; i++) {
        const q = h[Math.max(0, n - 12 + i)] || h[n - 1];
        pa.set(q, i * 3);
        const a = (i / 11) ** 2 * on;
        ca.set([this.color.r * a, this.color.g * a, this.color.b * a], i * 3);
      }
      g.attributes.position.needsUpdate = true;
      g.attributes.color.needsUpdate = true;
    });
  }
  reset() { this.hist.forEach((h) => (h.length = 0)); }
  dispose() { this.lines.forEach((l) => { scene.remove(l); l.geometry.dispose(); }); }
}

// ====================================================================== fight state
const S = {
  fighters: [], fight: null, opp: null, nRounds: 4, packets: [], round: null, mind: null,
  frame: 0, playing: false, speed: 1, cinematic: true, camAngle: 0.6, results: [], hitIdx: 0, ctrIdx: 0,
  data: null, rigs: [], trails: [], awaitingEnd: false, lastHp: [100, 100],
};

function decode(g) {
  const bin = atob(g.b64);
  const u8 = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
  const i16 = new Int16Array(u8.buffer);
  const f = new Float32Array(i16.length);
  for (let i = 0; i < i16.length; i++) f[i] = i16[i] / 1000;
  return { f, T: g.shape[0] };
}
const tmpA = new Float32Array(72), tmpB = new Float32Array(72);
function poseAt(k, fr) {
  const { f, T } = S.data;
  const i0 = Math.max(0, Math.min(T - 1, Math.floor(fr))), i1 = Math.min(T - 1, i0 + 1), w = fr - Math.floor(fr);
  const out = k ? tmpB : tmpA;
  const o0 = (i0 * 2 + k) * 72, o1 = (i1 * 2 + k) * 72;
  for (let j = 0; j < 72; j++) out[j] = f[o0 + j] * (1 - w) + f[o1 + j] * w;
  return out;
}

// ====================================================================== mind panel
function bar(v) { return `<div class="bar"><i style="width:${Math.round(Math.max(0, Math.min(1, v)) * 100)}%"></i></div>`; }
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
  for (const hh of R.hits) {
    if (hh.outcome !== "hit") continue;
    g.fillStyle = hh.attacker === 0 ? "#7df9ff" : S.opp.color;
    const up = hh.attacker === 0;
    const len = 3 + hh.damage * 1.2;
    g.fillRect(X(hh.t) - 1, up ? h / 2 - len : h / 2, 2, len);
  }
  for (const [t] of R.counters_used) { g.fillStyle = "#3dffa8"; g.beginPath(); g.arc(X(t), 4, 2.5, 0, 7); g.fill(); }
  g.fillStyle = "#fff"; g.fillRect(X(S.frame) - 1, 0, 2, h);
}
$("track").addEventListener("click", (e) => {
  if (!S.round) return;
  const r = $("track").getBoundingClientRect();
  seek(((e.clientX - r.left) / r.width) * S.round.n_frames);
});

// ====================================================================== playback
function setRound(p) {
  S.round = p;
  S.data = decode(p.joints);
  S.rigs.forEach((r) => r.dispose()); S.trails.forEach((t) => t.dispose());
  const f0 = poseAt(0, 0).slice(), f1 = poseAt(1, 0).slice();
  S.rigs = [new Mannequin(0x7df9ff, f0, true), new Mannequin(S.opp.color, f1, false)];
  S.rigs[0].wheelTarget = S.rigs[0].wheelTurn = (p.round - 1) * (Math.PI / 4);
  S.trails = [new Trails(0x7df9ff), new Trails(S.opp.color)];
  rimB.color.set(S.opp.color);
  floorMat.uniforms.uB.value.set(S.opp.color);
  document.documentElement.style.setProperty("--opp", S.opp.color);
  $("nameA").textContent = "MAHORAGA"; $("styleA").textContent = p.plan.skill.level > 1 ? "Adapting" : "Beginner";
  $("nameB").textContent = p.fighters[1].name.toUpperCase(); $("styleB").textContent = p.fighters[1].style;
  $("lvl").textContent = `LV ${p.plan.skill.level}`;
  $("roundTxt").textContent = `ROUND ${p.round} / ${p.n_rounds}`;
  renderPips();
  renderMind(p);
  S.frame = 0; S.hitIdx = 0; S.ctrIdx = 0; S.awaitingEnd = true; S.lastHp = [100, 100];
  $("hud").hidden = $("mind").hidden = $("transport").hidden = false;
}
function renderPips() {
  $("pips").innerHTML = Array.from({ length: S.nRounds }, (_, i) => {
    const r = S.results[i];
    return `<span class="${r == null ? "" : r === 0 ? "a" : r === 1 ? "b" : ""}"></span>`;
  }).join("");
}
function seek(f) {
  S.frame = Math.max(0, Math.min(S.round.n_frames - 1, f));
  S.hitIdx = S.round.hits.findIndex((h) => h.t >= S.frame); if (S.hitIdx < 0) S.hitIdx = S.round.hits.length;
  S.ctrIdx = S.round.counters_used.findIndex((c) => c[0] >= S.frame); if (S.ctrIdx < 0) S.ctrIdx = S.round.counters_used.length;
  S.trails.forEach((t) => t.reset());
}
function currentMove(k) {
  const L = S.round.labels[k];
  for (let i = L.length - 1; i >= 0; i--) if (L[i][0] <= S.frame) return S.frame < L[i][0] + L[i][1] ? L[i][2] : null;
  return null;
}
function hud() {
  const R = S.round;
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
  while (S.hitIdx < R.hits.length && R.hits[S.hitIdx].t <= S.frame) {
    const h = R.hits[S.hitIdx++];
    const col = h.attacker === 0 ? 0x7df9ff : new THREE.Color(S.opp.color).getHex();
    if (h.outcome === "hit") {
      spark(h.point, col, h.damage >= 6);
      floatText(h.point, `-${Math.round(h.damage)}`, h.attacker === 0 ? "#7df9ff" : S.opp.color);
      shake = Math.max(shake, Math.min(0.06, 0.006 * h.damage));
    } else {
      spark(h.point, 0x9fb7d8, false);
      floatText(h.point, h.outcome.toUpperCase(), "#9fb7d8");
    }
  }
  while (S.ctrIdx < R.counters_used.length && R.counters_used[S.ctrIdx][0] <= S.frame) {
    const [, tag] = R.counters_used[S.ctrIdx++];
    const trig = tag.split(":")[1];
    $("counterFlash").innerHTML = `◈ COUNTER · read <b>${esc(pretty(trig))}</b>`;
    $("counterFlash").classList.add("on");
    setTimeout(() => $("counterFlash").classList.remove("on"), 1300);
    document.querySelectorAll(`#mCounters .it[data-trig="${CSS.escape(trig)}"]`).forEach((el) => { el.classList.add("fired"); setTimeout(() => el.classList.remove("fired"), 1100); });
    S.rigs[0]?.turnWheel(1);
  }
}

function banner(a, b = "", ms = 2200) {
  const el = $("banner");
  el.querySelector(".b1").textContent = a; el.querySelector(".b2").textContent = b;
  el.classList.remove("show"); void el.offsetWidth; el.classList.add("show");
  return sleep(ms);
}

// ====================================================================== camera
const camTarget = new THREE.Vector3(0, 1, 0);
function updateCamera(dt) {
  if (!S.data) return;
  const a = poseAt(0, S.frame), b = poseAt(1, S.frame);
  const pa = new THREE.Vector3(a[0], 0, a[2]), pb = new THREE.Vector3(b[0], 0, b[2]);
  const mid = pa.clone().add(pb).multiplyScalar(0.5); mid.y = 1.0;
  camTarget.lerp(mid, Math.min(1, dt * 2.5));
  rimA.position.set(pa.x, 2.4, pa.z); rimB.position.set(pb.x, 2.4, pb.z);
  if (!S.cinematic) { controls.target.copy(camTarget); return; }
  const sep = pa.distanceTo(pb);
  const line = pb.clone().sub(pa); const side = Math.atan2(line.z, line.x) + Math.PI / 2;
  S.camAngle += dt * 0.06;
  const ang = side + 0.55 * Math.sin(S.camAngle);
  const r = 3.4 + sep * 0.9;
  const want = new THREE.Vector3(camTarget.x + Math.cos(ang) * r, 1.45 + 0.25 * Math.sin(S.camAngle * 0.7), camTarget.z + Math.sin(ang) * r);
  camera.position.lerp(want, Math.min(1, dt * 1.2));
  if (shake > 0) { camera.position.x += (Math.random() - 0.5) * shake; camera.position.y += (Math.random() - 0.5) * shake; shake *= 0.85; }
  camera.lookAt(camTarget);
}
$("cam").onclick = () => {
  S.cinematic = !S.cinematic; controls.enabled = !S.cinematic;
  $("cam").textContent = S.cinematic ? "◎ CINEMATIC" : "◎ FREE CAMERA";
  if (!S.cinematic) controls.target.copy(camTarget);
};

// ====================================================================== main loop
let last = performance.now();
function loop(now) {
  const dt = Math.min(0.05, (now - last) / 1000); last = now;
  floorMat.uniforms.uTime.value += dt;
  dust.rotation.y += dt * 0.01;
  const dp = dust.geometry.attributes.position.array;
  for (let i = 1; i < dp.length; i += 3) { dp[i] += dt * 0.06; if (dp[i] > 6) dp[i] = 0; }
  dust.geometry.attributes.position.needsUpdate = true;
  if (S.round && S.data) {
    if (S.playing) {
      S.frame += dt * S.round.fps * S.speed;
      if (S.frame >= S.round.n_frames - 1) { S.frame = S.round.n_frames - 1; S.playing = false; if (S.awaitingEnd) { S.awaitingEnd = false; roundOver(); } }
      events();
    }
    S.rigs.forEach((r, k) => r.update(poseAt(k, S.frame), dt));
    S.trails.forEach((t, k) => t.update(poseAt(k, S.frame), S.playing ? S.speed : 0));
    hud();
    drawTimeline();
  }
  stepFx(dt);
  updateCamera(dt);
  if (!S.cinematic) controls.update();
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
  setRound(p);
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
  S.rigs[0]?.turnWheel(2);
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
    g.fillStyle = v >= 0 ? "#7df9ff" : S.opp.color; g.shadowColor = g.fillStyle; g.shadowBlur = 12;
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
$("again").onclick = () => { $("summary").hidden = true; $("start").hidden = false; $("go").disabled = !S.opp; $("hud").hidden = $("mind").hidden = $("transport").hidden = true; };
$("replay").onclick = () => { $("summary").hidden = true; seek(0); S.playing = true; };
$("go").onclick = beginFight;

// ====================================================================== start screen
(async () => {
  try {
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
