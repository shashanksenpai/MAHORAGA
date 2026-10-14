// A fighter's body: the skinned human mesh served by /api/arena/body/* and posed from the rig
// stream of a round packet (fightkit/arena/perform.py). The stream gives the pelvis position and
// one world rotation per bone and frame; positions follow by forward kinematics here, and the
// fingers are closed here from the per-hand grip value.
import * as THREE from "three";
import { bodyMaterial } from "/static/arena/material.js";

const DTYPES = { float32: Float32Array, uint16: Uint16Array, uint8: Uint8Array, int16: Int16Array, int32: Int32Array };

export async function fetchBin(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: ${r.status}`);
  const buf = await r.arrayBuffer();
  const n = new DataView(buf).getUint32(0, true);
  const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, n)));
  const arrays = {};
  for (const [name, a] of Object.entries(header.arrays)) {
    const C = DTYPES[a.dtype];
    const count = a.shape.reduce((x, y) => x * y, 1);
    const start = 4 + n + a.offset;
    arrays[name] = new C(buf.slice(start, start + count * C.BYTES_PER_ELEMENT));
  }
  return { header, arrays };
}

let topoPromise = null;
const bodyCache = new Map();
export function loadTopology() {
  topoPromise ??= fetchBin("/api/arena/body/topology");
  return topoPromise;
}
export function loadBody(id) {
  if (!bodyCache.has(id)) bodyCache.set(id, fetchBin(`/api/arena/body/${id}`));
  return bodyCache.get(id);
}

// ---------------------------------------------------------------------- rig stream
export function decodeStream(g) {
  const bin = atob(g.b64);
  const u8 = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
  return { f: new Int16Array(u8.buffer), T: g.shape[0], K: g.shape[1], W: g.shape[2] };
}

const cr = (p0, p1, p2, p3, w) =>
  0.5 * (2 * p1 + (p2 - p0) * w + (2 * p0 - 5 * p1 + 4 * p2 - p3) * w * w + (3 * p1 - p0 - 3 * p2 + p3) * w * w * w);

// ---------------------------------------------------------------------- fighter
export class Fighter {
  constructor(scene, topo, body, { color, ghosts = 5, reflect = true, eyes = 1.0 } = {}) {
    this.scene = scene;
    this.names = topo.header.rig;
    this.index = Object.fromEntries(this.names.map((n, i) => [n, i]));
    this.parent = topo.header.parent;
    this.nStream = topo.header.n_stream;
    this.n = this.names.length;
    this.points = body.header.points;
    this.h = body.arrays.joints; // bind position of each bone head
    const n = this.n;
    this.off = new Float32Array(n * 3); // head relative to the parent's head, bind pose
    for (let i = 1; i < n; i++) {
      const p = this.parent[i];
      for (let c = 0; c < 3; c++) this.off[i * 3 + c] = this.h[i * 3 + c] - this.h[p * 3 + c];
    }
    // finger curl: unit axis and full-fist angle per finger bone, and which hand it belongs to
    const fa = body.arrays.finger_axis;
    this.curl = new Float32Array(n * 4);
    this.hand = new Int8Array(n).fill(-1);
    for (let i = this.nStream; i < n; i++) {
      const x = fa[i * 3], y = fa[i * 3 + 1], z = fa[i * 3 + 2], len = Math.hypot(x, y, z) || 1;
      this.curl.set([x / len, y / len, z / len, len], i * 4);
      this.hand[i] = this.names[i].startsWith("l_") ? 0 : 1;
    }
    this.q = new Float32Array(n * 4);
    this.pos = new Float32Array(n * 3);
    this.mats = new Float32Array(n * 16);
    this.grip = [1, 1];

    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(body.arrays.position, 3));
    geo.setIndex(new THREE.BufferAttribute(topo.arrays.index, 1));
    geo.setAttribute("skinIndex", new THREE.Uint16BufferAttribute(topo.arrays.skin_index, 4));
    geo.setAttribute("skinWeight", new THREE.BufferAttribute(topo.arrays.skin_weight, 4));
    geo.setAttribute("aMask", new THREE.BufferAttribute(body.arrays.mask, 4, true));
    geo.setAttribute("aCoord", new THREE.BufferAttribute(body.arrays.coord, 2, true));
    geo.computeVertexNormals();
    geo.setAttribute("aBindNormal", geo.attributes.normal.clone());
    this.geo = geo;
    this.color = new THREE.Color(color);
    const attire = body.header.attire || {};
    this.material = bodyMaterial(this.color, { eyes, attire });
    this.mesh = this.#skinned(this.material, () => this.mats);
    this.mesh.renderOrder = 2;
    scene.add(this.mesh);

    // mirror image under the glossy floor
    this.extras = [];
    if (reflect) {
      const m = bodyMaterial(this.color, { eyes, attire, reflection: true });
      const r = this.#skinned(m, () => this.mats);
      const g = new THREE.Group();
      g.scale.y = -1;
      g.add(r);
      r.renderOrder = 0;
      scene.add(g);
      this.extras.push({ root: g, mat: m });
    }
    // afterimages: the pose of a few frames ago, drawn faintly when the body moves fast
    this.history = [];
    this.ghosts = [];
    for (let k = 0; k < ghosts; k++) {
      const m = bodyMaterial(this.color, { ghost: true });
      const mats = new Float32Array(n * 16);
      const mesh = this.#skinned(m, () => mats);
      mesh.visible = false;
      mesh.renderOrder = 3;
      scene.add(mesh);
      this.ghosts.push({ mesh, mat: m, mats });
    }
    this.speed = 0;
    this.prevRoot = null;
  }

  #skinned(material, source) {
    const bones = this.names.map(() => new THREE.Bone());
    const skeleton = new THREE.Skeleton(bones);
    const mesh = new THREE.SkinnedMesh(this.geo, material);
    (this.skinned ??= []).push(mesh); // every skinned mesh owns a bone texture: freed in dispose()
    mesh.bind(skeleton, new THREE.Matrix4());
    mesh.frustumCulled = false;
    mesh.matrixAutoUpdate = false;
    skeleton.update = () => {
      skeleton.boneMatrices.set(source());
      if (skeleton.boneTexture) skeleton.boneTexture.needsUpdate = true;
    };
    return mesh;
  }

  // Pose from the stream at fractional frame `fr` for fighter k.
  pose(stream, k, fr) {
    const { f, T, K, W } = stream, n = this.nStream, q = this.q, pos = this.pos;
    const i1 = Math.max(0, Math.min(T - 1, Math.floor(fr))), w = Math.max(0, Math.min(1, fr - i1));
    const i0 = Math.max(0, i1 - 1), i2 = Math.min(T - 1, i1 + 1), i3 = Math.min(T - 1, i1 + 2);
    const o0 = (i0 * K + k) * W, o1 = (i1 * K + k) * W, o2 = (i2 * K + k) * W, o3 = (i3 * K + k) * W;
    for (let c = 0; c < 3; c++) pos[c] = cr(f[o0 + c], f[o1 + c], f[o2 + c], f[o3 + c], w) / 1000;
    for (let b = 0; b < n; b++) {
      const a = 3 + b * 4;
      let x = cr(f[o0 + a], f[o1 + a], f[o2 + a], f[o3 + a], w), y = cr(f[o0 + a + 1], f[o1 + a + 1], f[o2 + a + 1], f[o3 + a + 1], w);
      let z = cr(f[o0 + a + 2], f[o1 + a + 2], f[o2 + a + 2], f[o3 + a + 2], w), s = cr(f[o0 + a + 3], f[o1 + a + 3], f[o2 + a + 3], f[o3 + a + 3], w);
      const l = Math.hypot(x, y, z, s) || 1;
      q[b * 4] = x / l; q[b * 4 + 1] = y / l; q[b * 4 + 2] = z / l; q[b * 4 + 3] = s / l;
    }
    const ga = 3 + n * 4;
    this.grip[0] = (f[o1 + ga] * (1 - w) + f[o2 + ga] * w) / 1000;
    this.grip[1] = (f[o1 + ga + 1] * (1 - w) + f[o2 + ga + 1] * w) / 1000;
    this.#solve();
  }

  #solve() {
    const { n, nStream, q, pos, off, parent, curl, h, mats } = this;
    for (let i = nStream; i < n; i++) { // fingers: parent rotation times the curl about the bind axis
      const p = parent[i] * 4, c = i * 4, half = 0.5 * curl[c + 3] * this.grip[this.hand[i]];
      const sn = Math.sin(half), bx = curl[c] * sn, by = curl[c + 1] * sn, bz = curl[c + 2] * sn, bw = Math.cos(half);
      const ax = q[p], ay = q[p + 1], az = q[p + 2], aw = q[p + 3];
      q[c] = aw * bx + ax * bw + ay * bz - az * by;
      q[c + 1] = aw * by - ax * bz + ay * bw + az * bx;
      q[c + 2] = aw * bz + ax * by - ay * bx + az * bw;
      q[c + 3] = aw * bw - ax * bx - ay * by - az * bz;
    }
    for (let i = 0; i < n; i++) {
      const c = i * 4, x = q[c], y = q[c + 1], z = q[c + 2], s = q[c + 3];
      const xx = x * x, yy = y * y, zz = z * z, xy = x * y, xz = x * z, yz = y * z, sx = s * x, sy = s * y, sz = s * z;
      const r00 = 1 - 2 * (yy + zz), r01 = 2 * (xy - sz), r02 = 2 * (xz + sy);
      const r10 = 2 * (xy + sz), r11 = 1 - 2 * (xx + zz), r12 = 2 * (yz - sx);
      const r20 = 2 * (xz - sy), r21 = 2 * (yz + sx), r22 = 1 - 2 * (xx + yy);
      const m = i * 16;
      mats[m] = r00; mats[m + 1] = r10; mats[m + 2] = r20; mats[m + 3] = 0;
      mats[m + 4] = r01; mats[m + 5] = r11; mats[m + 6] = r21; mats[m + 7] = 0;
      mats[m + 8] = r02; mats[m + 9] = r12; mats[m + 10] = r22; mats[m + 11] = 0;
      mats[m + 15] = 1;
      if (i > 0) { // head position: parent's head plus the parent-rotated bind offset
        const p = parent[i], pm = p * 16, ox = off[i * 3], oy = off[i * 3 + 1], oz = off[i * 3 + 2];
        pos[i * 3] = pos[p * 3] + mats[pm] * ox + mats[pm + 4] * oy + mats[pm + 8] * oz;
        pos[i * 3 + 1] = pos[p * 3 + 1] + mats[pm + 1] * ox + mats[pm + 5] * oy + mats[pm + 9] * oz;
        pos[i * 3 + 2] = pos[p * 3 + 2] + mats[pm + 2] * ox + mats[pm + 6] * oy + mats[pm + 10] * oz;
      }
      const hx = h[i * 3], hy = h[i * 3 + 1], hz = h[i * 3 + 2];
      mats[m + 12] = pos[i * 3] - (r00 * hx + r01 * hy + r02 * hz);
      mats[m + 13] = pos[i * 3 + 1] - (r10 * hx + r11 * hy + r12 * hz);
      mats[m + 14] = pos[i * 3 + 2] - (r20 * hx + r21 * hy + r22 * hz);
    }
  }

  // World position of a bone head, or of a bind-pose landmark carried by that bone.
  bone(name, out = new THREE.Vector3()) {
    const i = this.index[name];
    return out.set(this.pos[i * 3], this.pos[i * 3 + 1], this.pos[i * 3 + 2]);
  }
  landmark(boneName, pointName, out = new THREE.Vector3()) {
    const m = this.index[boneName] * 16, p = this.points[pointName], a = this.mats;
    return out.set(
      a[m] * p[0] + a[m + 4] * p[1] + a[m + 8] * p[2] + a[m + 12],
      a[m + 1] * p[0] + a[m + 5] * p[1] + a[m + 9] * p[2] + a[m + 13],
      a[m + 2] * p[0] + a[m + 6] * p[1] + a[m + 10] * p[2] + a[m + 14]);
  }
  direction(boneName, v, out = new THREE.Vector3()) {
    const m = this.index[boneName] * 16, a = this.mats;
    return out.set(a[m] * v[0] + a[m + 4] * v[1] + a[m + 8] * v[2], a[m + 1] * v[0] + a[m + 5] * v[1] + a[m + 9] * v[2], a[m + 2] * v[0] + a[m + 6] * v[1] + a[m + 10] * v[2]);
  }

  // Afterimages and per-frame uniforms. `moving` is false while playback is paused.
  tick(dt, time, moving, playRate = 1) {
    const u = this.material.uniforms;
    u.uTime.value = time;
    u.uHit.value = Math.max(0, u.uHit.value - dt * 5.5);
    for (const e of this.extras) { e.mat.uniforms.uTime.value = time; e.mat.uniforms.uHit.value = u.uHit.value; }
    // fastest bone speed (m/s of fight time) decides how visible the afterimages are
    let fast = 0;
    if (this.prevPos && moving && dt > 0) {
      for (let i = 0; i < this.nStream; i++) {
        const d = Math.hypot(this.pos[i * 3] - this.prevPos[i * 3], this.pos[i * 3 + 1] - this.prevPos[i * 3 + 1], this.pos[i * 3 + 2] - this.prevPos[i * 3 + 2]);
        if (d > fast) fast = d;
      }
      fast /= dt * Math.max(playRate, 0.05);
    }
    (this.prevPos ??= new Float32Array(this.pos.length)).set(this.pos);
    this.speed += (fast - this.speed) * Math.min(1, dt * 14);
    const strength = Math.min(1, Math.max(0, (this.speed - 3.2) / 4.5));
    if (moving) {
      this.history.push(this.mats.slice());
      if (this.history.length > 40) this.history.shift();
    }
    const gap = Math.max(1, Math.round(0.028 / Math.max(dt, 1e-3)));
    this.ghosts.forEach((g, k) => {
      const src = this.history[this.history.length - 1 - (k + 1) * gap];
      g.mesh.visible = !!src && strength > 0.02;
      if (!g.mesh.visible) return;
      g.mats.set(src);
      g.mat.uniforms.uGhost.value = strength * (1 - (k + 0.5) / this.ghosts.length) * 0.55;
      g.mat.uniforms.uTime.value = time;
    });
  }

  flash(amount = 1) { this.material.uniforms.uHit.value = Math.max(this.material.uniforms.uHit.value, amount); }
  resetTrail() { this.history.length = 0; this.prevPos = null; this.speed = 0; }

  dispose() {
    this.scene.remove(this.mesh);
    for (const e of this.extras) this.scene.remove(e.root);
    for (const g of this.ghosts) this.scene.remove(g.mesh);
    // the body, its mirror image and its afterimages each have a material and a bone texture
    for (const m of this.skinned || []) { m.skeleton.dispose(); m.material.dispose(); }
    this.skinned = [];
    this.geo.dispose();
    this.material.dispose();
    this.history.length = 0;
  }
}
