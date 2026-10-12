// The arena itself: a glossy dark floor that the fighters light up, a wall of falling code far
// behind them, and drifting motes. Nothing here knows about the fight; arena.js feeds it the
// fighters' positions and colours every frame.
import * as THREE from "three";

const GLYPHS = "ｦｱｳｴｵｶｷｹｺｻｼｽｾｿﾀﾂﾃﾅﾆﾇﾈﾊﾋﾎﾏﾐﾑﾒﾓﾔﾕﾗﾘﾜ0123456789:.=*+-<>¦Z";

function glyphAtlas() {
  const n = 8, cell = 64;
  const c = document.createElement("canvas");
  c.width = c.height = n * cell;
  const g = c.getContext("2d");
  g.fillStyle = "#000";
  g.fillRect(0, 0, c.width, c.height);
  g.fillStyle = "#fff";
  g.font = `600 ${cell * 0.78}px "MS Gothic", "Yu Gothic", "Meiryo", "Consolas", monospace`;
  g.textAlign = "center";
  g.textBaseline = "middle";
  for (let i = 0; i < n * n; i++) {
    const x = (i % n) * cell + cell / 2, y = Math.floor(i / n) * cell + cell / 2;
    g.save();
    g.translate(x, y);
    g.scale(-1, 1); // the film mirrors its glyphs
    g.fillText(GLYPHS[i % GLYPHS.length], 0, 2);
    g.restore();
  }
  const t = new THREE.CanvasTexture(c);
  t.minFilter = THREE.LinearMipmapLinearFilter;
  t.generateMipmaps = true;
  return t;
}

function dotTexture() {
  const c = document.createElement("canvas"); c.width = c.height = 32;
  const g = c.getContext("2d"), gr = g.createRadialGradient(16, 16, 0, 16, 16, 16);
  gr.addColorStop(0, "rgba(255,255,255,1)"); gr.addColorStop(1, "rgba(255,255,255,0)");
  g.fillStyle = gr; g.fillRect(0, 0, 32, 32);
  return new THREE.CanvasTexture(c);
}

const HASH = /* glsl */ `float hash(vec2 p){ p = fract(p * vec2(123.34, 456.21)); p += dot(p, p + 45.32); return fract(p.x * p.y); }`;

export function createStage(scene) {
  // ------------------------------------------------------------------ floor
  const floorMat = new THREE.ShaderMaterial({
    transparent: true,
    uniforms: {
      uTime: { value: 0 },
      uTint: { value: new THREE.Color(0x19ff8c) },
      uPos: { value: [new THREE.Vector3(), new THREE.Vector3(), new THREE.Vector3(), new THREE.Vector3(), new THREE.Vector3(), new THREE.Vector3()] },
      uCol: { value: [new THREE.Color(), new THREE.Color()] },
      uPulse: { value: new THREE.Vector4(0, 0, -1, 0) }, // xz centre, age (s), strength
      uPulseCol: { value: new THREE.Color(1, 1, 1) },
    },
    vertexShader: `varying vec3 vPos; void main(){ vPos = (modelMatrix * vec4(position, 1.0)).xyz; gl_Position = projectionMatrix * viewMatrix * vec4(vPos, 1.0); }`,
    fragmentShader: /* glsl */ `
      uniform float uTime; uniform vec3 uTint; uniform vec3 uPos[6]; uniform vec3 uCol[2];
      uniform vec4 uPulse; uniform vec3 uPulseCol;
      varying vec3 vPos;
      ${HASH}
      float grid(vec2 p, float s){ vec2 q = p / s; vec2 g = abs(fract(q - 0.5) - 0.5) / fwidth(q); return 1.0 - min(min(g.x, g.y), 1.0); }
      void main(){
        vec2 p = vPos.xz; float r = length(p);
        float fade = 1.0 - smoothstep(3.0, 11.0, r);
        vec3 col = vec3(0.004, 0.010, 0.008);
        col += uTint * (grid(p, 1.0) * 0.050 + grid(p, 0.25) * 0.012) * fade;
        // ring of the fighting area and its tick marks
        col += uTint * smoothstep(0.03, 0.0, abs(r - 4.2)) * 0.55;
        float ang = atan(p.y, p.x);
        col += uTint * step(0.985, cos(ang * 48.0)) * smoothstep(0.10, 0.0, abs(r - 4.5)) * 0.35;
        // the fighters light the floor: a pool under the body, hotter spots under the feet
        for (int k = 0; k < 2; k++) {
          float body = exp(-dot(p - uPos[k * 3].xz, p - uPos[k * 3].xz) / 0.55);
          float feet = 0.0;
          for (int f = 1; f < 3; f++) {
            vec3 q = uPos[k * 3 + f];
            float d2 = dot(p - q.xz, p - q.xz);
            feet += exp(-d2 / 0.018) / (1.0 + q.y * 30.0);
          }
          col += uCol[k] * (body * 0.085 + feet * 0.30);
        }
        // shock ring from a heavy hit
        float age = uPulse.z;
        if (age >= 0.0) {
          float d = length(p - uPulse.xy);
          float ringR = age * 4.5;
          col += uPulseCol * smoothstep(0.22, 0.0, abs(d - ringR)) * uPulse.w * exp(-age * 3.5);
        }
        float alpha = mix(0.80, 0.97, smoothstep(0.0, 9.0, r));
        gl_FragColor = vec4(col, alpha);
      }`,
  });
  const floor = new THREE.Mesh(new THREE.CircleGeometry(40, 128), floorMat);
  floor.rotation.x = -Math.PI / 2;
  floor.renderOrder = 1;
  scene.add(floor);

  // ------------------------------------------------------------------ code rain wall
  const rainMat = new THREE.ShaderMaterial({
    side: THREE.BackSide,
    transparent: true,
    depthWrite: false,
    uniforms: { uTime: { value: 0 }, uAtlas: { value: glyphAtlas() }, uTint: { value: new THREE.Color(0x19ff8c) }, uGain: { value: 1 } },
    vertexShader: `varying vec2 vUv; varying vec3 vPos; void main(){ vUv = uv; vPos = position; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`,
    fragmentShader: /* glsl */ `
      uniform float uTime; uniform sampler2D uAtlas; uniform vec3 uTint; uniform float uGain;
      varying vec2 vUv; varying vec3 vPos;
      ${HASH}
      void main(){
        vec2 uv = vUv * vec2(260.0, 42.0);
        vec2 cell = floor(uv), g = fract(uv);
        float speed = 2.0 + 7.0 * hash(vec2(cell.x, 3.0));
        float len = 10.0 + 22.0 * hash(vec2(cell.x, 5.0));
        float head = fract((cell.y + uTime * speed) / len + hash(vec2(cell.x, 9.0)));
        float on = step(0.35, hash(vec2(cell.x, 17.0)));
        float swap = floor(uTime * (1.0 + 5.0 * hash(cell)) + hash(cell + 3.1) * 9.0);
        float id = floor(hash(cell + swap * 0.37) * 64.0);
        vec2 a = (vec2(mod(id, 8.0), floor(id / 8.0)) + vec2(g.x, 1.0 - g.y)) / 8.0;
        float glyph = texture2D(uAtlas, a).r;
        float tail = pow(head, 3.5);
        float lead = smoothstep(0.965, 1.0, head);
        vec3 col = uTint * glyph * tail * 0.55 + vec3(0.75, 1.0, 0.85) * glyph * lead * 1.3;
        float h = vPos.y + 9.0; // height above the floor
        float vfade = smoothstep(-0.2, 1.6, h) * (1.0 - smoothstep(11.0, 17.5, h));
        gl_FragColor = vec4(col * on * vfade * uGain, 1.0);
      }`,
    blending: THREE.AdditiveBlending,
  });
  const wall = new THREE.Mesh(new THREE.CylinderGeometry(17, 17, 18, 96, 1, true), rainMat);
  wall.position.y = 9;
  scene.add(wall);

  // ------------------------------------------------------------------ motes
  const N = 420;
  const geo = new THREE.BufferGeometry();
  const pos = new Float32Array(N * 3);
  for (let i = 0; i < N; i++) {
    const r = 1.5 + Math.random() * 10, a = Math.random() * Math.PI * 2;
    pos.set([Math.cos(a) * r, Math.random() * 6, Math.sin(a) * r], i * 3);
  }
  geo.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  const motes = new THREE.Points(geo, new THREE.PointsMaterial({ color: 0x4dffa6, size: 0.03, map: dotTexture(), transparent: true, opacity: 0.5, blending: THREE.AdditiveBlending, depthWrite: false }));
  scene.add(motes);

  let pulseAge = -1;
  return {
    floorMat, rainMat,
    update(dt, rate = 1) {
      floorMat.uniforms.uTime.value += dt;
      rainMat.uniforms.uTime.value += dt * (0.25 + 0.75 * rate); // the rain hangs in slow motion
      motes.rotation.y += dt * 0.01;
      const p = geo.attributes.position.array;
      for (let i = 1; i < p.length; i += 3) { p[i] -= dt * 0.12 * (0.2 + 0.8 * rate); if (p[i] < 0) p[i] = 6; }
      geo.attributes.position.needsUpdate = true;
      if (pulseAge >= 0) { pulseAge += dt; if (pulseAge > 1.4) pulseAge = -1; }
      floorMat.uniforms.uPulse.value.z = pulseAge;
    },
    setFighter(k, color, pelvis, footL, footR) {
      const u = floorMat.uniforms;
      u.uCol.value[k].copy(color);
      u.uPos.value[k * 3].copy(pelvis);
      u.uPos.value[k * 3 + 1].copy(footL);
      u.uPos.value[k * 3 + 2].copy(footR);
    },
    pulse(x, z, color, strength = 1) {
      pulseAge = 0;
      floorMat.uniforms.uPulse.value.set(x, z, 0, strength);
      floorMat.uniforms.uPulseCol.value.copy(color);
    },
  };
}
