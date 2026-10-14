// The fighters' surface: an opaque, self-lit body in the fighter's own colour. Form comes from a
// key light and a hot rim, the hands and eyes burn brighter, the rival's colour spills onto the
// side that faces him, and thin streams of code run down the skin. Clothing is a second skin (the
// "shell" vertices of the mesh): legwear cut to length per fighter, and gloves.
import * as THREE from "three";

export const KEY_DIR = new THREE.Vector3(0.35, 0.82, 0.45).normalize();

const VERT = /* glsl */ `
#include <common>
#include <skinning_pars_vertex>
attribute vec4 aMask;
attribute vec2 aCoord;
attribute vec3 aBindNormal;
varying vec3 vN;
varying vec3 vView;
varying vec3 vWorld;
varying vec3 vBind;
varying vec3 vBindN;
varying vec4 vMask;
varying vec2 vCoord;
void main() {
  #include <beginnormal_vertex>
  #include <skinbase_vertex>
  #include <skinnormal_vertex>
  #include <begin_vertex>
  #include <skinning_vertex>
  vec4 wp = modelMatrix * vec4(transformed, 1.0);
  vWorld = wp.xyz;
  vN = normalize(mat3(modelMatrix) * objectNormal);
  vView = cameraPosition - wp.xyz;
  vBind = position;
  vBindN = aBindNormal;
  vMask = aMask;
  vCoord = aCoord;
  gl_Position = projectionMatrix * viewMatrix * wp;
}`;

const FRAG = /* glsl */ `
uniform vec3 uColor;
uniform vec3 uKey;
uniform vec3 uRivalPos;
uniform vec3 uRivalColor;
uniform float uTime;
uniform float uHit;
uniform float uGhost;
uniform float uEyes;
uniform float uRain;
uniform float uAura;
uniform float uHem;       // legwear is cut below this height coordinate (> 1: none)
uniform vec3 uCloth;
uniform vec3 uTrim;
uniform vec4 uBelt;       // rgb, a = 1 when the fighter wears a belt
uniform vec4 uGlove;      // rgb, a = 1 when the fighter wears gloves
varying vec3 vN;
varying vec3 vView;
varying vec3 vWorld;
varying vec3 vBind;
varying vec3 vBindN;
varying vec4 vMask;
varying vec2 vCoord;

float hash(vec2 p) { p = fract(p * vec2(123.34, 456.21)); p += dot(p, p + 45.32); return fract(p.x * p.y); }

// falling streams: bright head, fading tail, broken into flickering glyph-like cells
float streams(vec2 uv, float t) {
  vec2 cell = floor(uv), g = fract(uv);
  float speed = 5.0 + 9.0 * hash(vec2(cell.x, 3.0));
  float len = 16.0 + 22.0 * hash(vec2(cell.x, 5.0));
  float head = fract((cell.y + t * speed) / len + hash(vec2(cell.x, 9.0)));
  float flick = floor(t * 5.0 * hash(cell + 1.7) + hash(cell) * 8.0);
  vec2 sub = floor(g * vec2(3.0, 4.0));
  float bit = step(0.42, hash(cell * 7.3 + sub * 1.9 + flick));
  float frame = step(0.12, g.x) * step(g.x, 0.88);
  return (pow(head, 5.0) * bit + smoothstep(0.97, 1.0, head)) * frame;
}

void main() {
  bool legwear = vMask.w > 0.25 && vMask.w < 0.75;
  bool glove = vMask.w >= 0.75;
  if (legwear && vCoord.x < uHem) discard;
  if (glove && uGlove.a < 0.5) discard;
  // skin under a garment is painted as the garment: where the body folds, skin pokes through
  // the shell and shell triangles turn inside out, and neither may show as bare skin
  bool skin = !legwear && !glove;
  float lv = legwear ? vCoord.x : vCoord.y; // height coordinate on the leg, 0 ankle .. 1 waist
  if (skin && vCoord.y > uHem + 0.02 && vCoord.y < 0.985) legwear = true;
  if (skin && uGlove.a > 0.5 && vMask.x > 0.75) glove = true;
#ifdef REFLECT
  if (vWorld.y > 0.0) discard;
#endif
  vec3 N = normalize(vN), V = normalize(vView);
  // Where the body folds hard (a hip flexed for a high kick) the skinned vertex normals of a
  // surface we are looking at can point away from us. Taken as they are, every pixel there reads
  // as a grazing edge and the rim glow paints it white, which looks like a tear in the cloth.
  // A visible surface faces the viewer, so such a normal is turned back to the viewer's side.
  float facing = dot(N, V);
  if (facing < 0.0) N = normalize(N - 2.0 * facing * V);
  // The flip cannot help where the blended normal lies almost flat to the view while the triangle
  // itself faces us (the crease under the buttock of a raised leg). The triangle's own normal
  // knows better: the rim may only be as strong as the real silhouette allows.
  vec3 Ng = normalize(cross(dFdx(vWorld), dFdy(vWorld)));
  float ndvG = abs(dot(Ng, V));
  float ndv = max(clamp(dot(N, V), 0.0, 1.0), ndvG * 0.8);
  float fres = pow(1.0 - ndv, 3.0);

#ifdef GHOST
  // afterimage: only the outline of where the body was
  if (legwear || glove) discard;
  gl_FragColor = vec4(mix(uColor, vec3(1.0), 0.25) * (0.25 + 1.6 * fres) * uGhost, 1.0);
  return;
#endif

  // form: half-lambert key from above and a soft sky term over a dark core, so muscles read
  float key = clamp(dot(N, uKey) * 0.5 + 0.5, 0.0, 1.0);
  key = key * key;
  float sky = clamp(N.y * 0.5 + 0.5, 0.0, 1.0);
  float form = 0.07 + 0.50 * key + 0.07 * sky;
  vec3 hot = mix(uColor, vec3(1.0), 0.42);
  vec3 Hh = normalize(uKey + V);
  float spec = pow(max(dot(N, Hh), 0.0), 42.0);
  vec3 body;

  if (legwear) {
    // cloth: matte, with a waistband (or belt) and a hem line in the trim colour
    body = uCloth * (form * 1.15 + 0.03);
    float band = smoothstep(0.945, 0.955, lv);
    float hem = 1.0 - smoothstep(uHem + 0.014, uHem + 0.022, lv);
    vec3 line = mix(uTrim, uBelt.rgb, uBelt.a);
    body = mix(body, line * (form * 1.5 + 0.10), band);
    body = mix(body, uTrim * (form * 1.5 + 0.10), hem * (1.0 - uBelt.a * 0.5));
    body += uColor * fres * 0.35;
  } else if (glove) {
    body = uGlove.rgb * (form * 1.25 + 0.05) + vec3(1.0) * spec * 0.55;
    body += mix(uGlove.rgb, vec3(1.0), 0.3) * fres * 0.9;
  } else {
    body = uColor * form;
    // streams of code running down the skin (bind space, so they stick to the body)
    vec3 bn = vBindN * vBindN;
    vec2 cellSize = vec2(0.021, 0.026);
    float rain = (bn.x * streams(vec2(vBind.z, vBind.y) / cellSize, uTime)
                + bn.z * streams(vec2(vBind.x + 7.0, vBind.y) / cellSize, uTime)) / (bn.x + bn.z + 1e-3);
    body += uColor * rain * uRain * (0.35 + 0.65 * ndv);
    // specular sheen and the hot rim that makes the figure glow
    body += vec3(1.0) * spec * 0.16;
    body += hot * fres * (0.95 + uAura * (0.6 + 0.4 * sin(uTime * 5.0)));
    // hands and feet carry more charge; the eyes are light
    float charge = max(vMask.x, vMask.y * 0.45);
    body += hot * charge * (0.22 + 0.45 * fres);
    body = mix(body, (vec3(2.2) + uColor * 1.5) * uEyes, vMask.z);
  }

  // the rival's glow on the side facing him
  vec3 toR = uRivalPos - vWorld;
  float dR = length(toR);
  float spill = clamp(dot(N, toR / max(dR, 1e-3)), 0.0, 1.0) / (1.0 + dR * dR * 0.9);
  body += uRivalColor * spill * 0.30;

  body += vec3(1.0) * uHit * (0.35 + 0.9 * fres);

#ifdef REFLECT
  float depth = clamp(1.0 + vWorld.y * 0.75, 0.0, 1.0);
  body *= 0.42 * depth * depth;
#endif
  gl_FragColor = vec4(body, 1.0);
}`;

const col = (hex, fallback) => new THREE.Color(hex ?? fallback);

// attire: { hem, cloth, trim, belt, glove } from configs/arena_looks.yaml (all optional)
export function bodyMaterial(color, { ghost = false, reflection = false, eyes = 1, attire = {} } = {}) {
  const defines = {};
  if (ghost) defines.GHOST = 1;
  if (reflection) defines.REFLECT = 1;
  const belt = attire.belt ? col(attire.belt) : new THREE.Color(0, 0, 0);
  const glove = attire.glove ? col(attire.glove) : new THREE.Color(0, 0, 0);
  return new THREE.ShaderMaterial({
    uniforms: {
      uColor: { value: color.clone() },
      uKey: { value: KEY_DIR.clone() },
      uRivalPos: { value: new THREE.Vector3(0, 1, 50) },
      uRivalColor: { value: new THREE.Color(0, 0, 0) },
      uTime: { value: 0 },
      uHit: { value: 0 },
      uGhost: { value: 0 },
      uEyes: { value: eyes },
      uRain: { value: attire.rain ?? 0.55 },
      uAura: { value: 0 },
      uHem: { value: attire.hem ?? 2 },
      uCloth: { value: col(attire.cloth, "#0c0f14") },
      uTrim: { value: attire.trim ? col(attire.trim) : color.clone() },
      uBelt: { value: new THREE.Vector4(belt.r, belt.g, belt.b, attire.belt ? 1 : 0) },
      uGlove: { value: new THREE.Vector4(glove.r, glove.g, glove.b, attire.glove ? 1 : 0) },
    },
    vertexShader: VERT,
    fragmentShader: FRAG,
    defines,
    transparent: ghost,
    depthWrite: !ghost,
    blending: ghost ? THREE.AdditiveBlending : THREE.NormalBlending,
  });
}
