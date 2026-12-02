// Render shaders. All geometry except the water surface is analytic (pool box,
// deck plane, spheres), so every ray is traced exactly. The water surface is
// rasterised to a depth buffer and shaded from the simulated slopes.
import { MAX_BODIES } from './sim.js';

export const FRAME_FLOATS = 16 * 4 + 16;

const FRAME = /* wgsl */ `
struct Frame {
  camPos: vec3f, time: f32,
  camRight: vec3f, tanHalfFov: f32,
  camUp: vec3f, aspect: f32,
  camFwd: vec3f, exposure: f32,
  lightPos: vec3f, lightRadius: f32,
  lightColor: vec3f, nBodies: f32,
  size: vec2f, depth: f32, rim: f32,
  res: vec2f, near: f32, far: f32,
  absorb: vec3f, scatter: f32,
  skyZenith: vec3f, dispersion: f32,
  skyHorizon: vec3f, nSlices: f32,
  causticGrid: vec2f, sliceTop: f32, sunMode: f32,
  waterGrid: vec2f, frame: f32, raySteps: f32,
  lightDir: vec3f, causticGain: f32,
  pad0: vec4f,
  pad1: vec4f,
  viewProj: mat4x4f,
};
struct Body {
  pos: vec3f, radius: f32,
  vel: vec3f, mass: f32,
  force: vec3f, level: f32,
  src: vec4f,
  aux: vec4f,
};
const N_WATER = 1.3347;       // 550 nm, 20 C (Daimon and Masumura)
const DN_WATER = 0.0040;      // half the 450 nm to 650 nm index spread
const PI = 3.14159265358979;

// Direction of travel of light arriving at p, and the irradiance it carries on
// a surface facing the light.
struct LightRay { dir: vec3f, e: vec3f };
fn lightAt(p: vec3f) -> LightRay {
  var r: LightRay;
  if (F.sunMode > 0.5) { r.dir = F.lightDir; r.e = F.lightColor; return r; }
  let d = p - F.lightPos;
  let d2 = max(dot(d, d), 1e-4);
  r.dir = d * inverseSqrt(d2);
  r.e = F.lightColor / d2;
  return r;
}

fn fresnel(cosi: f32, n1: f32, n2: f32) -> f32 {
  let c = clamp(cosi, 0.0, 1.0);
  let e = n1 / n2;
  let s2 = e * e * (1.0 - c * c);
  if (s2 >= 1.0) { return 1.0; }
  let ct = sqrt(1.0 - s2);
  let rs = (n1 * c - n2 * ct) / (n1 * c + n2 * ct);
  let rp = (n1 * ct - n2 * c) / (n1 * ct + n2 * c);
  return 0.5 * (rs * rs + rp * rp);
}

// 0 where the segment a->b passes through the sphere, 1 where it clears it.
// The edge width follows the penumbra of a light of radius lr at a.
fn segShadow(a: vec3f, b: vec3f, c: vec3f, R: f32, lr: f32) -> f32 {
  let ab = b - a;
  let t = clamp(dot(c - a, ab) / dot(ab, ab), 0.0, 1.0);
  let q = a + ab * t;
  let w = max(0.004, lr * length(b - q) / max(length(q - a), 0.05));
  return smoothstep(R - w, R + w, length(q - c));
}

// Light entering the pool must pass through the opening at rim height.
fn rimShadow(lightSide: vec3f, p: vec3f) -> f32 {
  if (lightSide.y <= F.rim || p.y >= F.rim - 1e-3) { return 1.0; }
  let t = (F.rim - lightSide.y) / (p.y - lightSide.y);
  let q = mix(lightSide.xz, p.xz, t);
  let d = min(min(q.x, F.size.x - q.x), min(q.y, F.size.y - q.y));
  let w = max(0.004, F.lightRadius * (F.rim - p.y) / max(lightSide.y - F.rim, 0.05));
  return smoothstep(-w, w, d);
}
`;

// ---------------------------------------------------------------------------
// Caustics. A grid over the water surface is drawn once per receiving plane:
// the floor, each wall, and a few horizontal slices through the water (for the
// ball and for light scattered in the water). Each vertex follows the light
// ray refracted by Snell's law at the simulated surface to the plane. Additive
// blending sums the sheets where the mapping folds. Irradiance is the flux
// through the surface cell divided by the area the cell maps to.
//
// Layer 0 is the floor, 1..4 are the walls x=0, x=Lx, z=0, z=Lz, and layer
// 4 + j (j = 1..nSlices) is the horizontal plane at sliceY(j).
export const CAUSTIC_WGSL = FRAME + /* wgsl */ `
@group(0) @binding(0) var<uniform> F: Frame;
@group(0) @binding(1) var surfaceTex: texture_2d<f32>;
@group(0) @binding(2) var lin: sampler;
@group(0) @binding(3) var<storage, read> bodies: array<Body, ${MAX_BODIES}>;

struct VOut {
  @builtin(position) pos: vec4f,
  @location(0) src: vec3f,       // point on the water surface
  @location(1) dst: vec3f,       // point on the receiving plane
  @location(2) flux: f32,        // flux per unit horizontal surface area
  @location(3) spread: vec2f,    // d(plane coordinates) / d(refractive index) * DN_WATER
  @location(4) uv: vec2f,        // plane coordinates, metres
};

// Plane coordinates (metres) of a point on receiving plane number layer.
fn planeUV(p: vec3f, layer: u32) -> vec2f {
  if (layer == 1u || layer == 2u) { return vec2f(p.z, p.y + F.depth); }
  if (layer == 3u || layer == 4u) { return vec2f(p.x, p.y + F.depth); }
  return p.xz;
}
// Ray parameter at which S + r t meets the plane.
fn planeT(S: vec3f, r: vec3f, layer: u32) -> f32 {
  if (layer == 1u) { return -S.x / min(r.x, -1e-5); }
  if (layer == 2u) { return (F.size.x - S.x) / max(r.x, 1e-5); }
  if (layer == 3u) { return -S.z / min(r.z, -1e-5); }
  if (layer == 4u) { return (F.size.y - S.z) / max(r.z, 1e-5); }
  var y = -F.depth;
  if (layer > 4u) { y = mix(-F.depth, F.sliceTop, f32(layer - 4u) / F.nSlices); }
  return (y - S.y) / min(r.y, -1e-3);
}

@vertex
fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) layer: u32) -> VOut {
  let gx = u32(F.causticGrid.x);
  let quad = vi / 6u;
  let corner = array<vec2u, 6>(vec2u(0, 0), vec2u(1, 0), vec2u(0, 1), vec2u(0, 1), vec2u(1, 0), vec2u(1, 1))[vi % 6u];
  let ij = vec2u(quad % gx, quad / gx) + corner;
  let uv = vec2f(ij) / F.causticGrid;
  let s = textureSampleLevel(surfaceTex, lin, uv, 0.0);
  let S = vec3f(uv.x * F.size.x, s.x, uv.y * F.size.y);
  let n = normalize(vec3f(-s.y, 1.0, -s.z));
  let L = lightAt(S);
  let cosi = dot(-L.dir, n);

  let r = refract(L.dir, n, 1.0 / N_WATER);
  let rb = refract(L.dir, n, 1.0 / (N_WATER + DN_WATER));
  let rr = refract(L.dir, n, 1.0 / (N_WATER - DN_WATER));
  let t = planeT(S, r, layer);
  let P = S + r * t;
  let Pb = S + rb * planeT(S, rb, layer);
  let Pr = S + rr * planeT(S, rr, layer);
  let valid = cosi > 0.0 && r.y < -1e-3 && t > 0.0 && t < 50.0;

  var o: VOut;
  o.src = S;
  o.dst = P;
  o.uv = planeUV(P, layer);
  o.spread = (planeUV(Pb, layer) - planeUV(Pr, layer)) * 0.5;
  // Flux through the tilted surface element, per unit horizontal area.
  o.flux = select(0.0, max(cosi, 0.0) / n.y * (1.0 - fresnel(cosi, 1.0, N_WATER)), valid);
  var ext = F.size;
  if (layer == 1u || layer == 2u) { ext = vec2f(F.size.y, F.depth + F.rim); }
  if (layer == 3u || layer == 4u) { ext = vec2f(F.size.x, F.depth + F.rim); }
  let ndc = o.uv / ext * 2.0 - 1.0;
  o.pos = vec4f(ndc.x, -ndc.y, 0.5, 1.0);
  if (!valid) { o.pos = vec4f(3.0, 3.0, 0.5, 1.0); }
  return o;
}

@fragment
fn fs(i: VOut) -> @location(0) vec4f {
  // Ratio of the area of the surface cell to the area it covers on the plane.
  let jx = dpdx(i.src.xz);
  let jy = dpdy(i.src.xz);
  let px = dpdx(i.uv);
  let py = dpdy(i.uv);
  let areaSrc = abs(jx.x * jy.y - jx.y * jy.x);
  let areaDst = max(abs(px.x * py.y - px.y * py.x), 1e-12);
  var e = i.flux * min(areaSrc / areaDst, 80.0);
  let lightSide = select(F.lightPos, i.src - F.lightDir * 50.0, F.sunMode > 0.5);
  e *= rimShadow(lightSide, i.src);
  for (var b = 0u; b < u32(F.nBodies); b++) {
    e *= segShadow(lightSide, i.src, bodies[b].pos, bodies[b].radius, F.lightRadius);
    e *= segShadow(i.src, i.dst, bodies[b].pos, bodies[b].radius, F.lightRadius * 3.0);
  }
  // Channels: irradiance, irradiance-weighted dispersion offset (2), irradiance-weighted path length.
  return vec4f(e, e * i.spread, e * distance(i.src, i.dst));
}
`;

// ---------------------------------------------------------------------------
// Depth of the water surface.
export const WATER_DEPTH_WGSL = FRAME + /* wgsl */ `
@group(0) @binding(0) var<uniform> F: Frame;
@group(0) @binding(1) var surfaceTex: texture_2d<f32>;
@group(0) @binding(2) var lin: sampler;

@vertex
fn vs(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4f {
  let gx = u32(F.waterGrid.x);
  let quad = vi / 6u;
  let corner = array<vec2u, 6>(vec2u(0, 0), vec2u(1, 0), vec2u(0, 1), vec2u(0, 1), vec2u(1, 0), vec2u(1, 1))[vi % 6u];
  let ij = vec2u(quad % gx, quad / gx) + corner;
  let uv = vec2f(ij) / F.waterGrid;
  let h = textureSampleLevel(surfaceTex, lin, uv, 0.0).x;
  return F.viewProj * vec4f(uv.x * F.size.x, h, uv.y * F.size.y, 1.0);
}
@fragment
fn fs() {}
`;

// ---------------------------------------------------------------------------
// Main image.
export const SCENE_WGSL = /* wgsl */ `
diagnostic(off, derivative_uniformity);
` + FRAME + /* wgsl */ `
@group(0) @binding(0) var<uniform> F: Frame;
@group(0) @binding(1) var surfaceTex: texture_2d<f32>;
@group(0) @binding(2) var lin: sampler;
@group(0) @binding(3) var<storage, read> bodies: array<Body, ${MAX_BODIES}>;
@group(0) @binding(4) var causticTex: texture_2d_array<f32>;
@group(0) @binding(5) var waterDepth: texture_depth_2d;

struct VOut { @builtin(position) pos: vec4f, @location(0) uv: vec2f };
@vertex
fn vs(@builtin(vertex_index) vi: u32) -> VOut {
  let p = vec2f(f32((vi << 1u) & 2u), f32(vi & 2u));
  var o: VOut;
  o.pos = vec4f(p * 2.0 - 1.0, 0.0, 1.0);
  o.uv = vec2f(p.x, 1.0 - p.y);
  return o;
}

// ---- helpers --------------------------------------------------------------
fn hash21(p: vec2f) -> f32 {
  var q = fract(p * vec2f(123.34, 456.21));
  q += dot(q, q + 45.32);
  return fract(q.x * q.y);
}
fn vnoise(p: vec2f) -> f32 {
  let i = floor(p); let f = fract(p);
  let u = f * f * (3.0 - 2.0 * f);
  return mix(mix(hash21(i), hash21(i + vec2f(1, 0)), u.x), mix(hash21(i + vec2f(0, 1)), hash21(i + vec2f(1, 1)), u.x), u.y);
}
fn fbm(p: vec2f) -> f32 {
  return 0.5 * vnoise(p) + 0.25 * vnoise(p * 2.03 + 11.5) + 0.125 * vnoise(p * 4.01 + 37.1) + 0.0625 * vnoise(p * 8.07 + 5.3);
}
fn ign(p: vec2f) -> f32 { return fract(52.9829189 * fract(dot(p, vec2f(0.06711056, 0.00583715)))); }

fn inPool(xz: vec2f) -> bool { return xz.x > 0.0 && xz.y > 0.0 && xz.x < F.size.x && xz.y < F.size.y; }
fn surface(xz: vec2f) -> vec4f { return textureSampleLevel(surfaceTex, lin, xz / F.size, 0.0); }

fn sky(rd: vec3f) -> vec3f {
  let y = max(rd.y, 0.0);
  // Gradient from the horizon colour to the zenith colour, with a brighter
  // band toward the direction the light comes from.
  var c = mix(F.skyHorizon, F.skyZenith, 1.0 - exp(-4.0 * y));
  let az = normalize(vec2f(-F.lightDir.x, -F.lightDir.z) + vec2f(1e-4, 0.0));
  let toward = 0.5 + 0.5 * dot(normalize(rd.xz + vec2f(1e-5, 0.0)), az);
  c += F.skyHorizon * 0.9 * pow(toward, 3.0) * exp(-9.0 * y);
  if (F.sunMode > 0.5) {
    let m = dot(rd, -F.lightDir);
    let disc = smoothstep(0.99996, 0.99999, m);
    c += F.lightColor * (disc * 2.0e4 + 0.05 * pow(max(m, 0.0), 900.0) + 0.006 * pow(max(m, 0.0), 30.0));
  }
  return c;
}

// ---- scene intersection ---------------------------------------------------
const ID_SKY = 0; const ID_FLOOR = 1; const ID_WALL = 2; const ID_DECK = 3; const ID_BODY = 4; const ID_LAMP = 5;
struct Hit { t: f32, id: i32, n: vec3f, pos: vec3f, aux: i32 };

fn sphere(ro: vec3f, rd: vec3f, c: vec3f, R: f32) -> f32 {
  let oc = ro - c;
  let b = dot(oc, rd);
  let h = b * b - (dot(oc, oc) - R * R);
  if (h < 0.0) { return -1.0; }
  let s = sqrt(h);
  let t0 = -b - s;
  if (t0 > 1e-4) { return t0; }
  return -1.0;
}

fn trace(ro: vec3f, rd: vec3f) -> Hit {
  var h: Hit;
  h.t = 1e9; h.id = ID_SKY;
  let bmin = vec3f(0.0, -F.depth, 0.0);
  let bmax = vec3f(F.size.x, F.rim, F.size.y);
  var o = ro;
  var t0 = 0.0;
  var inside = all(ro >= bmin) && all(ro <= bmax);
  if (!inside && ro.y >= F.rim && rd.y < 0.0) {
    let t = (F.rim - ro.y) / rd.y;
    let p = ro + rd * t;
    if (inPool(p.xz)) { inside = true; o = p; t0 = t; }
    else { h.t = t; h.id = ID_DECK; h.n = vec3f(0, 1, 0); }
  }
  if (inside) {
    let inv = 1.0 / rd;
    let tf = max((bmin - o) * inv, (bmax - o) * inv);
    if (tf.y <= tf.x && tf.y <= tf.z) {
      if (rd.y < 0.0) { h.t = t0 + tf.y; h.id = ID_FLOOR; h.n = vec3f(0, 1, 0); }
    } else if (tf.x <= tf.z) {
      h.t = t0 + tf.x; h.id = ID_WALL; h.n = vec3f(-sign(rd.x), 0, 0);
    } else {
      h.t = t0 + tf.z; h.id = ID_WALL; h.n = vec3f(0, 0, -sign(rd.z));
    }
  }
  for (var i = 0; i < i32(F.nBodies); i++) {
    let t = sphere(ro, rd, bodies[i].pos, bodies[i].radius);
    if (t > 0.0 && t < h.t) { h.t = t; h.id = ID_BODY; h.aux = i; h.n = normalize(ro + rd * t - bodies[i].pos); }
  }
  if (F.sunMode < 0.5) {
    let t = sphere(ro, rd, F.lightPos, F.lightRadius);
    if (t > 0.0 && t < h.t) { h.t = t; h.id = ID_LAMP; h.n = normalize(ro + rd * t - F.lightPos); }
  }
  h.pos = ro + rd * h.t;
  return h;
}

// ---- caustic volume lookup ------------------------------------------------
// Unperturbed light direction at an underwater point: the ray from the light
// that refracts at the flat rest surface and passes through p.
fn chiefRay(p: vec3f) -> vec3f {
  if (F.sunMode > 0.5) { return refract(F.lightDir, vec3f(0, 1, 0), 1.0 / N_WATER); }
  let dxz = p.xz - F.lightPos.xz;
  let D = length(dxz);
  let hl = max(F.lightPos.y, 0.05);
  let hp = max(-p.y, 0.0);
  var a = D * hl / (hl + hp / N_WATER);
  for (var i = 0; i < 2; i++) {
    let q = a * a + hl * hl;
    let si = a * inverseSqrt(q);
    let sr = si / N_WATER;
    let cr = sqrt(1.0 - sr * sr);
    let f = a + hp * sr / cr - D;
    let df = 1.0 + hp * hl * hl / (N_WATER * q * sqrt(q) * cr * cr * cr);
    a -= f / df;
  }
  let dir = select(vec2f(1, 0), dxz / D, D > 1e-5);
  let s = vec3f(F.lightPos.x + dir.x * a, 0.0, F.lightPos.z + dir.y * a);
  return normalize(p - s + vec3f(0, -1e-4, 0));
}

fn sliceY(j: f32) -> f32 { return mix(-F.depth, F.sliceTop, j / F.nSlices); }

struct Caustic { e: vec3f, path: f32 };

// Sample one caustic layer at uv (0..1). Red and blue land where the
// refractive index differs by -/+ DN_WATER, which shifts them along the
// recorded spread vector.
fn layerSample(uv: vec2f, layer: i32, ext: vec2f, disp: bool) -> Caustic {
  var o: Caustic;
  let c = textureSampleLevel(causticTex, lin, uv, layer, 0.0);
  let inv = 1.0 / max(c.x, 1e-3);
  o.path = c.w * inv;
  if (!disp) { o.e = vec3f(c.x); return o; }
  let off = c.yz * inv / ext * F.dispersion;
  o.e = vec3f(textureSampleLevel(causticTex, lin, uv - off, layer, 0.0).x, c.x, textureSampleLevel(causticTex, lin, uv + off, layer, 0.0).x);
  return o;
}

// Refracted light on the floor or a wall: irradiance on that plane, per unit light.
fn causticSurface(p: vec3f, n: vec3f) -> Caustic {
  let wallExt = F.depth + F.rim;
  if (n.y > 0.5) { return layerSample(p.xz / F.size, 0, F.size, true); }
  if (n.x > 0.5) { return layerSample(vec2f(p.z / F.size.y, 1.0 - (p.y + F.depth) / wallExt), 1, vec2f(F.size.y, -wallExt), true); }
  if (n.x < -0.5) { return layerSample(vec2f(p.z / F.size.y, 1.0 - (p.y + F.depth) / wallExt), 2, vec2f(F.size.y, -wallExt), true); }
  if (n.z > 0.5) { return layerSample(vec2f(p.x / F.size.x, 1.0 - (p.y + F.depth) / wallExt), 3, vec2f(F.size.x, -wallExt), true); }
  return layerSample(vec2f(p.x / F.size.x, 1.0 - (p.y + F.depth) / wallExt), 4, vec2f(F.size.x, -wallExt), true);
}

// Refracted light inside the water: flux through a horizontal plane at p.
// Slices are joined along the unperturbed ray rb, which is how the beams run.
fn causticVolume(p: vec3f, rb: vec3f, disp: bool) -> Caustic {
  let jf = clamp((p.y + F.depth) / (F.sliceTop + F.depth), 0.0, 1.0) * F.nSlices;
  let j0 = floor(jf);
  let j1 = min(j0 + 1.0, F.nSlices);
  var w = jf - j0;
  let q0 = p.xz + rb.xz * ((sliceY(j0) - p.y) / rb.y);
  let q1 = p.xz + rb.xz * ((sliceY(j1) - p.y) / rb.y);
  if (!inPool(q0)) { w = 1.0; }
  if (!inPool(q1)) { w = 0.0; }
  let l0 = select(4 + i32(j0), 0, j0 < 0.5);
  var a = layerSample(q0 / F.size, l0, F.size, disp);
  a.path = (0.0 - p.y) / max(-rb.y, 0.15);
  if (w <= 0.001 || j1 == j0) { return a; }
  let b = layerSample(q1 / F.size, 4 + i32(j1), F.size, disp);
  a.e = mix(a.e, b.e, w);
  return a;
}

// ---- materials ------------------------------------------------------------
// Tile pattern with a box-filtered grout line. Returns (tile coverage, tile id hash).
fn tiles(uv: vec2f, size: f32, grout: f32, fw: f32) -> vec2f {
  let g = uv / size;
  let id = floor(g);
  let f = fract(g);
  let d = min(min(f.x, 1.0 - f.x), min(f.y, 1.0 - f.y)) * size;
  let w = max(fw, 1e-4);
  var m = smoothstep(grout * 0.5 - w, grout * 0.5 + w, d);
  let avg = (1.0 - grout / size) * (1.0 - grout / size);
  let far = smoothstep(0.2 * size, 0.6 * size, w);
  m = mix(m, avg, far);
  return vec2f(m, mix(hash21(id), 0.5, far));
}

struct Mat { albedo: vec3f, rough: f32, f0: f32 };

fn material(h: Hit, fw: f32) -> Mat {
  var m: Mat;
  m.rough = 0.6; m.f0 = 0.04;
  let p = h.pos;
  if (h.id == ID_FLOOR || h.id == ID_WALL) {
    var uv = p.xz;
    if (h.id == ID_WALL) { uv = select(vec2f(p.x, p.y), vec2f(p.z, p.y), abs(h.n.x) > 0.5); }
    let t = tiles(uv + vec2f(0.0, 0.0), 0.1, 0.006, fw);
    var tile = vec3f(0.78, 0.84, 0.86) * (0.9 + 0.2 * t.y);
    tile = mix(tile, vec3f(0.62, 0.78, 0.86), step(0.82, t.y) * 0.6);
    if (h.id == ID_WALL && p.y > -0.2) {
      // Waterline band.
      tile = mix(vec3f(0.05, 0.16, 0.42), vec3f(0.08, 0.30, 0.55), t.y);
    }
    m.albedo = mix(vec3f(0.55, 0.58, 0.58), tile, t.x);
    m.rough = mix(0.8, 0.25, t.x);
  } else if (h.id == ID_DECK) {
    let dEdge = max(max(-p.x, p.x - F.size.x), max(-p.z, p.z - F.size.y));
    let fade = smoothstep(0.02, 0.3, fw);
    if (dEdge < 0.32) {
      // Coping stones around the pool.
      let along = select(p.x, p.z, max(-p.x, p.x - F.size.x) > max(-p.z, p.z - F.size.y));
      let t = tiles(vec2f(along, dEdge + 0.004), 0.6, 0.008, fw);
      let n = fbm(p.xz * 9.0);
      m.albedo = mix(vec3f(0.45, 0.43, 0.40), vec3f(0.74, 0.71, 0.66) * (0.86 + 0.28 * mix(n, 0.5, fade)), t.x);
      m.rough = 0.55;
    } else {
      let t = tiles(p.xz + vec2f(0.17, 0.31), 0.8, 0.01, fw);
      let n = mix(fbm(p.xz * 6.0 + t.y * 40.0), 0.47, fade);
      m.albedo = mix(vec3f(0.22, 0.21, 0.20), vec3f(0.50, 0.47, 0.43) * (0.75 + 0.5 * n) * (0.92 + 0.16 * t.y), t.x);
      m.rough = 0.7;
    }
  } else if (h.id == ID_BODY) {
    // Two-tone ball: panels around the vertical axis.
    let a = atan2(h.n.z, h.n.x);
    let seg = floor((a / PI * 0.5 + 0.5) * 6.0);
    let fa = fract((a / PI * 0.5 + 0.5) * 6.0);
    let edge = smoothstep(0.0, 0.015 + fw * 4.0, min(fa, 1.0 - fa)) ;
    let cap = smoothstep(0.93, 0.94, abs(h.n.y));
    let pal = array<vec3f, 3>(vec3f(0.86, 0.12, 0.10), vec3f(0.93, 0.90, 0.84), vec3f(0.95, 0.62, 0.08));
    var c = pal[(u32(seg) + u32(h.aux)) % 3u];
    c = mix(c * 0.6, c, edge);
    m.albedo = mix(c, vec3f(0.93, 0.90, 0.84), cap);
    m.rough = 0.28; m.f0 = 0.05;
  }
  return m;
}

fn ggx(n: vec3f, v: vec3f, l: vec3f, rough: f32, f0: f32) -> f32 {
  let h = normalize(v + l);
  let a = rough * rough;
  let nh = max(dot(n, h), 0.0); let nv = max(dot(n, v), 1e-3); let nl = max(dot(n, l), 0.0);
  let d = a * a / (PI * pow(nh * nh * (a * a - 1.0) + 1.0, 2.0));
  let k = a * 0.5;
  let g = 1.0 / ((nv * (1.0 - k) + k) * (nl * (1.0 - k) + k));
  let f = f0 + (1.0 - f0) * pow(1.0 - max(dot(v, h), 0.0), 5.0);
  return d * g * f * 0.25 * nl;
}

// Ambient occlusion by the balls (Quilez sphere occlusion).
fn bodyAO(p: vec3f, n: vec3f, skip: i32) -> f32 {
  var ao = 1.0;
  for (var i = 0; i < i32(F.nBodies); i++) {
    if (i == skip) { continue; }
    let d = bodies[i].pos - p;
    let l = length(d);
    let nl = dot(n, d / l);
    let hh = l / bodies[i].radius;
    ao *= 1.0 - clamp(max(nl, 0.0) / (hh * hh), 0.0, 1.0) * 0.9;
  }
  return ao;
}

fn skyIrradiance(n: vec3f) -> vec3f {
  let up = 0.5 + 0.5 * n.y;
  return PI * mix(F.skyHorizon * 0.35, 0.5 * (F.skyZenith + F.skyHorizon), up);
}

// Unperturbed irradiance on the pool floor under the light, for the bounce estimate.
fn floorIrradiance() -> vec3f {
  let c = vec3f(F.size.x * 0.5, -F.depth, F.size.y * 0.5);
  let L = lightAt(vec3f(c.x, 0.0, c.z));
  return L.e * max(-L.dir.y, 0.0) * 0.95;
}

// Radiance leaving an opaque hit toward the viewer. len = path length for filtering.
fn shade(h: Hit, rd: vec3f, len: f32) -> vec3f {
  if (h.id == ID_SKY) { return sky(rd); }
  if (h.id == ID_LAMP) {
    let c = max(dot(h.n, -rd), 0.0);
    return F.lightColor / (PI * F.lightRadius * F.lightRadius) * (0.4 + 0.6 * c);
  }
  let pix = 2.0 * F.tanHalfFov / F.res.y;
  let fw = len * pix / max(abs(dot(h.n, rd)), 0.12);
  let m = material(h, fw);
  let p = h.pos;
  let n = h.n;
  var wet = false;
  var level = 0.0;
  let inShell = h.id == ID_FLOOR || h.id == ID_WALL || (h.id == ID_BODY && inPool(p.xz));
  if (inShell) {
    level = surface(clamp(p.xz, vec2f(0.0), F.size)).x;
    wet = p.y < level;
  }
  var e = vec3f(0.0);
  var spec = vec3f(0.0);
  let skip = select(-1, h.aux, h.id == ID_BODY);
  var ao = bodyAO(p, n, skip);

  if (wet) {
    // Light that arrived through the simulated surface.
    let rb = chiefRay(p);
    let top = vec3f(p.x - rb.x * (level - p.y) / rb.y, 0.0, p.z - rb.z * (level - p.y) / rb.y);
    let L = lightAt(top);
    if (h.id == ID_BODY) {
      let c = causticVolume(p, rb, true);
      e += L.e * c.e * F.causticGain / max(-rb.y, 0.15) * exp(-F.absorb * c.path) * max(dot(n, -rb), 0.0);
    } else {
      let c = causticSurface(p, n);
      e += L.e * c.e * F.causticGain * exp(-F.absorb * c.path);
    }
    // Sky light through the surface.
    let d = level - p.y;
    e += skyIrradiance(vec3f(0, 1, 0)) * 0.93 * (0.35 + 0.65 * max(n.y, 0.0)) * exp(-F.absorb * d * 1.3) * ao;
    // Light bounced inside the pool. The floor is the brightest surface, so
    // faces that look down at it receive the most.
    let fl = floorIrradiance() * exp(-F.absorb * F.depth) * 0.75;
    e += fl * (0.6 * max(-n.y, 0.0) + 0.22 * (1.0 - abs(n.y)) + 0.07) * exp(-F.absorb * (p.y + F.depth)) * ao;
  } else {
    let L = lightAt(p);
    var sh = rimShadow(select(F.lightPos, p - F.lightDir * 50.0, F.sunMode > 0.5), p);
    for (var i = 0; i < i32(F.nBodies); i++) {
      if (i == skip) { continue; }
      sh *= segShadow(select(F.lightPos, p - F.lightDir * 50.0, F.sunMode > 0.5), p, bodies[i].pos, bodies[i].radius, F.lightRadius);
    }
    let nl = max(dot(n, -L.dir), 0.0);
    e += L.e * nl * sh;
    spec += L.e * sh * ggx(n, -rd, -L.dir, m.rough, m.f0);
    // Sky visibility drops inside the pool shell.
    var vis = 1.0;
    if (inShell && p.y < F.rim) { vis = mix(0.45, 1.0, clamp(max(n.y, 0.0) + (p.y - level) / 0.6, 0.0, 1.0)); }
    e += skyIrradiance(n) * vis * ao;
    if (h.id == ID_BODY) {
      let r = reflect(rd, n);
      let f = m.f0 + (1.0 - m.f0) * pow(1.0 - max(dot(n, -rd), 0.0), 5.0);
      spec += sky(vec3f(r.x, abs(r.y), r.z)) * f * 0.6;
    }
  }
  var c = m.albedo / PI * e + spec;
  if (h.id == ID_DECK) {
    // The deck fades into the horizon.
    let dist = length(p.xz - F.size * 0.5);
    c = mix(sky(normalize(vec3f(rd.x, 0.0, rd.z))), c, exp(-pow(dist / 26.0, 2.0)));
  }
  return c;
}

// Absorption and single scattering along an underwater segment.
fn medium(col: vec3f, ro: vec3f, rd: vec3f, len: f32, seed: f32) -> vec3f {
  let st = F.absorb + F.scatter;
  var c = col * exp(-st * len);
  if (F.scatter <= 0.0) { return c; }
  let steps = i32(F.raySteps);
  var acc = vec3f(0.0);
  if (steps > 0) {
    let ds = len / f32(steps);
    for (var i = 0; i < steps; i++) {
      let s = (f32(i) + seed) * ds;
      let p = ro + rd * s;
      if (p.y > -0.01) { continue; }
      let rb = chiefRay(p);
      let flux = causticVolume(p, rb, false).e.x * F.causticGain;
      let L = lightAt(vec3f(p.x, 0.0, p.z));
      let path = -p.y / max(-rb.y, 0.15);
      // Henyey-Greenstein, g = 0.6.
      let mu = dot(rd, rb);
      let ph = (1.0 - 0.36) / (4.0 * PI * pow(1.36 - 1.2 * mu, 1.5));
      acc += L.e * (flux / max(-rb.y, 0.15)) * ph * exp(-st * (s + path)) * ds;
    }
  }
  // Sky light scattered isotropically.
  let amb = skyIrradiance(vec3f(0, 1, 0)) * 0.93 / (4.0 * PI) * exp(-st * max(-(ro.y + rd.y * len * 0.5), 0.0));
  let stl = max(st, vec3f(1e-4));
  return c + F.scatter * (acc + amb * (1.0 - exp(-st * len)) / stl);
}

@fragment
fn fs(i: VOut) -> @location(0) vec4f {
  let ndc = vec2f(i.uv.x * 2.0 - 1.0, 1.0 - i.uv.y * 2.0);
  let rd = normalize(F.camFwd + F.camRight * (ndc.x * F.aspect * F.tanHalfFov) + F.camUp * (ndc.y * F.tanHalfFov));
  let ro = F.camPos;
  let seed = ign(i.pos.xy + vec2f(F.frame * 5.588238, F.frame * 3.11));

  var camUnder = false;
  if (inPool(ro.xz) && ro.y < F.rim) { camUnder = ro.y < surface(ro.xz).x; }

  let h0 = trace(ro, rd);
  let dz = textureLoad(waterDepth, vec2i(i.pos.xy), 0);
  var tw = 1e9;
  if (dz < 1.0) {
    let zl = F.near * F.far / (F.far - dz * (F.far - F.near));
    tw = zl / dot(rd, F.camFwd);
  }

  var col: vec3f;
  if (tw < h0.t) {
    let P = ro + rd * tw;
    let s = surface(P.xz);
    var n = normalize(vec3f(-s.y, 1.0, -s.z));
    if (!camUnder) {
      let cosi = max(dot(-rd, n), 0.02);
      let fr = fresnel(cosi, 1.0, N_WATER);
      var rr = reflect(rd, n);
      rr.y = max(rr.y, 0.01);
      rr = normalize(rr);
      let hr = trace(P + vec3f(0, 2e-3, 0), rr);
      let cr = shade(hr, rr, tw + hr.t);
      let rt = refract(rd, n, 1.0 / N_WATER);
      let ht = trace(P - vec3f(0, 2e-3, 0), rt);
      var ct = shade(ht, rt, tw + ht.t);
      ct = medium(ct, P, rt, ht.t, seed);
      col = fr * cr + (1.0 - fr) * ct;
    } else {
      n = -n;
      let cosi = max(dot(-rd, n), 0.0);
      let fr = fresnel(cosi, N_WATER, 1.0);
      var rr = reflect(rd, n);
      rr.y = min(rr.y, -0.01);
      rr = normalize(rr);
      let hr = trace(P - vec3f(0, 2e-3, 0), rr);
      var cr = shade(hr, rr, tw + hr.t);
      cr = medium(cr, P, rr, hr.t, seed);
      var ct = vec3f(0.0);
      if (fr < 0.999) {
        let rt = refract(rd, n, N_WATER);
        let ht = trace(P + vec3f(0, 2e-3, 0), rt);
        ct = shade(ht, rt, tw + ht.t);
      }
      col = fr * cr + (1.0 - fr) * ct;
      col = medium(col, ro, rd, tw, seed);
    }
  } else {
    col = shade(h0, rd, h0.t);
    if (camUnder) { col = medium(col, ro, rd, h0.t, seed); }
  }
  return vec4f(col, 1.0);
}
`;

// ---------------------------------------------------------------------------
// Display transform: exposure, AgX tone curve, dither.
export const POST_WGSL = /* wgsl */ `
@group(0) @binding(0) var hdr: texture_2d<f32>;
@group(0) @binding(1) var lin: sampler;
@group(0) @binding(2) var<uniform> U: vec4f;   // exposure, frame, -, -

struct VOut { @builtin(position) pos: vec4f, @location(0) uv: vec2f };
@vertex
fn vs(@builtin(vertex_index) vi: u32) -> VOut {
  let p = vec2f(f32((vi << 1u) & 2u), f32(vi & 2u));
  var o: VOut;
  o.pos = vec4f(p * 2.0 - 1.0, 0.0, 1.0);
  o.uv = vec2f(p.x, 1.0 - p.y);
  return o;
}

fn agxCurve(x: vec3f) -> vec3f {
  let x2 = x * x; let x4 = x2 * x2;
  return 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232;
}
fn agx(c: vec3f) -> vec3f {
  let m = mat3x3f(0.842479062253094, 0.0423282422610123, 0.0423756549057051,
                  0.0784335999999992, 0.878468636469772, 0.0784336,
                  0.0792237451477643, 0.0791661274605434, 0.879142973793104);
  let minEv = -12.47393; let maxEv = 4.026069;
  var v = m * c;
  v = clamp(log2(max(v, vec3f(1e-10))), vec3f(minEv), vec3f(maxEv));
  v = (v - minEv) / (maxEv - minEv);
  v = agxCurve(v);
  // Look: slightly more contrast and saturation.
  let luma = dot(v, vec3f(0.2126, 0.7152, 0.0722));
  v = pow(max(v, vec3f(0.0)), vec3f(1.12));
  v = luma + 1.25 * (v - luma);
  let inv = mat3x3f(1.19687900512017, -0.0528968517574562, -0.0529716355144438,
                    -0.0980208811401368, 1.15190312990417, -0.0980434501171241,
                    -0.0989611768448433, -0.0989611768448433, 1.15107367264116);
  return clamp(inv * v, vec3f(0.0), vec3f(1.0));
}

@fragment
fn fs(i: VOut) -> @location(0) vec4f {
  let c = textureSampleLevel(hdr, lin, i.uv, 0.0).rgb * U.x;
  var o = agx(c);
  let n = fract(52.9829189 * fract(dot(i.pos.xy + U.y * 1.37, vec2f(0.06711056, 0.00583715))));
  o += (n - 0.5) / 255.0;
  return vec4f(o, 1.0);
}
`;
