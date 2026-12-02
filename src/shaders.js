// WGSL for drawing the simulated volume.
//
// Nothing here animates or decorates the water. The view shader follows each
// camera ray through the volume fraction field and bends it by Snell's law at
// every water/air interface it meets, so the surface, bubbles and cavities are
// drawn the same way. The floor lighting comes from tracing rays from the lamp
// through the same field and measuring how much the refracted beam narrows.

const fl = (x) => { const s = String(+x); return /[.e]/.test(s) ? s : s + '.0'; };

// Constants shared by all render shaders. block: cells per coarse block.
export const renderHead = (sim, o) => {
  const g = sim.grid, [lx, ly, lz] = sim.size;
  return /* wgsl */ `
const SIZE = vec3f(${fl(lx)}, ${fl(ly)}, ${fl(lz)});
const INV_SIZE = vec3f(${fl(1 / lx)}, ${fl(1 / ly)}, ${fl(1 / lz)});
const DX = ${fl(g.dx)};
const IDIMS = vec3i(${g.nx}, ${g.ny}, ${g.nz});
const BLOCK = ${fl(4 * g.dx)};
const INV_BLOCK = ${fl(1 / (4 * g.dx))};
const CDIMS = vec3i(${g.nx / 4}, ${g.ny / 4}, ${g.nz / 4});
const N_W = 1.333;                               // refractive index of water
const SIGMA = vec3f(${o.absorption.map(fl).join(', ')});   // absorption per metre
const WALL = ${fl(o.wall)};                      // glass thickness
const LAMP_R = ${fl(o.lampRadius)};
const MAX_STEPS = ${o.maxSteps};
const STEP = ${fl(0.75 * g.dx)};
const PN = vec2i(${o.photons[0]}, ${o.photons[1]});
const MARGIN = ${fl(o.margin)};
const N_BODIES = ${sim.nBodies};
struct Body {
  pos: vec3f, radius: f32,
  vel: vec3f, mass: f32,
  force: vec3f, wet: f32,
  acc: vec3f, pad: f32,
};
struct Scene {
  camPos: vec3f, time: f32,
  right: vec3f, tanX: f32,
  up: vec3f, tanY: f32,
  fwd: vec3f, pixAngle: f32,
  lamp: vec3f, lampI: f32,
  res: vec2f, exposure: f32, pad: f32,
};
`;
};

// Ray marching through the field. The including shader declares fieldTex,
// gradTex, coarseTex and lin.
const MARCH = /* wgsl */ `
fn safe(d: vec3f) -> vec3f { return select(d, vec3f(1e-6), abs(d) < vec3f(1e-6)); }
fn fieldAt(p: vec3f) -> f32 { return textureSampleLevel(fieldTex, lin, p * INV_SIZE, 0.0).x; }
// Gradient of the volume fraction: points into the water.
fn gradAt(p: vec3f) -> vec3f { return textureSampleLevel(gradTex, lin, p * INV_SIZE, 0.0).xyz; }
// Fraction of unpolarised light reflected at a boundary. eta = n1 / n2.
fn fresnel(cosi: f32, eta: f32) -> f32 {
  let s2 = eta * eta * (1.0 - cosi * cosi);
  if (s2 >= 1.0) { return 1.0; }
  let cost = sqrt(1.0 - s2);
  let rs = (eta * cosi - cost) / (eta * cosi + cost);
  let rp = (cosi - eta * cost) / (cosi + eta * cost);
  return 0.5 * (rs * rs + rp * rp);
}
// Distance along the ray (o, d) to the next water/air interface, or -1 when
// there is none before tMax. *water is the medium the ray is in. It is
// corrected when the field disagrees for more than three samples.
// Blocks of 4x4x4 cells that hold no interface are crossed in one step.
fn march(o: vec3f, d: vec3f, tMax: f32, water: ptr<function, bool>) -> f32 {
  let inv = 1.0 / safe(d);
  var t = 0.0; var tPrev = 0.0; var fPrev = 0.5;
  var armed = false; var misses = 0;
  for (var i = 0; i < MAX_STEPS; i++) {
    if (t >= tMax) { break; }
    let p = o + d * t;
    let bc = clamp(vec3i(p * INV_BLOCK), vec3i(0), CDIMS - 1);
    let mm = textureLoad(coarseTex, bc, 0).xy;
    if (mm.x > 0.5 || mm.y < 0.5) {
      *water = mm.x > 0.5;
      armed = true;
      let nb = (vec3f(bc) + step(vec3f(0.0), d)) * BLOCK;
      let tb = (nb - p) * inv;
      t += max(min(tb.x, min(tb.y, tb.z)), 0.0) + 0.05 * DX;
      tPrev = t; fPrev = select(0.0, 1.0, *water);
      continue;
    }
    let f = fieldAt(p);
    if ((f > 0.5) == *water) {
      armed = true; fPrev = f; tPrev = t;
    } else if (armed) {
      // The interface is between tPrev and t: two secant steps.
      var a = tPrev; var fa = fPrev; var b = t; var fb = f;
      var th = b;
      for (var k = 0; k < 2; k++) {
        let den = fb - fa;
        if (abs(den) < 1e-5) { break; }
        th = mix(a, b, clamp((0.5 - fa) / den, 0.0, 1.0));
        let fm = fieldAt(o + d * th);
        if ((fm > 0.5) == *water) { a = th; fa = fm; } else { b = th; fb = fm; }
      }
      if (th >= tMax) { return -1.0; }
      return th;
    } else {
      misses++;
      if (misses > 3) { *water = f > 0.5; armed = true; fPrev = f; tPrev = t; }
    }
    t += STEP;
  }
  return -1.0;
}
// Distance to where a ray starting inside the tank leaves it, and the axis of
// the face it leaves through.
fn boxExit(p: vec3f, d: vec3f) -> vec2f {
  let t = (select(vec3f(0.0), SIZE, d > vec3f(0.0)) - p) / safe(d);
  var a = 0.0; var m = t.x;
  if (t.y < m) { m = t.y; a = 1.0; }
  if (t.z < m) { m = t.z; a = 2.0; }
  return vec2f(max(m, 0.0), a);
}
fn sphere(o: vec3f, d: vec3f, c: vec3f, r: f32) -> f32 {
  let oc = o - c; let b = dot(oc, d); let h = b * b - dot(oc, oc) + r * r;
  if (h < 0.0) { return -1.0; }
  let t = -b - sqrt(h);
  return select(-1.0, t, t > 1e-4);
}
fn axisVec(a: i32) -> vec3f { var e = vec3f(0.0); e[a] = 1.0; return e; }
`;

// ---- smallest and largest field value in each 4x4x4 block -------------------
// The range includes one cell around the block, which is every value that
// trilinear sampling inside the block can read.
export const coarseWgsl = (sim, o) => renderHead(sim, o) + /* wgsl */ `
@group(0) @binding(0) var fieldTex: texture_3d<f32>;
@group(0) @binding(1) var coarse: texture_storage_3d<rgba16float, write>;
@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let c = vec3i(gid);
  if (any(c >= CDIMS)) { return; }
  var lo = 1e9; var hi = -1e9;
  for (var z = -1; z <= 4; z++) { for (var y = -1; y <= 4; y++) { for (var x = -1; x <= 4; x++) {
    let v = textureLoad(fieldTex, clamp(c * 4 + vec3i(x, y, z), vec3i(0), IDIMS - 1), 0).x;
    lo = min(lo, v); hi = max(hi, v);
  } } }
  textureStore(coarse, c, vec4f(lo, hi, 0.0, 0.0));
}
`;

// ---- gradient of the field ---------------------------------------------------
// Central differences, averaged with (1 2 1)/4 weights across the other two
// axes. Interpolating this texture gives surface normals without creases at
// cell boundaries.
export const gradWgsl = (sim, o) => renderHead(sim, o) + /* wgsl */ `
@group(0) @binding(0) var fieldTex: texture_3d<f32>;
@group(0) @binding(1) var grad: texture_storage_3d<rgba16float, write>;
fn at(c: vec3i) -> f32 { return textureLoad(fieldTex, clamp(c, vec3i(0), IDIMS - 1), 0).x; }
@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let c = vec3i(gid);
  if (any(c >= IDIMS)) { return; }
  var g = vec3f(0.0);
  for (var a = -1; a <= 1; a++) { for (var b = -1; b <= 1; b++) {
    let w = f32((2 - abs(a)) * (2 - abs(b)));
    g.x += w * (at(c + vec3i(1, a, b)) - at(c + vec3i(-1, a, b)));
    g.y += w * (at(c + vec3i(a, 1, b)) - at(c + vec3i(a, -1, b)));
    g.z += w * (at(c + vec3i(a, b, 1)) - at(c + vec3i(a, b, -1)));
  } }
  textureStore(grad, c, vec4f(g / 32.0, 0.0));
}
`;

// ---- light rays from the lamp -----------------------------------------------
// One ray per node of a grid of aim points on the floor plane. Each ray is
// followed through the tank and its landing point on the floor is stored as
// (x, z, path length in water, weight). Weight < 0 marks a ray that did not
// reach the floor. A ray that meets a body carries on with weight 0, which
// gives the shadow an edge one ray spacing wide. A ray mirrored by a wall
// stores its landing point mirrored back through that wall, so that the
// landing points of neighbouring rays stay next to each other.
export const photonWgsl = (sim, o) => renderHead(sim, o) + /* wgsl */ `
@group(0) @binding(0) var<uniform> U: Scene;
@group(0) @binding(1) var fieldTex: texture_3d<f32>;
@group(0) @binding(2) var coarseTex: texture_3d<f32>;
@group(0) @binding(3) var lin: sampler;
@group(0) @binding(4) var<storage, read> bodies: array<Body, 2>;
@group(0) @binding(5) var<storage, read_write> photons: array<vec4f>;
@group(0) @binding(6) var gradTex: texture_3d<f32>;
` + MARCH + /* wgsl */ `
fn trace(aim: vec3f) -> vec4f {
  let dead = vec4f(0.0, 0.0, 0.0, -1.0);
  let o = U.lamp;
  var d = normalize(aim - o);
  let inv = 1.0 / safe(d);
  let ta = (vec3f(0.0) - o) * inv; let tb = (SIZE - o) * inv;
  let tmn = min(ta, tb); let tmx = max(ta, tb);
  let tN = max(tmn.x, max(tmn.y, tmn.z)); let tF = min(tmx.x, min(tmx.y, tmx.z));
  if (tN > tF || tN < 0.0) { return dead; }
  var axis = 0;
  if (tmn.y >= tmn.x && tmn.y >= tmn.z) { axis = 1; } else if (tmn.z >= tmn.x) { axis = 2; }
  if (axis == 1 && d.y > 0.0) { return dead; }
  var p = clamp(o + d * tN, vec3f(1e-4), SIZE - 1e-4);
  var water = fieldAt(p + d * STEP) > 0.5;
  var w = 1.0; var len = 0.0;
  var sgn = vec2f(1.0); var off = vec2f(0.0);
  if (axis != 1) {
    // Through a glass side wall.
    let n = -sign(d[axis]) * axisVec(axis);
    let cosi = -dot(d, n);
    w *= 1.0 - fresnel(cosi, select(1.0, 1.0 / N_W, water));
    w *= 0.92;
    if (water) { d = refract(d, n, 1.0 / N_W); }
  }
  for (var ev = 0; ev < 6; ev++) {
    let ex = boxExit(p, d);
    var tMax = ex.x;
    for (var b = 0; b < N_BODIES; b++) {
      let ts = sphere(p, d, bodies[b].pos, bodies[b].radius);
      if (ts > 0.0 && ts < tMax) { w = 0.0; }
    }
    let th = march(p, d, tMax, &water);
    if (th >= 0.0) {
      if (water) { len += th; }
      let q = p + d * th;
      var n = normalize(gradAt(q));
      if (dot(n, d) > 0.0) { n = -n; }
      let eta = select(1.0 / N_W, N_W, water);
      let R = fresnel(-dot(d, n), eta);
      let rd = refract(d, n, eta);
      if (R >= 1.0 || dot(rd, rd) < 0.5) { d = reflect(d, n); }
      else { d = rd; w *= 1.0 - R; water = !water; }
      p = q;
      continue;
    }
    if (water) { len += tMax; }
    let q = p + d * tMax;
    let a = i32(ex.y);
    if (a == 1) {
      if (d.y < 0.0) { return vec4f(sgn * q.xz + off, len, w); }
      return dead;
    }
    // Side wall. From water most of the light is reflected back in. From air
    // it leaves the tank.
    if (!water) { return dead; }
    let n = -sign(d[a]) * axisVec(a);
    let Rw = fresnel(-dot(d, n), N_W);
    if (Rw < 0.02) { return dead; }
    w *= Rw;
    let h = a / 2;
    off[h] += sgn[h] * 2.0 * q[a]; sgn[h] = -sgn[h];
    d = reflect(d, n);
    p = q + n * 1e-4;
  }
  return dead;
}
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let c = vec2i(gid.xy);
  if (any(c >= PN)) { return; }
  let g = vec2f(c) / vec2f(PN - 1);
  let ext = SIZE.xz * (1.0 + 2.0 * MARGIN);
  let aim = vec3f(-MARGIN * SIZE.x + g.x * ext.x, 0.0, -MARGIN * SIZE.z + g.y * ext.y);
  photons[c.x + PN.x * c.y] = trace(aim);
}
`;

// ---- floor irradiance from the light rays -----------------------------------
// Each triangle of neighbouring rays is drawn where it lands. The light it
// carries is what the same triangle would receive on a bare floor, so its
// irradiance is that value times (aimed area / landed area). The mesh is drawn
// five times: as it is, and mirrored in each of the four walls, which puts
// light that a wall reflected where it lands.
export const causticWgsl = (sim, o) => renderHead(sim, o) + /* wgsl */ `
@group(0) @binding(0) var<uniform> U: Scene;
@group(0) @binding(1) var<storage, read> photons: array<vec4f>;
struct VOut { @builtin(position) pos: vec4f, @location(0) @interpolate(flat) e: vec3f, @location(1) w: f32 };
fn node(c: vec2u) -> vec4f { return photons[c.x + u32(PN.x) * c.y]; }
fn aimOf(c: vec2u) -> vec2f {
  let g = vec2f(c) / vec2f(PN - 1);
  return -MARGIN * SIZE.xz + g * SIZE.xz * (1.0 + 2.0 * MARGIN);
}
@vertex
fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) inst: u32) -> VOut {
  let quad = vi / 6u; let k = vi % 6u;
  let w = u32(PN.x - 1);
  let base = vec2u(quad % w, quad / w);
  var ca = base; var cb = base + vec2u(1u, 0u); var cc = base + vec2u(0u, 1u);
  if (k >= 3u) { ca = base + vec2u(1u, 0u); cb = base + vec2u(1u, 1u); }
  let pa = node(ca); let pb = node(cb); let pc = node(cc);
  var out: VOut;
  if (pa.w < 0.0 || pb.w < 0.0 || pc.w < 0.0) { out.pos = vec4f(2.0, 2.0, 2.0, 1.0); out.e = vec3f(0.0); out.w = 0.0; return out; }
  let area = 0.5 * abs((pb.x - pa.x) * (pc.y - pa.y) - (pb.y - pa.y) * (pc.x - pa.x));
  let cell = SIZE.xz * (1.0 + 2.0 * MARGIN) / vec2f(PN - 1);
  let area0 = 0.5 * cell.x * cell.y;
  let aim = (aimOf(ca) + aimOf(cb) + aimOf(cc)) / 3.0;
  let L = U.lamp - vec3f(aim.x, 0.0, aim.y);
  let r2 = dot(L, L);
  let e0 = U.lampI * max(L.y, 0.0) / (r2 * sqrt(r2));
  let ratio = min(area0 / max(area, 1e-10), ${fl(o.maxFocus)});
  let len = (pa.z + pb.z + pc.z) / 3.0;
  out.e = e0 * ratio * exp(-SIGMA * len);
  let me = select(select(pc, pb, k % 3u == 1u), pa, k % 3u == 0u);
  out.w = me.w;
  var xz = me.xy;
  if (inst == 1u) { xz.x = -xz.x; }
  if (inst == 2u) { xz.x = 2.0 * SIZE.x - xz.x; }
  if (inst == 3u) { xz.y = -xz.y; }
  if (inst == 4u) { xz.y = 2.0 * SIZE.z - xz.y; }
  let uv = xz / SIZE.xz;
  out.pos = vec4f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
  return out;
}
@fragment
fn fs(v: VOut) -> @location(0) vec4f { return vec4f(v.e * v.w, 1.0); }
`;

// ---- blur of the floor irradiance ---------------------------------------------
// The lamp is a sphere, not a point, so every feature of the light on the floor
// is spread over a disc. D.xy is the step between taps in texture coordinates.
export const BLUR_WGSL = /* wgsl */ `
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var lin: sampler;
@group(0) @binding(2) var<uniform> D: vec4f;
@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(f32(i32(i & 1u) * 4 - 1), f32(i32(i >> 1u) * 4 - 1), 0.0, 1.0);
}
@fragment
fn fs(@builtin(position) fc: vec4f) -> @location(0) vec4f {
  let uv = fc.xy / vec2f(textureDimensions(src));
  var c = vec3f(0.0); var ws = 0.0;
  for (var i = -4; i <= 4; i++) {
    let w = exp(-0.125 * f32(i * i));
    c += w * textureSampleLevel(src, lin, uv + D.xy * f32(i), 0.0).rgb;
    ws += w;
  }
  return vec4f(c / ws, 1.0);
}
`;

// ---- the view ---------------------------------------------------------------
export const sceneWgsl = (sim, o) => renderHead(sim, o) + /* wgsl */ `
@group(0) @binding(0) var<uniform> U: Scene;
@group(0) @binding(1) var fieldTex: texture_3d<f32>;
@group(0) @binding(2) var coarseTex: texture_3d<f32>;
@group(0) @binding(3) var lin: sampler;
@group(0) @binding(4) var<storage, read> bodies: array<Body, 2>;
@group(0) @binding(5) var causticTex: texture_2d<f32>;
@group(0) @binding(6) var gradTex: texture_3d<f32>;
const MAX_EVENTS = ${o.maxEvents};
const AMB = vec3f(0.07, 0.085, 0.105);
const LAMP_TINT = vec3f(1.0, 0.93, 0.84);
const LAMP_COL = vec3f(60.0, 52.0, 40.0);
const GLASS = vec3f(0.95, 0.985, 0.965);
const BALL_COL = array<vec3f, 2>(vec3f(0.95, 0.20, 0.08), vec3f(0.08, 0.35, 0.9));
` + MARCH + /* wgsl */ `
@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(f32(i32(i & 1u) * 4 - 1), f32(i32(i >> 1u) * 4 - 1), 0.0, 1.0);
}

fn hash2(p: vec2f) -> f32 { return fract(sin(dot(p, vec2f(127.1, 311.7))) * 43758.5453); }
// Tiles of 6 cm. w is the width of a pixel on the floor.
fn floorAlbedo(xz: vec2f, w: f32) -> vec3f {
  let T = 0.06;
  let q = xz / T; let id = floor(q); let f = fract(q);
  let e = min(min(f.x, 1.0 - f.x), min(f.y, 1.0 - f.y)) * T;
  let ww = max(w, 2e-4);
  var k = smoothstep(0.0011 - ww, 0.0011 + ww, e);
  k = mix(k, 0.93, clamp(ww / (0.2 * T), 0.0, 1.0));
  let fade = clamp(ww / (0.5 * T), 0.0, 1.0);
  let tone = mix(0.90 + 0.10 * hash2(id) - 0.05 * (abs(id.x + id.y) % 2.0), 0.925, fade);
  return mix(vec3f(0.20, 0.20, 0.20), vec3f(0.60, 0.585, 0.56) * tone, k);
}
fn softbox(q: vec2f, c: vec2f, h: vec2f) -> f32 {
  let d = abs(q - c) - h;
  return (1.0 - smoothstep(-0.06, 0.06, d.x)) * (1.0 - smoothstep(-0.06, 0.06, d.y));
}
// A light panel standing in the room: centre azimuth, half width, and
// elevation range in radians. Dark bars split it into panes.
fn panel(az: f32, el: f32, c: f32, hw: f32, e0: f32, e1: f32, panes: vec2f) -> f32 {
  var a = az - c;
  a -= 6.2831853 * round(a / 6.2831853);
  let u = (a + hw) / (2.0 * hw); let v = (el - e0) / (e1 - e0);
  if (u < 0.0 || u > 1.0 || v < 0.0 || v > 1.0) { return 0.0; }
  let f = abs(fract(vec2f(u, v) * panes) - 0.5);
  let bars = smoothstep(0.5, 0.46, max(f.x, f.y) + 0.0);
  let edge = smoothstep(0.0, 0.02, min(min(u, 1.0 - u), min(v, 1.0 - v)));
  return bars * edge;
}
// The room as the camera sees it: dark walls and nothing else.
fn room(d: vec3f) -> vec3f {
  let horizon = vec3f(0.030, 0.036, 0.050);
  var c = mix(horizon, vec3f(0.004, 0.006, 0.012), pow(clamp(d.y, 0.0, 1.0), 0.5));
  if (d.y < 0.0) { c = mix(horizon, vec3f(0.006, 0.007, 0.009), clamp(-d.y * 4.0, 0.0, 1.0)); }
  return c;
}
// The room as mirrors see it: the same walls plus two standing light panels
// and one overhead. The panels are left out of the direct view, where they
// read as stray rectangles.
fn env(d: vec3f) -> vec3f {
  var c = room(d);
  let az = atan2(d.z, d.x); let el = asin(clamp(d.y, -1.0, 1.0));
  c += vec3f(2.6, 3.0, 3.6) * panel(az, el, 2.3, 0.50, 0.10, 0.62, vec2f(3.0, 2.0));
  c += vec3f(2.2, 1.9, 1.5) * panel(az, el, -1.0, 0.30, 0.16, 0.80, vec2f(1.0, 2.0));
  if (d.y > 0.03) {
    let q = d.xz / d.y;
    c += vec3f(1.5, 1.7, 2.1) * softbox(q, vec2f(-0.3, 0.2), vec2f(0.5, 0.3));
  }
  return c;
}
fn lampGlow(o: vec3f, d: vec3f) -> vec3f {
  let L = U.lamp - o; let l = length(L);
  let c = max(dot(d, L / l), 0.0);
  return LAMP_COL * (0.004 * pow(c, 300.0) + 0.02 * pow(c, 4000.0));
}
// What a ray sees once it is outside the tank: the lamp, the table, the room.
fn outside(p: vec3f, d: vec3f, dist: f32) -> vec3f {
  if (sphere(p, d, U.lamp, LAMP_R) > 0.0) { return LAMP_COL; }
  if (d.y < -1e-4) {
    let t = (-WALL - p.y) / d.y;
    if (t > 0.0) {
      let q = p + d * t;
      let w = (dist + t) * U.pixAngle / max(-d.y, 0.05);
      let L = U.lamp - q; let r2 = dot(L, L);
      let e = U.lampI * max(L.y, 0.0) / (r2 * sqrt(r2));
      let off = max(abs(q.xz - 0.5 * SIZE.xz) - 0.5 * SIZE.xz - WALL, vec2f(0.0));
      let ao = 0.5 + 0.5 * smoothstep(0.0, 0.14, length(off));
      let far = length(q.xz - 0.5 * SIZE.xz);
      let c = floorAlbedo(q.xz, w) * (LAMP_TINT * e + AMB) * ao;
      return mix(c, room(normalize(vec3f(d.x, -0.02, d.z))), smoothstep(2.0, 9.0, far)) + lampGlow(p, d);
    }
  }
  return room(d) + lampGlow(p, d);
}
fn shadeBall(q: vec3f, d: vec3f, bi: i32) -> vec3f {
  let B = bodies[bi];
  let n = normalize(q - B.pos);
  let L = U.lamp - q; let r2 = dot(L, L); let l = L / sqrt(r2);
  let wet = fieldAt(q + n * 1.5 * DX);
  let e = U.lampI / r2 * mix(1.0, 0.85, wet);
  let h = normalize(l - d);
  let spec = pow(max(dot(n, h), 0.0), 80.0) * 0.5 * e * step(0.0, dot(n, l));
  let amb = AMB * (0.65 + 0.35 * n.y);
  let f = 0.04 + 0.96 * pow(1.0 - max(-dot(n, d), 0.0), 5.0);
  return BALL_COL[bi] * (LAMP_TINT * e * max(dot(n, l), 0.0) + amb * 2.0) + vec3f(spec) + f * 0.35 * env(reflect(d, n));
}

fn trace(o0: vec3f, d0: vec3f) -> vec3f {
  var col = vec3f(0.0); var tr = vec3f(1.0);
  let inv = 1.0 / safe(d0);
  // Outer faces of the glass. The top is open.
  let lo = vec3f(-WALL); let hi = SIZE + vec3f(WALL, 0.0, WALL);
  let ta = (lo - o0) * inv; let tb = (hi - o0) * inv;
  let tmn = min(ta, tb); let tmx = max(ta, tb);
  let tN = max(tmn.x, max(tmn.y, tmn.z)); let tF = min(tmx.x, min(tmx.y, tmx.z));
  if (tN > tF || tN < 0.0) { return outside(o0, d0, 0.0); }
  let tl = sphere(o0, d0, U.lamp, LAMP_R);
  if (tl > 0.0 && tl < tN) { return LAMP_COL; }
  // Inner faces.
  let ta2 = (vec3f(0.0) - o0) * inv; let tb2 = (SIZE - o0) * inv;
  let tmn2 = min(ta2, tb2); let tmx2 = max(ta2, tb2);
  let tN2 = max(tmn2.x, max(tmn2.y, tmn2.z)); let tF2 = min(tmx2.x, min(tmx2.y, tmx2.z));
  var oax = 0;
  if (tmn.y >= tmn.x && tmn.y >= tmn.z) { oax = 1; } else if (tmn.z >= tmn.x) { oax = 2; }
  let on = -sign(d0[oax]) * axisVec(oax);
  if (tN2 > tF2) {
    // Only glass on this path: the rim or a corner seen edge on.
    let through = outside(o0 + d0 * (tF - 1e-4) + vec3f(0.0, 2e-4, 0.0), d0, tF);
    return through * vec3f(0.45, 0.78, 0.62) + 0.3 * env(reflect(d0, on)) + vec3f(0.004, 0.012, 0.009);
  }
  var axis = 0;
  if (tmn2.y >= tmn2.x && tmn2.y >= tmn2.z) { axis = 1; } else if (tmn2.z >= tmn2.x) { axis = 2; }
  if (axis == 1 && d0.y > 0.0) { return outside(o0, d0, 0.0); }
  var d = d0;
  var p = clamp(o0 + d0 * tN2, vec3f(1e-4), SIZE - 1e-4);
  var water = fieldAt(p + d0 * STEP) > 0.5;
  if (axis != 1) {
    let n = -sign(d0[axis]) * axisVec(axis);
    let cosi = -dot(d0, n);
    // Two faces of the pane.
    let R = min(2.0 * fresnel(cosi, 1.0 / 1.5), 1.0);
    col += R * env(reflect(d0, n));
    tr *= (1.0 - R) * GLASS;
    if (water) { d = refract(d0, n, 1.0 / N_W); }
  }
  var dist = tN2;
  for (var ev = 0; ev < MAX_EVENTS; ev++) {
    let ex = boxExit(p, d);
    var tMax = ex.x; var ball = -1;
    for (var b = 0; b < N_BODIES; b++) {
      let ts = sphere(p, d, bodies[b].pos, bodies[b].radius);
      if (ts > 0.0 && ts < tMax) { tMax = ts; ball = b; }
    }
    let th = march(p, d, tMax, &water);
    if (th >= 0.0) {
      if (water) { tr *= exp(-SIGMA * th); }
      dist += th;
      let q = p + d * th;
      var n = normalize(gradAt(q));
      if (dot(n, d) > 0.0) { n = -n; }
      let eta = select(1.0 / N_W, N_W, water);
      let R = fresnel(-dot(d, n), eta);
      let rd = refract(d, n, eta);
      if (!water) {
        // Air to water: the mirror image of the room, then on into the water.
        let r = reflect(d, n);
        // The lamp's image is spread to about twice its angular size, which
        // keeps it from flickering between pixels.
        let toLamp = normalize(U.lamp - q);
        let m = env(r) + LAMP_COL * pow(max(dot(r, toLamp), 0.0), 3000.0);
        col += tr * R * m;
        tr *= 1.0 - R; d = rd; water = true;
      } else if (R > 0.5 || dot(rd, rd) < 0.5) {
        d = reflect(d, n);
      } else {
        d = rd; water = false;
      }
      p = q;
      continue;
    }
    if (water) { tr *= exp(-SIGMA * tMax); }
    dist += tMax;
    let q = p + d * tMax;
    if (ball >= 0) { return col + tr * shadeBall(q, d, ball); }
    let a = i32(ex.y);
    if (a == 1) {
      if (d.y < 0.0) {
        let w = dist * U.pixAngle / max(-d.y, 0.05);
        let texel = 1.5 / vec2f(textureDimensions(causticTex));
        let e = textureSampleLevel(causticTex, lin, clamp(q.xz * INV_SIZE.xz, texel, 1.0 - texel), 0.0).rgb;
        return col + tr * floorAlbedo(q.xz, w) * (LAMP_TINT * e + AMB);
      }
      return col + tr * outside(q, d, dist);
    }
    let n = -sign(d[a]) * axisVec(a);
    if (water) {
      let R = fresnel(-dot(d, n), N_W);
      if (R > 0.5) { d = reflect(d, n); p = q + n * 1e-4; continue; }
      d = refract(d, n, N_W);
    }
    return col + tr * GLASS * outside(q, d, dist);
  }
  // Out of events, which happens to rays caught between the surface and a wall.
  return col + tr * vec3f(0.35, 0.34, 0.32) * U.lampI * 0.5;
}

@fragment
fn fs(@builtin(position) fc: vec4f) -> @location(0) vec4f {
  let uv = fc.xy / U.res * 2.0 - 1.0;
  let d = normalize(U.fwd + U.right * (uv.x * U.tanX) - U.up * (uv.y * U.tanY));
  return vec4f(trace(U.camPos, d) * U.exposure, 1.0);
}
`;

// ---- tone mapping to the screen ---------------------------------------------
export const POST_WGSL = /* wgsl */ `
@group(0) @binding(0) var hdr: texture_2d<f32>;
@group(0) @binding(1) var lin: sampler;
@group(0) @binding(2) var<uniform> R: vec4f;   // size of the output in pixels
@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(f32(i32(i & 1u) * 4 - 1), f32(i32(i >> 1u) * 4 - 1), 0.0, 1.0);
}
fn aces(x: vec3f) -> vec3f {
  return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), vec3f(0.0), vec3f(1.0));
}
@fragment
fn fs(@builtin(position) fc: vec4f) -> @location(0) vec4f {
  let c = textureSampleLevel(hdr, lin, fc.xy / R.xy, 0.0).rgb;
  let m = pow(aces(c), vec3f(1.0 / 2.2));
  let n = fract(sin(dot(fc.xy, vec2f(12.9898, 78.233))) * 43758.5453) - 0.5;
  return vec4f(m + n / 255.0, 1.0);
}
`;
