// Two-phase incompressible Navier-Stokes on a staggered grid, on WebGPU.
//
// One velocity field and one pressure field cover water, air and the space
// taken by rigid bodies. The volume fraction of water phi is carried by a
// conservative volume-of-fluid scheme (THINC). Each step:
//
//   1. rigid bodies: pressure force from the last solve, then integrate
//   2. velocity: semi-Lagrangian transport, interpolating momentum and density
//      so that water momentum is not mixed into the 830 times lighter air
//   3. phi: directionally split flux-form transport with a tanh reconstruction
//   4. open air (air connected to the top of the domain) is found by a flood
//      fill and held at atmospheric pressure
//   5. pressure: div((a / rho) grad p) = div(u*) / dt with the real density of
//      each phase and face area fractions a at the bodies. Closed air pockets
//      stay in the system, which is what keeps a bubble's volume constant.
//   6. velocity is made divergence free.
//
// The pressure system is solved by multigrid. A bubble is a set of cells tied
// to each other 830 times more strongly than to the water around them, and a
// standard coarse grid cannot represent "raise the pressure of this bubble".
// Coarse cells therefore carry two unknowns, one for their air part and one
// for their water part, with Galerkin coupling between them. The coarsest
// level is solved by conjugate gradients inside a single workgroup.

export const MAX_BODIES = 2;
export const BODY_FLOATS = 16;

const fl = (x) => { const s = String(+x); return /[.e]/.test(s) ? s : s + '.0'; };

const head = (g) => /* wgsl */ `
const DX = ${fl(g.dx)};
const INV_DX = ${fl(1 / g.dx)};
const DIMS = vec3f(${fl(g.nx)}, ${fl(g.ny)}, ${fl(g.nz)});
const IDIMS = vec3i(${g.nx}, ${g.ny}, ${g.nz});
const STR = vec3i(1, ${g.nx}, ${g.nx * g.ny});
const NCELL = ${g.nx * g.ny * g.nz};
const PIN_EPS = 0.02;
struct Params {
  dt: f32, g: f32, rhoW: f32, rhoA: f32,
  thincC: f32, ca: f32, vmax: f32, nBodies: u32,
  volTarget: f32, volGain: f32, pad0: f32, pad1: f32,
};
struct Body {
  pos: vec3f, radius: f32,
  vel: vec3f, mass: f32,
  force: vec3f, wet: f32,
  acc: vec3f, pad: f32,
};
fn idx(c: vec3i) -> i32 { return c.x + ${g.nx} * (c.y + ${g.ny} * c.z); }
fn inside(c: vec3i) -> bool { return all(c >= vec3i(0)) && all(c < IDIMS); }
fn unit(d: i32) -> vec3i { var e = vec3i(0); e[d] = 1; return e; }
`;

const CELL = /* wgsl */ `
@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let c = vec3i(gid);
  if (!inside(c)) { return; }
  let i = idx(c);
`;

// ---- velocity transport ---------------------------------------------------
const advectWgsl = (g) => head(g) + /* wgsl */ `
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var momTex: texture_3d<f32>;
@group(0) @binding(2) var rhoTex: texture_3d<f32>;
@group(0) @binding(3) var lin: sampler;
@group(0) @binding(4) var<storage, read> velIn: array<vec4f>;
@group(0) @binding(5) var<storage, read> coef: array<vec4f>;
@group(0) @binding(6) var<storage, read_write> velOut: array<vec4f>;

// Velocity component d at position q (in cells): momentum over density, both
// interpolated on the staggered lattice of that component.
fn comp(q: vec3f, d: i32) -> f32 {
  var off = vec3f(0.0); off[d] = 0.5;
  let tc = (q + off) / DIMS;
  let m = textureSampleLevel(momTex, lin, tc, 0.0)[d];
  let r = textureSampleLevel(rhoTex, lin, tc, 0.0)[d];
  return m / max(r, 1e-3) * clamp(DIMS[d] - q[d], 0.0, 1.0);
}
fn velAt(q: vec3f) -> vec3f { return vec3f(comp(q, 0), comp(q, 1), comp(q, 2)); }
` + CELL + /* wgsl */ `
  let k = P.dt * INV_DX;
  var o = vec4f(0.0);
  let pinned = abs(coef[i].w - 3.0) < 0.5;
  for (var d = 0; d < 3; d++) {
    if (c[d] == 0) { continue; }
    if (pinned && abs(coef[i - STR[d]].w - 3.0) < 0.5) {
      // Face inside open air, which the pressure solve does not cover: take the
      // mean of the neighbouring faces, so the air there follows the surface.
      var s = 0.0;
      for (var e = 0; e < 3; e++) {
        let u = unit(e);
        s += velIn[idx(clamp(c - u, vec3i(0), IDIMS - 1))][d] + velIn[idx(clamp(c + u, vec3i(0), IDIMS - 1))][d];
      }
      o[d] = s / 6.0;
      continue;
    }
    var q0 = vec3f(c) + 0.5; q0[d] -= 0.5;
    let v1 = velAt(q0);
    let v2 = velAt(clamp(q0 - 0.5 * k * v1, vec3f(0.0), DIMS));
    o[d] = comp(clamp(q0 - k * v2, vec3f(0.0), DIMS), d);
  }
  velOut[i] = o;
}
`;

// ---- volume fraction transport (THINC, one direction per pass) -------------
const thincWgsl = (g, dir, first, last, clampPhi = true) => head(g) + /* wgsl */ `
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> vel: array<vec4f>;
@group(0) @binding(2) var<storage, read> src: array<f32>;
@group(0) @binding(3) var<storage, read_write> flag: array<f32>;
@group(0) @binding(4) var<storage, read_write> dst: array<f32>;
${first ? '@group(0) @binding(5) var<storage, read> coef: array<vec4f>;' : ''}
const DIR = ${dir};
const E = vec3i(${dir === 0 ? 1 : 0}, ${dir === 1 ? 1 : 0}, ${dir === 2 ? 1 : 0});
const EPS = 1e-4;

fn phiC(c: vec3i) -> f32 { return src[idx(clamp(c, vec3i(0), IDIMS - 1))]; }
fn phi0(c: vec3i) -> f32 { if (!inside(c)) { return 0.0; } return src[idx(c)]; }
fn lncosh(z: f32) -> f32 { let a = abs(z); return a + log(1.0 + exp(-2.0 * a)) - 0.6931472; }

// Water volume that leaves cell u when a fraction s of its width is swept out
// through its upper (plus) or lower face along DIR.
fn part(u: vec3i, s: f32, plus: bool) -> f32 {
  if (s <= 0.0 || !inside(u)) { return 0.0; }
  let f = src[idx(u)];
  let fm = phiC(u - E); let fp = phiC(u + E);
  if (f < EPS || f > 1.0 - EPS || (fp - f) * (f - fm) <= 0.0) { return f * s; }
  let n = vec3f(phiC(u + vec3i(1, 0, 0)) - phiC(u - vec3i(1, 0, 0)), phiC(u + vec3i(0, 1, 0)) - phiC(u - vec3i(0, 1, 0)), phiC(u + vec3i(0, 0, 1)) - phiC(u - vec3i(0, 0, 1)));
  let bt = 2.3 * abs(n[DIR]) / max(length(n), 1e-12) + 0.01;
  let gam = sign(fp - fm);
  let K = bt * (2.0 * f - 1.0) / gam;
  let xt = log((exp(bt) - exp(K)) / (exp(K) - exp(-bt))) / (2.0 * bt);
  var v: f32;
  if (plus) { v = 0.5 * (s + gam / bt * (lncosh(bt * (1.0 - xt)) - lncosh(bt * (1.0 - s - xt)))); }
  else { v = 0.5 * (s + gam / bt * (lncosh(bt * (s - xt)) - lncosh(bt * xt))); }
  return clamp(v, max(0.0, f - (1.0 - s)), min(s, f));
}
fn courant(c: vec3i) -> f32 {
  if (c[DIR] <= 0 || c[DIR] >= IDIMS[DIR]) { return 0.0; }
  return clamp(vel[idx(c)][DIR] * P.thincC, -2.9, 2.9);
}
// Signed water volume crossing the lower face of cell c, in cell volumes.
fn flux(c: vec3i) -> f32 {
  let cn = courant(c);
  var acc = 0.0;
  if (cn > 0.0) {
    let n = i32(floor(cn)); var u = c - E;
    for (var m = 0; m < n; m++) { acc += phi0(u); u -= E; }
    return acc + part(u, cn - f32(n), true);
  }
  let a = -cn; let n = i32(floor(a)); var u = c;
  for (var m = 0; m < n; m++) { acc += phi0(u); u += E; }
  return -(acc + part(u, a - f32(n), false));
}
` + CELL + /* wgsl */ `
  let f0 = src[i];
  // The compression term uses one indicator for all three passes of a step,
  // so the three terms sum to (indicator * div u), which is zero in the cells
  // the pressure solve covered. It is off elsewhere, so volume is conserved.
  var ind: f32;
  ${first ? 'ind = step(0.5, f0) * step(coef[i].w, 2.5); flag[i] = ind;' : 'ind = flag[i];'}
  var f = f0 + flux(c) - flux(c + E) + ind * (courant(c + E) - courant(c));
  ${last && clampPhi ? 'f = clamp(f, 0.0, 1.0);' : ''}
  dst[i] = f;
}
`;

// ---- open air flood fill ---------------------------------------------------
// Air (phi < 0.5) connected to the top of the domain. The grid is packed 32
// cells along x per word, so a pass moves a whole word of marks at a time.
//   pack:  air mask words, and the total water volume
//   init:  marks air reached straight down from the top
//   xfill: spreads marks along x through air (Kogge-Stone fill, carried
//          across the words of a row)
//   scan:  spreads marks along y or z in both directions
const floodHead = (g) => /* wgsl */ `
const WX = ${g.nx / 32};
const NY = ${g.ny};
const NZ = ${g.nz};
fn widx(w: i32, y: i32, z: i32) -> i32 { return w + WX * (y + NY * z); }
`;
const floodPackWgsl = (g) => floodHead(g) + /* wgsl */ `
@group(0) @binding(0) var<storage, read> phi: array<f32>;
@group(0) @binding(1) var<storage, read_write> air: array<u32>;
@group(0) @binding(2) var<storage, read_write> vol: atomic<u32>;
@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let c = vec3i(gid);
  if (c.x >= WX || c.y >= NY || c.z >= NZ) { return; }
  let base = 32 * c.x + ${g.nx} * (c.y + NY * c.z);
  var m = 0u; var sum = 0.0;
  for (var b = 0; b < 32; b++) { let f = phi[base + b]; sum += f; m |= u32(f < 0.5) << u32(b); }
  air[widx(c.x, c.y, c.z)] = m;
  // Total water volume in cells, in units of 1/1024 cell.
  atomicAdd(&vol, u32(sum * 1024.0 + 0.5));
}
`;
const floodInitWgsl = (g) => floodHead(g) + /* wgsl */ `
@group(0) @binding(0) var<storage, read> air: array<u32>;
@group(0) @binding(1) var<storage, read_write> open: array<u32>;
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let w = i32(gid.x); let z = i32(gid.y);
  if (w >= WX || z >= NZ) { return; }
  var o = 0xffffffffu;
  for (var y = NY - 1; y >= 0; y--) { let i = widx(w, y, z); o &= air[i]; open[i] = o; }
}
`;
const floodXWgsl = (g) => floodHead(g) + /* wgsl */ `
@group(0) @binding(0) var<storage, read> air: array<u32>;
@group(0) @binding(1) var<storage, read_write> open: array<u32>;
fn up(o: u32, a: u32) -> u32 {
  var q = o & a; var p = a;
  q |= p & (q << 1u); p &= p << 1u;
  q |= p & (q << 2u); p &= p << 2u;
  q |= p & (q << 4u); p &= p << 4u;
  q |= p & (q << 8u); p &= p << 8u;
  q |= p & (q << 16u);
  return q;
}
fn down(o: u32, a: u32) -> u32 {
  var q = o & a; var p = a;
  q |= p & (q >> 1u); p &= p >> 1u;
  q |= p & (q >> 2u); p &= p >> 2u;
  q |= p & (q >> 4u); p &= p >> 4u;
  q |= p & (q >> 8u); p &= p >> 8u;
  q |= p & (q >> 16u);
  return q;
}
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let y = i32(gid.x); let z = i32(gid.y);
  if (y >= NY || z >= NZ) { return; }
  var carry = 0u;
  for (var w = 0; w < WX; w++) {
    let i = widx(w, y, z); let a = air[i];
    let o = up(open[i] | carry, a);
    open[i] = o; carry = o >> 31u;
  }
  carry = 0u;
  for (var w = WX - 1; w >= 0; w--) {
    let i = widx(w, y, z); let a = air[i];
    let o = down(open[i] | (carry << 31u), a);
    open[i] = o; carry = o & 1u;
  }
}
`;
const floodScanWgsl = (g, dir) => floodHead(g) + /* wgsl */ `
@group(0) @binding(0) var<storage, read> air: array<u32>;
@group(0) @binding(1) var<storage, read_write> open: array<u32>;
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let w = i32(gid.x); let t = i32(gid.y);
  if (w >= WX || t >= ${dir === 1 ? 'NZ' : 'NY'}) { return; }
  let n = ${dir === 1 ? 'NY' : 'NZ'};
  var prev = 0u;
  for (var s = 0; s < n; s++) {
    let i = ${dir === 1 ? 'widx(w, s, t)' : 'widx(w, t, s)'};
    let o = open[i] | (prev & air[i]); open[i] = o; prev = o;
  }
  prev = 0u;
  for (var s = n - 1; s >= 0; s--) {
    let i = ${dir === 1 ? 'widx(w, s, t)' : 'widx(w, t, s)'};
    let o = open[i] | (prev & air[i]); open[i] = o; prev = o;
  }
}
`;

// ---- face coefficients, gravity, body faces --------------------------------
// Cell classes: 0 air (closed), 1 water, 2 open air that holds some water,
// 3 open air held at p = 0, 4 no open face (inside a body).
const BODY_AT = /* wgsl */ `
// Open area fraction of a face centred at world position x, and the velocity
// of the body that covers the rest of it.
fn solid(x: vec3f) -> vec4f {
  var a = 1.0; var v = vec3f(0.0);
  for (var b = 0u; b < P.nBodies; b++) {
    var s = clamp(0.5 + (length(x - bodies[b].pos) - bodies[b].radius) * INV_DX, 0.0, 1.0);
    if (s < 0.05) { s = 0.0; }
    if (s < a) { a = s; v = bodies[b].vel; }
  }
  return vec4f(a, v);
}
`;
const coefWgsl = (g) => head(g) + /* wgsl */ `
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> phi: array<f32>;
@group(0) @binding(2) var<storage, read> open: array<u32>;
@group(0) @binding(3) var<storage, read> velIn: array<vec4f>;
@group(0) @binding(4) var<storage, read> bodies: array<Body, ${MAX_BODIES}>;
@group(0) @binding(5) var<storage, read_write> coef: array<vec4f>;
@group(0) @binding(6) var<storage, read_write> velOut: array<vec4f>;
fn isOpen(c: vec3i) -> bool { return ((open[(c.x >> 5u) + ${g.nx / 32} * (c.y + ${g.ny} * c.z)] >> u32(c.x & 31)) & 1u) == 1u; }
` + BODY_AT + CELL + /* wgsl */ `
  let f0 = phi[i];
  let open0 = isOpen(c);
  let pin0 = open0 && f0 < PIN_EPS;
  var w = velIn[i];
  var o = vec4f(0.0);
  var sumOpen = 0.0;
  for (var d = 0; d < 3; d++) {
    var xf = (vec3f(c) + 0.5) * DX;
    if (c[d] < IDIMS[d] - 1) { var xp = xf; xp[d] += 0.5 * DX; sumOpen += solid(xp).x; }
    if (c[d] == 0) { w[d] = 0.0; continue; }
    xf[d] -= 0.5 * DX;
    let nb = i - STR[d];
    let fn_ = phi[nb];
    let s = solid(xf);
    o[d] = s.x / mix(P.rhoA, P.rhoW, clamp(0.5 * (f0 + fn_), 0.0, 1.0));
    sumOpen += s.x;
    var u = w[d];
    if (d == 1 && !(pin0 && isOpen(c - unit(d)) && fn_ < PIN_EPS)) { u -= P.g * P.dt; }
    w[d] = s.x * u + (1.0 - s.x) * s.yzw[d];
  }
  var cls = 0.0;
  if (sumOpen == 0.0) { cls = 4.0; } else if (pin0) { cls = 3.0; } else if (open0) { cls = 2.0; } else if (f0 >= 0.5) { cls = 1.0; }
  o.w = cls;
  coef[i] = o;
  velOut[i] = w;
}
`;

// Right-hand side: minus the divergence of the transported velocity.
// Transport and the unfinished pressure solve lose or gain a little water in
// violent motion (0.02% per plunge, up to 0.5% per second while the ball is
// thrashed at 3 m/s). To cancel that drift the water is
// given a uniform expansion rate proportional to the missing volume, at most
// 1% per second.
const rhsWgsl = (g) => head(g) + /* wgsl */ `
@group(0) @binding(0) var<storage, read> vel: array<vec4f>;
@group(0) @binding(1) var<storage, read> coef: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> rhs: array<f32>;
@group(0) @binding(3) var<storage, read_write> p: array<f32>;
@group(0) @binding(4) var<uniform> P: Params;
@group(0) @binding(5) var<storage, read_write> vol: atomic<u32>;
` + CELL + /* wgsl */ `
  if (coef[i].w > 2.5) { rhs[i] = 0.0; p[i] = 0.0; return; }
  let total = f32(atomicLoad(&vol)) / 1024.0;
  let rate = clamp(P.volGain * (P.volTarget - total) / max(P.volTarget, 1.0), -0.01, 0.01);
  let src = select(0.0, rate * DX, abs(coef[i].w - 1.0) < 0.5);
  let v = vel[i];
  var div = -(v.x + v.y + v.z);
  if (c.x < IDIMS.x - 1) { div += vel[i + STR.x].x; }
  if (c.y < IDIMS.y - 1) { div += vel[i + STR.y].y; }
  if (c.z < IDIMS.z - 1) { div += vel[i + STR.z].z; }
  rhs[i] = src - div;
}
`;

const projectWgsl = (g) => head(g) + /* wgsl */ `
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> p: array<f32>;
@group(0) @binding(2) var<storage, read> coef: array<vec4f>;
@group(0) @binding(3) var<storage, read> phi: array<f32>;
@group(0) @binding(4) var<storage, read_write> vel: array<vec4f>;
@group(0) @binding(5) var momTex: texture_storage_3d<rgba16float, write>;
@group(0) @binding(6) var rhoTex: texture_storage_3d<rgba16float, write>;
` + CELL + /* wgsl */ `
  var w = vel[i];
  let cf = coef[i];
  let f0 = phi[i];
  var rho = vec3f(mix(P.rhoA, P.rhoW, clamp(f0, 0.0, 1.0)));
  for (var d = 0; d < 3; d++) {
    if (c[d] == 0) { w[d] = 0.0; continue; }
    let nb = i - STR[d];
    w[d] = clamp(w[d] - cf[d] * (p[i] - p[nb]), -P.vmax, P.vmax);
    rho[d] = mix(P.rhoA, P.rhoW, clamp(0.5 * (f0 + phi[nb]), 0.0, 1.0));
  }
  w.w = 0.0;
  vel[i] = w;
  textureStore(momTex, c, vec4f(rho * w.xyz, 0.0));
  textureStore(rhoTex, c, vec4f(rho, 0.0));
}
`;

// ---- multigrid -------------------------------------------------------------
const smoothFineWgsl = (g, color) => head(g) + /* wgsl */ `
@group(0) @binding(0) var<storage, read> coef: array<vec4f>;
@group(0) @binding(1) var<storage, read> rhs: array<f32>;
@group(0) @binding(2) var<storage, read_write> p: array<f32>;
` + CELL + /* wgsl */ `
  if (((c.x + c.y + c.z) & 1) != ${color}) { return; }
  let cf = coef[i];
  if (cf.w > 2.5) { return; }
  var s = 0.0; var dg = 0.0;
  if (c.x > 0) { s += cf.x * p[i - STR.x]; dg += cf.x; }
  if (c.y > 0) { s += cf.y * p[i - STR.y]; dg += cf.y; }
  if (c.z > 0) { s += cf.z * p[i - STR.z]; dg += cf.z; }
  if (c.x < IDIMS.x - 1) { let k = coef[i + STR.x].x; s += k * p[i + STR.x]; dg += k; }
  if (c.y < IDIMS.y - 1) { let k = coef[i + STR.y].y; s += k * p[i + STR.y]; dg += k; }
  if (c.z < IDIMS.z - 1) { let k = coef[i + STR.z].z; s += k * p[i + STR.z]; dg += k; }
  if (dg > 0.0) { p[i] = (rhs[i] + s) / dg; }
}
`;

// Coarse level operator: 16 floats per cell.
//   [0] coupling between the cell's air and water unknowns
//   [1], [2] coupling of air and water to cells held at p = 0
//   [4 + 4d ..] coupling across the lower face in direction d:
//               air-air, air-water, water-air, water-water (this cell first)
const coarseHead = (L, name = 'C') => /* wgsl */ `
const CN = vec3i(${L.nx}, ${L.ny}, ${L.nz});
const CSTR = vec3i(1, ${L.nx}, ${L.nx * L.ny});
fn cix(c: vec3i) -> i32 { return c.x + ${L.nx} * (c.y + ${L.ny} * c.z); }
// Diagonal for air and water, and the coupling between them.
fn diag(c: vec3i) -> vec3f {
  let ci = cix(c); let b = 16 * ci;
  let g = ${name}[b];
  var d = vec2f(${name}[b + 1] + g, ${name}[b + 2] + g);
  for (var e = 0; e < 3; e++) {
    let o = b + 4 + 4 * e;
    d += vec2f(${name}[o] + ${name}[o + 1], ${name}[o + 2] + ${name}[o + 3]);
    if (c[e] < CN[e] - 1) {
      let q = 16 * (ci + CSTR[e]) + 4 + 4 * e;
      d += vec2f(${name}[q] + ${name}[q + 2], ${name}[q + 1] + ${name}[q + 3]);
    }
  }
  return vec3f(d, g);
}
fn solve2(r: vec2f, d: vec3f) -> vec2f {
  if (d.x <= 0.0 && d.y <= 0.0) { return vec2f(0.0); }
  if (d.x <= 0.0) { return vec2f(0.0, r.y / d.y); }
  if (d.y <= 0.0) { return vec2f(r.x / d.x, 0.0); }
  let det = d.x * d.y - d.z * d.z;
  if (det <= 1e-6 * d.x * d.y) { return vec2f(r.x / d.x, r.y / d.y); }
  return vec2f(d.y * r.x + d.z * r.y, d.z * r.x + d.x * r.y) / det;
}
`;
// Sum of coupling times neighbour value, reading values from array X (offset OFF).
const offdFn = (X, off = '0', name = 'C') => /* wgsl */ `
fn offd(c: vec3i) -> vec2f {
  let ci = cix(c); let b = 16 * ci;
  var t = vec2f(0.0);
  for (var e = 0; e < 3; e++) {
    if (c[e] > 0) {
      let o = b + 4 + 4 * e; let v = ${X}[${off} + ci - CSTR[e]];
      t += vec2f(${name}[o] * v.x + ${name}[o + 1] * v.y, ${name}[o + 2] * v.x + ${name}[o + 3] * v.y);
    }
    if (c[e] < CN[e] - 1) {
      let q = 16 * (ci + CSTR[e]) + 4 + 4 * e; let v = ${X}[${off} + ci + CSTR[e]];
      t += vec2f(${name}[q] * v.x + ${name}[q + 2] * v.y, ${name}[q + 1] * v.x + ${name}[q + 3] * v.y);
    }
  }
  return t;
}
`;
const COARSE_CELL = /* wgsl */ `
@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let c = vec3i(gid);
  if (any(c >= CN)) { return; }
  let ci = cix(c);
`;

const build1Wgsl = (g, L) => head(g) + /* wgsl */ `
@group(0) @binding(0) var<storage, read> coef: array<vec4f>;
@group(0) @binding(1) var<storage, read_write> C: array<f32>;
const CN = vec3i(${L.nx}, ${L.ny}, ${L.nz});
fn cix(c: vec3i) -> i32 { return c.x + ${L.nx} * (c.y + ${L.ny} * c.z); }
` + COARSE_CELL + /* wgsl */ `
  var g = 0.0; var gr = vec2f(0.0);
  var F: array<vec4f, 3>;
  for (var o = 0; o < 8; o++) {
    let off = vec3i(o & 1, (o >> 1) & 1, o >> 2);
    let f = 2 * c + off; let i = idx(f);
    let me = coef[i]; let cl = i32(me.w + 0.5);
    if (cl > 1) { continue; }
    for (var d = 0; d < 3; d++) {
      if (f[d] > 0) {
        let w = me[d]; let cq = i32(coef[i - STR[d]].w + 0.5);
        if (w > 0.0) {
          if (cq > 1) { gr[cl] += w; }
          else if (off[d] == 1) { if (cq != cl) { g += 0.5 * w; } }
          else { F[d][cl * 2 + cq] += 0.5 * w; }
        }
      }
      if (f[d] < IDIMS[d] - 1) {
        let nq = coef[i + STR[d]]; let w = nq[d]; let cq = i32(nq.w + 0.5);
        if (w > 0.0) {
          if (cq > 1) { gr[cl] += w; }
          else if (off[d] == 0 && cq != cl) { g += 0.5 * w; }
        }
      }
    }
  }
  let b = 16 * ci;
  C[b] = g; C[b + 1] = gr.x; C[b + 2] = gr.y; C[b + 3] = 0.0;
  for (var d = 0; d < 3; d++) { for (var k = 0; k < 4; k++) { C[b + 4 + 4 * d + k] = F[d][k]; } }
}
`;
const buildNWgsl = (Lf, L) => /* wgsl */ `
@group(0) @binding(0) var<storage, read> Cf: array<f32>;
@group(0) @binding(1) var<storage, read_write> C: array<f32>;
const CN = vec3i(${L.nx}, ${L.ny}, ${L.nz});
fn cix(c: vec3i) -> i32 { return c.x + ${L.nx} * (c.y + ${L.ny} * c.z); }
fn fix(c: vec3i) -> i32 { return c.x + ${Lf.nx} * (c.y + ${Lf.ny} * c.z); }
` + COARSE_CELL + /* wgsl */ `
  var g = 0.0; var gr = vec2f(0.0);
  var F: array<vec4f, 3>;
  for (var o = 0; o < 8; o++) {
    let off = vec3i(o & 1, (o >> 1) & 1, o >> 2);
    let b = 16 * fix(2 * c + off);
    g += Cf[b]; gr += vec2f(Cf[b + 1], Cf[b + 2]);
    for (var d = 0; d < 3; d++) {
      let k = b + 4 + 4 * d;
      if (off[d] == 1) { g += Cf[k + 1] + Cf[k + 2]; }
      else { F[d] += 0.5 * vec4f(Cf[k], Cf[k + 1], Cf[k + 2], Cf[k + 3]); }
    }
  }
  let b = 16 * ci;
  C[b] = g; C[b + 1] = gr.x; C[b + 2] = gr.y; C[b + 3] = 0.0;
  for (var d = 0; d < 3; d++) { for (var k = 0; k < 4; k++) { C[b + 4 + 4 * d + k] = F[d][k]; } }
}
`;
const smoothCoarseWgsl = (L, color) => /* wgsl */ `
@group(0) @binding(0) var<storage, read> C: array<f32>;
@group(0) @binding(1) var<storage, read> f: array<vec2f>;
@group(0) @binding(2) var<storage, read_write> x: array<vec2f>;
` + coarseHead(L) + offdFn('x') + COARSE_CELL + /* wgsl */ `
  if (((c.x + c.y + c.z) & 1) != ${color}) { return; }
  x[ci] = solve2(f[ci] + offd(c), diag(c));
}
`;
const restrictFineWgsl = (g, L) => head(g) + /* wgsl */ `
@group(0) @binding(0) var<storage, read> coef: array<vec4f>;
@group(0) @binding(1) var<storage, read> rhs: array<f32>;
@group(0) @binding(2) var<storage, read> p: array<f32>;
@group(0) @binding(3) var<storage, read_write> fc: array<vec2f>;
@group(0) @binding(4) var<storage, read_write> xc: array<vec2f>;
const CN = vec3i(${L.nx}, ${L.ny}, ${L.nz});
fn cix(c: vec3i) -> i32 { return c.x + ${L.nx} * (c.y + ${L.ny} * c.z); }
` + COARSE_CELL + /* wgsl */ `
  var acc = vec2f(0.0);
  for (var o = 0; o < 8; o++) {
    let q = 2 * c + vec3i(o & 1, (o >> 1) & 1, o >> 2); let i = idx(q);
    let cf = coef[i]; let cl = i32(cf.w + 0.5);
    if (cl > 1) { continue; }
    var s = 0.0; var dg = 0.0;
    if (q.x > 0) { s += cf.x * p[i - STR.x]; dg += cf.x; }
    if (q.y > 0) { s += cf.y * p[i - STR.y]; dg += cf.y; }
    if (q.z > 0) { s += cf.z * p[i - STR.z]; dg += cf.z; }
    if (q.x < IDIMS.x - 1) { let k = coef[i + STR.x].x; s += k * p[i + STR.x]; dg += k; }
    if (q.y < IDIMS.y - 1) { let k = coef[i + STR.y].y; s += k * p[i + STR.y]; dg += k; }
    if (q.z < IDIMS.z - 1) { let k = coef[i + STR.z].z; s += k * p[i + STR.z]; dg += k; }
    acc[cl] += rhs[i] - (dg * p[i] - s);
  }
  fc[ci] = acc;
  xc[ci] = vec2f(0.0);
}
`;
const restrictCoarseWgsl = (Lf, L) => /* wgsl */ `
@group(0) @binding(0) var<storage, read> Cf: array<f32>;
@group(0) @binding(1) var<storage, read> ff: array<vec2f>;
@group(0) @binding(2) var<storage, read> xf: array<vec2f>;
@group(0) @binding(3) var<storage, read_write> fc: array<vec2f>;
@group(0) @binding(4) var<storage, read_write> xc: array<vec2f>;
` + coarseHead(Lf, 'Cf') + offdFn('xf', '0', 'Cf') + /* wgsl */ `
const PN = vec3i(${L.nx}, ${L.ny}, ${L.nz});
@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let pc = vec3i(gid);
  if (any(pc >= PN)) { return; }
  var acc = vec2f(0.0);
  for (var o = 0; o < 8; o++) {
    let c = 2 * pc + vec3i(o & 1, (o >> 1) & 1, o >> 2); let ci = cix(c);
    let d = diag(c); let v = xf[ci]; let t = offd(c);
    acc += ff[ci] - vec2f(d.x * v.x - d.z * v.y - t.x, d.y * v.y - d.z * v.x - t.y);
  }
  let pi = pc.x + ${L.nx} * (pc.y + ${L.ny} * pc.z);
  fc[pi] = acc;
  xc[pi] = vec2f(0.0);
}
`;
const prolongFineWgsl = (g, L) => head(g) + /* wgsl */ `
@group(0) @binding(0) var<storage, read> coef: array<vec4f>;
@group(0) @binding(1) var<storage, read> xc: array<vec2f>;
@group(0) @binding(2) var<storage, read_write> p: array<f32>;
` + CELL + /* wgsl */ `
  let cl = i32(coef[i].w + 0.5);
  if (cl > 1) { return; }
  let h = c / 2;
  p[i] += xc[h.x + ${L.nx} * (h.y + ${L.ny} * h.z)][cl];
}
`;
const prolongCoarseWgsl = (Lf, L) => /* wgsl */ `
@group(0) @binding(0) var<storage, read> xc: array<vec2f>;
@group(0) @binding(1) var<storage, read_write> xf: array<vec2f>;
const CN = vec3i(${Lf.nx}, ${Lf.ny}, ${Lf.nz});
fn cix(c: vec3i) -> i32 { return c.x + ${Lf.nx} * (c.y + ${Lf.ny} * c.z); }
` + COARSE_CELL + /* wgsl */ `
  let h = c / 2;
  xf[ci] += xc[h.x + ${L.nx} * (h.y + ${L.ny} * h.z)];
}
`;
// Conjugate gradients on the coarsest level, in one workgroup. S holds the
// residual, the search direction, a work vector and the diagonal.
const cgWgsl = (L, iters) => {
  const n = L.nx * L.ny * L.nz;
  return /* wgsl */ `
@group(0) @binding(0) var<storage, read> C: array<f32>;
@group(0) @binding(1) var<storage, read> f: array<vec2f>;
@group(0) @binding(2) var<storage, read_write> x: array<vec2f>;
@group(0) @binding(3) var<storage, read_write> S: array<vec2f>;
const NC = ${n};
` + coarseHead(L) + offdFn('S', 'NC') + /* wgsl */ `
var<workgroup> part: array<f32, 256>;
var<workgroup> sA: f32;
var<workgroup> sB: f32;
fn cell(i: i32) -> vec3i { return vec3i(i % ${L.nx}, (i / ${L.nx}) % ${L.ny}, i / ${L.nx * L.ny}); }
fn pre(r: vec2f, d: vec2f) -> vec2f { return vec2f(select(0.0, r.x / d.x, d.x > 0.0), select(0.0, r.y / d.y, d.y > 0.0)); }
fn total() -> f32 { var s = 0.0; for (var k = 0; k < 256; k++) { s += part[k]; } return s; }

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) t: u32) {
  var acc = 0.0;
  for (var i = i32(t); i < NC; i += 256) {
    let d = diag(cell(i)); let r = f[i]; let z = pre(r, d.xy);
    x[i] = vec2f(0.0); S[i] = r; S[3 * NC + i] = d.xy; S[NC + i] = z;
    acc += dot(r, z);
  }
  part[t] = acc;
  workgroupBarrier(); storageBarrier();
  if (t == 0u) { sA = total(); }
  workgroupBarrier();
  for (var it = 0; it < ${iters}; it++) {
    acc = 0.0;
    for (var i = i32(t); i < NC; i += 256) {
      let c = cell(i); let d = S[3 * NC + i]; let g = C[16 * i]; let pv = S[NC + i]; let o = offd(c);
      let ap = vec2f(d.x * pv.x - g * pv.y - o.x, d.y * pv.y - g * pv.x - o.y);
      S[2 * NC + i] = ap;
      acc += dot(pv, ap);
    }
    part[t] = acc;
    workgroupBarrier(); storageBarrier();
    if (t == 0u) { let s = total(); sB = select(0.0, sA / s, s > 1e-30); }
    workgroupBarrier();
    let alpha = sB;
    acc = 0.0;
    for (var i = i32(t); i < NC; i += 256) {
      x[i] += alpha * S[NC + i];
      let r = S[i] - alpha * S[2 * NC + i];
      let z = pre(r, S[3 * NC + i]);
      S[i] = r; S[2 * NC + i] = z;
      acc += dot(r, z);
    }
    part[t] = acc;
    workgroupBarrier(); storageBarrier();
    if (t == 0u) { let s = total(); sB = select(0.0, s / sA, sA > 1e-30); sA = s; }
    workgroupBarrier();
    let beta = sB;
    for (var i = i32(t); i < NC; i += 256) { S[NC + i] = S[2 * NC + i] + beta * S[NC + i]; }
    storageBarrier(); workgroupBarrier();
  }
}
`;
};

// ---- rigid bodies ----------------------------------------------------------
const bodyWgsl = (g, span) => head(g) + /* wgsl */ `
struct Control {
  target_pos: vec3f, grab: f32,
  reset_pos: vec3f, reset: f32,
  k_spring: f32, c_spring: f32, max_force: f32, pad: f32,   // pad: speed limit
};
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> p: array<f32>;
@group(0) @binding(2) var<storage, read> phi: array<f32>;
@group(0) @binding(3) var<uniform> ctl: array<Control, ${MAX_BODIES}>;
@group(0) @binding(4) var<storage, read_write> bodies: array<Body, ${MAX_BODIES}>;
@group(0) @binding(5) var<storage, read_write> vol: atomic<u32>;
const SPAN = ${span};
var<workgroup> pf: array<vec4f, 256>;
var<workgroup> pw: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let bi = wg.x;
  // First pass of a step: restart the water volume count.
  if (bi == 0u && t == 0u) { atomicStore(&vol, 0u); }
  let B = bodies[bi];
  let lo = vec3i(floor((B.pos - B.radius) * INV_DX)) - 1;
  var F = vec3f(0.0); var wsum = 0.0; var wet = 0.0;
  for (var n = i32(t); n < SPAN * SPAN * SPAN; n += 256) {
    let c = lo + vec3i(n % SPAN, (n / SPAN) % SPAN, n / (SPAN * SPAN));
    if (!inside(c)) { continue; }
    let xc = (vec3f(c) + 0.5) * DX;
    var da = vec3f(0.0);
    for (var d = 0; d < 3; d++) {
      var xm = xc; xm[d] -= 0.5 * DX; var xp = xc; xp[d] += 0.5 * DX;
      var am = clamp(0.5 + (length(xm - B.pos) - B.radius) * INV_DX, 0.0, 1.0);
      var ap = clamp(0.5 + (length(xp - B.pos) - B.radius) * INV_DX, 0.0, 1.0);
      if (am < 0.05) { am = 0.0; }
      if (ap < 0.05) { ap = 0.0; }
      da[d] = am - ap;
    }
    // Pressure acts on the closed part of each face of the cell.
    F += p[idx(c)] * da;
    let w = abs(da.x) + abs(da.y) + abs(da.z);
    if (w > 0.0) {
      let q = vec3i(floor((xc + normalize(xc - B.pos) * 1.5 * DX) * INV_DX));
      wsum += w; wet += w * phi[idx(clamp(q, vec3i(0), IDIMS - 1))];
    }
  }
  pf[t] = vec4f(F, wsum); pw[t] = wet;
  workgroupBarrier();
  if (t != 0u) { return; }
  var S = vec4f(0.0); var W = 0.0;
  for (var k = 0; k < 256; k++) { S += pf[k]; W += pw[k]; }
  let C = ctl[bi];
  var nb = B;
  if (C.reset > 0.5) {
    nb.pos = C.reset_pos; nb.vel = vec3f(0.0); nb.acc = vec3f(0.0); nb.force = vec3f(0.0);
    if (bi < P.nBodies) { bodies[bi] = nb; }
    return;
  }
  // The solver stores pressure times dt / dx.
  let Fp = S.xyz * DX * DX * DX / P.dt;
  let wetFrac = W / max(S.w, 1e-6);
  let vol = 4.18879 * B.radius * B.radius * B.radius;
  var Ft = Fp + vec3f(0.0, -B.mass * P.g, 0.0);
  if (C.grab > 0.5) {
    var Fs = C.k_spring * (C.target_pos - B.pos) - C.c_spring * B.vel;
    let m = length(Fs);
    if (m > C.max_force) { Fs *= C.max_force / m; }
    Ft += Fs;
  }
  // The pressure force already contains the reaction to last step's
  // acceleration. Adding the same added mass on both sides keeps the explicit
  // coupling stable for bodies lighter than the water they displace.
  let mAdd = P.ca * P.rhoW * vol * wetFrac;
  let acc = (Ft + mAdd * B.acc) / (B.mass + mAdd);
  // The position moves with the velocity the fluid was solved with, so the
  // water displaced on the grid matches the motion of the body.
  nb.pos = B.pos + B.vel * P.dt;
  nb.vel = B.vel + acc * P.dt;
  let sp = length(nb.vel);
  if (sp > C.pad) { nb.vel *= C.pad / sp; }
  // Walls: slow down to arrive exactly at the wall, then stay (inelastic).
  let lim = DIMS * DX;
  for (var d = 0; d < 3; d++) {
    let a = B.radius + DX; let b = lim[d] - B.radius - DX;
    nb.vel[d] = clamp(nb.vel[d], (a - nb.pos[d]) / P.dt, (b - nb.pos[d]) / P.dt);
  }
  nb.acc = acc;
  nb.force = Fp; nb.wet = wetFrac;
  if (bi < P.nBodies) { bodies[bi] = nb; }
}
`;

// ---- field for rendering ----------------------------------------------------
// Volume fraction smoothed with a (1 c 1)/(c + 2) kernel per axis. A larger c
// keeps smaller bubbles and drops above the 0.5 level: with c = 6 a pocket two
// cells wide survives, with c = 2 it needs three. The inside of a body holds
// placeholder air in the solver, so cells inside or cut by a body take the
// value found 1.5 cells outside its surface instead.
const fieldWgsl = (g, centre) => head(g) + /* wgsl */ `
const WC = ${fl(centre)};
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> phi: array<f32>;
@group(0) @binding(2) var<storage, read> bodies: array<Body, ${MAX_BODIES}>;
@group(0) @binding(3) var fieldTex: texture_storage_3d<rgba16float, write>;
fn phiAt(c0: vec3i) -> f32 {
  var q = clamp(c0, vec3i(0), IDIMS - 1);
  let x = (vec3f(q) + 0.5) * DX;
  for (var b = 0u; b < P.nBodies; b++) {
    let B = bodies[b];
    let r = x - B.pos; let l = length(r);
    if (l - B.radius < DX) {
      let xo = B.pos + r / max(l, 1e-5) * (B.radius + 1.5 * DX);
      q = clamp(vec3i(floor(xo * INV_DX)), vec3i(0), IDIMS - 1);
    }
  }
  return phi[idx(q)];
}
` + CELL + /* wgsl */ `
  var s = 0.0;
  for (var dz = -1; dz <= 1; dz++) { for (var dy = -1; dy <= 1; dy++) { for (var dx = -1; dx <= 1; dx++) {
    let o = vec3i(dx, dy, dz);
    let w = select(vec3f(1.0), vec3f(WC), o == vec3i(0));
    s += w.x * w.y * w.z * phiAt(c + o);
  } } }
  let norm = (WC + 2.0) * (WC + 2.0) * (WC + 2.0);
  textureStore(fieldTex, c, vec4f(s / norm, 0.0, 0.0, 0.0));
}
`;

export const QUALITY_GRIDS = {
  low: { nx: 64, ny: 40, nz: 32, thinc: 2 },
  medium: { nx: 96, ny: 56, nz: 48, thinc: 3 },
  high: { nx: 128, ny: 80, nz: 64, thinc: 4 },
};

export class Fluid {
  constructor(device, opts = {}) {
    const o = this.opts = {
      nx: 64, ny: 40, nz: 32, lx: 0.96, depth: 0.26,
      dt: 1 / 120, g: 9.81, rhoW: 998, rhoA: 1.2, ca: 0.5,
      thinc: 2, cycles: 2, smooth: 2, cgIters: 24, bottomCells: 1300, volGain: 1, fieldCentre: 6, nBodies: 1, maxRadius: 0.06, ...opts,
    };
    this.device = device;
    const g = this.grid = { nx: o.nx, ny: o.ny, nz: o.nz, dx: o.lx / o.nx };
    this.size = [g.nx * g.dx, g.ny * g.dx, g.nz * g.dx];
    this.n = g.nx * g.ny * g.nz;
    this.nBodies = Math.min(o.nBodies, MAX_BODIES);
    this.thincParity = 0;
    this.phiCur = 0;

    const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
    const buf = (bytes, usage = S) => device.createBuffer({ size: Math.ceil(bytes / 4) * 4, usage });
    const n = this.n;
    this.vel = [buf(n * 16), buf(n * 16)];
    this.phi = [buf(n * 4), buf(n * 4)];
    this.flag = buf(n * 4);
    const words = (g.nx / 32) * g.ny * g.nz;
    this.open = buf(words * 4); this.air = buf(words * 4);
    this.coef = buf(n * 16);
    this.p = buf(n * 4);
    this.rhs = buf(n * 4);
    this.bodyBuf = buf(MAX_BODIES * BODY_FLOATS * 4);
    this.paramBuf = buf(48, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
    this.volBuf = buf(16);
    this.volTarget = 0;
    this.ctlBuf = buf(MAX_BODIES * 48, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
    const tex = () => device.createTexture({
      size: [g.nx, g.ny, g.nz], dimension: '3d', format: 'rgba16float',
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
    });
    this.momTex = tex(); this.rhoTex = tex(); this.fieldTex = tex();
    this.sampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge', addressModeW: 'clamp-to-edge' });

    // Coarse levels.
    this.levels = [];
    let L = g;
    while (L.nx % 2 === 0 && L.ny % 2 === 0 && L.nz % 2 === 0 && (this.levels.length === 0 || L.nx * L.ny * L.nz > o.bottomCells)) {
      L = { nx: L.nx / 2, ny: L.ny / 2, nz: L.nz / 2 };
      const m = L.nx * L.ny * L.nz;
      L.C = buf(m * 64); L.f = buf(m * 8); L.x = buf(m * 8);
      this.levels.push(L);
    }
    const bottom = this.levels.at(-1);
    bottom.S = buf(bottom.nx * bottom.ny * bottom.nz * 8 * 4);

    this.bodies = new Float32Array(MAX_BODIES * BODY_FLOATS);
    this.ctl = new Float32Array(MAX_BODIES * 12);
    this.#build();
    this.writeParams();
    this.reset();
  }

  #pipe(code, label) {
    const module = this.device.createShaderModule({ code, label });
    module.getCompilationInfo().then((info) => {
      for (const m of info.messages) if (m.type === 'error') console.error(`[${label}] ${m.lineNum}:${m.linePos} ${m.message}\n${code.split('\n')[m.lineNum - 1]}`);
    });
    return this.device.createComputePipeline({ layout: 'auto', compute: { module, entryPoint: 'main' }, label });
  }
  #bind(pipeline, entries) {
    return this.device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: entries.map((r, i) => ({ binding: i, resource: r instanceof GPUBuffer ? { buffer: r } : r })),
    });
  }

  #build() {
    const g = this.grid, o = this.opts, lv = this.levels;
    const mom = this.momTex.createView(), rho = this.rhoTex.createView();
    const P = this.paramBuf;
    const cells = [Math.ceil(g.nx / 4), Math.ceil(g.ny / 4), Math.ceil(g.nz / 4)];
    const job = (pipeline, entries, count) => ({ pipeline, group: this.#bind(pipeline, entries), count });
    const J = this.jobs = {};

    const pa = this.#pipe(advectWgsl(g), 'advect');
    J.advect = job(pa, [P, mom, rho, this.sampler, this.vel[0], this.coef, this.vel[1]], cells);

    // THINC: order x y z on even steps and z y x on odd ones.
    const th = {};
    for (const [key, dir, first, last] of [['fx', 0, true, false], ['fz', 2, true, false], ['my', 1, false, false], ['lz', 2, false, true], ['lx', 0, false, true]]) {
      th[key] = this.#pipe(thincWgsl(g, dir, first, last, o.clampPhi !== false), 'thinc-' + key);
    }
    J.thinc = [0, 1].map((src) => {
      const a = this.phi[src], b = this.phi[1 - src];
      const mk = (pl, s, d) => job(pl, pl === th.fx || pl === th.fz ? [P, this.vel[0], s, this.flag, d, this.coef] : [P, this.vel[0], s, this.flag, d], cells);
      return [
        [mk(th.fx, a, b), mk(th.my, b, a), mk(th.lz, a, b)],
        [mk(th.fz, a, b), mk(th.my, b, a), mk(th.lx, a, b)],
      ];
    });

    const WX = g.nx / 32;
    const c8 = (a, b) => [Math.ceil(a / 8), Math.ceil(b / 8), 1];
    const pPack = this.#pipe(floodPackWgsl(g), 'flood-pack');
    const fInit = job(this.#pipe(floodInitWgsl(g), 'flood-init'), [this.air, this.open], c8(WX, g.nz));
    const fX = job(this.#pipe(floodXWgsl(g), 'flood-x'), [this.air, this.open], c8(g.ny, g.nz));
    const fY = job(this.#pipe(floodScanWgsl(g, 1), 'flood-y'), [this.air, this.open], c8(WX, g.nz));
    const fZ = job(this.#pipe(floodScanWgsl(g, 2), 'flood-z'), [this.air, this.open], c8(WX, g.ny));
    J.flood = [0, 1].map((k) => [job(pPack, [this.phi[k], this.air, this.volBuf], [Math.ceil(WX / 4), Math.ceil(g.ny / 4), Math.ceil(g.nz / 4)]), fInit, fX, fZ, fY, fX, fZ]);

    const pc = this.#pipe(coefWgsl(g), 'coef');
    J.coef = [0, 1].map((k) => job(pc, [P, this.phi[k], this.open, this.vel[1], this.bodyBuf, this.coef, this.vel[0]], cells));
    J.rhs = job(this.#pipe(rhsWgsl(g), 'rhs'), [this.vel[0], this.coef, this.rhs, this.p, P, this.volBuf], cells);
    const pp = this.#pipe(projectWgsl(g), 'project');
    J.project = [0, 1].map((k) => job(pp, [P, this.p, this.coef, this.phi[k], this.vel[0], mom, rho], cells));

    J.smooth0 = [0, 1].map((col) => job(this.#pipe(smoothFineWgsl(g, col), 'smooth0-' + col), [this.coef, this.rhs, this.p], cells));
    const cc = (L) => [Math.ceil(L.nx / 4), Math.ceil(L.ny / 4), Math.ceil(L.nz / 4)];
    lv.forEach((L, k) => {
      const Lf = k === 0 ? null : lv[k - 1];
      L.build = k === 0 ? job(this.#pipe(build1Wgsl(g, L), 'build1'), [this.coef, L.C], cc(L))
        : job(this.#pipe(buildNWgsl(Lf, L), 'build' + (k + 1)), [Lf.C, L.C], cc(L));
      L.restrict = k === 0 ? job(this.#pipe(restrictFineWgsl(g, L), 'restrict0'), [this.coef, this.rhs, this.p, L.f, L.x], cc(L))
        : job(this.#pipe(restrictCoarseWgsl(Lf, L), 'restrict' + k), [Lf.C, Lf.f, Lf.x, L.f, L.x], cc(L));
      L.prolong = k === 0 ? job(this.#pipe(prolongFineWgsl(g, L), 'prolong0'), [this.coef, L.x, this.p], cells)
        : job(this.#pipe(prolongCoarseWgsl(Lf, L), 'prolong' + k), [L.x, Lf.x], cc(Lf));
      if (k < lv.length - 1) L.smooth = [0, 1].map((col) => job(this.#pipe(smoothCoarseWgsl(L, col), `smooth${k + 1}-${col}`), [L.C, L.f, L.x], cc(L)));
      else L.cg = job(this.#pipe(cgWgsl(L, o.cgIters), 'cg'), [L.C, L.f, L.x, L.S], [1, 1, 1]);
    });

    const span = Math.ceil(2 * o.maxRadius / g.dx) + 3;
    J.body = job(this.#pipe(bodyWgsl(g, span), 'body'), [P, this.p, this.phi[0], this.ctlBuf, this.bodyBuf, this.volBuf], [Math.max(this.nBodies, 1), 1, 1]);
    J.bodyAlt = { ...J.body, group: this.#bind(J.body.pipeline, [P, this.p, this.phi[1], this.ctlBuf, this.bodyBuf, this.volBuf]) };
    const pf = this.#pipe(fieldWgsl(g, o.fieldCentre), 'field');
    J.field = [0, 1].map((k) => job(pf, [P, this.phi[k], this.bodyBuf, this.fieldTex.createView()], cells));
  }

  writeParams() {
    const o = this.opts, g = this.grid;
    const b = new ArrayBuffer(48), f = new Float32Array(b), u = new Uint32Array(b);
    f[0] = o.dt; f[1] = o.g; f[2] = o.rhoW; f[3] = o.rhoA;
    f[4] = o.dt / o.thinc / g.dx; f[5] = o.ca;
    f[6] = 2.9 * g.dx * o.thinc / o.dt;     // fastest speed the phi transport can follow
    u[7] = this.nBodies;
    f[8] = this.volTarget; f[9] = o.volGain;
    this.device.queue.writeBuffer(this.paramBuf, 0, b);
  }

  // Still water of the configured depth. init(x, y, z) may return another
  // volume fraction for the cell centred there.
  reset(init) {
    const g = this.grid, o = this.opts, n = this.n;
    const phi = new Float32Array(n), p = new Float32Array(n);
    let total = 0;
    for (let k = 0; k < g.nz; k++) for (let j = 0; j < g.ny; j++) for (let i = 0; i < g.nx; i++) {
      const c = i + g.nx * (j + g.ny * k);
      const y0 = j * g.dx;
      let f = Math.min(1, Math.max(0, (o.depth - y0) / g.dx));
      if (init) f = init((i + 0.5) * g.dx, (j + 0.5) * g.dx, (k + 0.5) * g.dx, f);
      phi[c] = f; total += f;
      p[c] = o.rhoW * o.g * Math.max(0, o.depth - (j + 0.5) * g.dx) * o.dt / g.dx;
    }
    const q = this.device.queue;
    this.volTarget = total; this.writeParams();
    this.phiCur = 0;
    q.writeBuffer(this.phi[0], 0, phi);
    q.writeBuffer(this.p, 0, p);
    q.writeBuffer(this.vel[0], 0, new Float32Array(n * 4));
    q.writeBuffer(this.vel[1], 0, new Float32Array(n * 4));
    q.writeBuffer(this.coef, 0, new Float32Array(n * 4));
    const enc = this.device.createCommandEncoder();
    const pass = enc.beginComputePass();
    this.runJob(pass, this.jobs.project[0]);
    this.runJob(pass, this.jobs.field[0]);
    pass.end();
    q.submit([enc.finish()]);
  }

  setBody(i, { pos, radius, density, vel = [0, 0, 0] }) {
    const b = this.bodies, o = i * BODY_FLOATS;
    b.fill(0, o, o + BODY_FLOATS);
    b.set(pos, o); b[o + 3] = radius; b.set(vel, o + 4);
    b[o + 7] = density * (4 / 3) * Math.PI * radius ** 3;
    this.device.queue.writeBuffer(this.bodyBuf, 0, b);
  }
  setControl(i, { target = [0, 0, 0], grab = 0, resetPos = null, kSpring = 500, cSpring = 30, maxForce = 120, maxSpeed = 5 }) {
    const c = this.ctl, o = i * 12;
    c.set(target, o); c[o + 3] = grab;
    c.set(resetPos || [0, 0, 0], o + 4); c[o + 7] = resetPos ? 1 : 0;
    c[o + 8] = kSpring; c[o + 9] = cSpring; c[o + 10] = maxForce; c[o + 11] = maxSpeed;
    this.device.queue.writeBuffer(this.ctlBuf, 0, c);
  }

  runJob(pass, j) {
    pass.setPipeline(j.pipeline);
    pass.setBindGroup(0, j.group);
    pass.dispatchWorkgroups(j.count[0], j.count[1], j.count[2]);
  }
  #vcycle(pass, k) {
    const o = this.opts, lv = this.levels;
    const sm = k < 0 ? this.jobs.smooth0 : lv[k].smooth;
    const next = lv[k + 1];
    for (let s = 0; s < o.smooth; s++) { this.runJob(pass, sm[0]); this.runJob(pass, sm[1]); }
    this.runJob(pass, next.restrict);
    if (next.cg) this.runJob(pass, next.cg); else this.#vcycle(pass, k + 1);
    this.runJob(pass, next.prolong);
    for (let s = 0; s < o.smooth; s++) { this.runJob(pass, sm[0]); this.runJob(pass, sm[1]); }
  }

  // Advance n steps of length dt.
  step(encoder, n = 1) {
    const J = this.jobs, o = this.opts;
    const pass = encoder.beginComputePass();
    for (let s = 0; s < n; s++) {
      this.runJob(pass, this.phiCur ? J.bodyAlt : J.body);
      this.runJob(pass, J.advect);
      for (let m = 0; m < o.thinc; m++) {
        for (const j of J.thinc[this.phiCur][this.thincParity]) this.runJob(pass, j);
        this.phiCur ^= 1; this.thincParity ^= 1;
      }
      const k = this.phiCur;
      for (const j of J.flood[k]) this.runJob(pass, j);
      this.runJob(pass, J.coef[k]);
      this.runJob(pass, J.rhs);
      for (const L of this.levels) this.runJob(pass, L.build);
      for (let c = 0; c < o.cycles; c++) this.#vcycle(pass, -1);
      this.runJob(pass, J.project[k]);
    }
    this.runJob(pass, J.field[this.phiCur]);
    pass.end();
  }

  get phiBuf() { return this.phi[this.phiCur]; }

  async read(buffer, Type = Float32Array) {
    const size = buffer.size;
    const staging = this.device.createBuffer({ size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = this.device.createCommandEncoder();
    enc.copyBufferToBuffer(buffer, 0, staging, 0, size);
    this.device.queue.submit([enc.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const out = new Type(staging.getMappedRange().slice(0));
    staging.unmap(); staging.destroy();
    return out;
  }
  // Latest body state, one or two frames old.
  readBodies() {
    if (this.reading) return;
    this.reading = true;
    this.read(this.bodyBuf).then((b) => { this.bodies.set(b); this.reading = false; });
  }
}
