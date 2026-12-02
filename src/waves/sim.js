// Free-surface water solver.
//
// State per surface column: zeta (water volume per unit area, measured from the
// rest level) and phi (velocity potential on the surface). The bulk flow under
// the surface is potential flow in a pool of constant depth with vertical
// walls. For each cosine mode cos(kx x) cos(kz z) the vertical structure is
// cosh(k (y + depth)), so the Dirichlet-to-Neumann operator is the multiplier
// k tanh(k depth). Each mode is then a harmonic oscillator with
//   omega^2 = (g k + (sigma / rho) k^3) tanh(k depth)
// and is advanced by an exact rotation, damped by exp(-2 nu k^2 dt).
//
// A rigid body acts on the water as it does in linear wave-body theory: its
// submerged part is a volume source (rate of change of displaced volume) and a
// dipole (translation, with the sphere's added-mass factor) placed at the
// centroid of the submerged volume. A singularity at depth D forces the surface
// mode k with the factor cosh(k (depth - D)) / cosh(k depth), so the forcing is
// added analytically in Fourier space. The cosine basis supplies every wall
// image and the cosh factor supplies the floor image. The water acts on the
// body through the integral of pressure rho g (zeta - y) over its wetted
// surface, which gives buoyancy, the wave-slope force and wave drag.
//
// One substep is four compute dispatches:
//   body     integrate pressure on each rigid body, advance the body
//   rowFwd   DCT-II along x
//   col      DCT-II along z, add body forcing, rotate each mode, DCT-III along z
//   rowInv   DCT-III along x
// Each 1D transform runs inside one workgroup that holds the whole row in
// workgroup memory. Two real fields are packed as the real and imaginary parts
// of one complex FFT.

export const MAX_BODIES = 4;
export const BODY_FLOATS = 20;

const log2 = (n) => Math.round(Math.log2(n));

// Shared WGSL: parameters and body layout.
const COMMON = /* wgsl */ `
struct Params {
  n: vec2u,
  nBodies: u32,
  frame: u32,
  cell: vec2f,
  size: vec2f,
  dt: f32,
  g: f32,
  depth: f32,
  rho: f32,
  cd: f32,
  ca: f32,
  rim: f32,
  levelTau: f32,
};

struct Body {
  pos: vec3f,
  radius: f32,
  vel: vec3f,
  mass: f32,
  force: vec3f,
  level: f32,     // water level around the body, low-pass filtered
  src: vec4f,     // dipole moment (xyz) and volume source rate (w) acting on the water
  aux: vec4f,     // source depth, submerged cap height, submerged fraction, -
};

struct Control {
  target_pos: vec3f,
  grab: f32,
  reset_pos: vec3f,
  reset: f32,
  k_spring: f32,
  c_spring: f32,
  max_force: f32,
  mass: f32,
};
const PI = 3.14159265358979;
`;

// In-workgroup radix-2 FFT. Forward is decimation in frequency (natural order
// in, bit-reversed out). Inverse is decimation in time (bit-reversed in,
// natural out). Neither needs a reordering pass.
function fftWgsl(N) {
  const T = Math.min(256, N / 2);
  return /* wgsl */ `
const N: u32 = ${N}u;
const LOGN: u32 = ${log2(N)}u;
const T: u32 = ${T}u;
const HALF_N: u32 = ${N / 2}u;
var<workgroup> wre: array<f32, ${N}>;
var<workgroup> wim: array<f32, ${N}>;

fn brev(k: u32) -> u32 { return reverseBits(k) >> (32u - LOGN); }

// Makhoul reordering that turns a DCT-II of length N into an N-point FFT.
fn perm(m: u32) -> u32 {
  if ((m & 1u) == 0u) { return m >> 1u; }
  return N - 1u - (m >> 1u);
}

fn fft_forward(tid: u32) {
  var half = HALF_N;
  var shift = 0u;
  for (var s = 0u; s < LOGN; s++) {
    for (var b = tid; b < HALF_N; b += T) {
      let pos = b & (half - 1u);
      let i0 = ((b - pos) << 1u) + pos;
      let i1 = i0 + half;
      let w = tw[pos << shift];
      let ar = wre[i0]; let ai = wim[i0];
      let br = wre[i1]; let bi = wim[i1];
      wre[i0] = ar + br; wim[i0] = ai + bi;
      let dr = ar - br; let di = ai - bi;
      wre[i1] = dr * w.x + di * w.y;
      wim[i1] = di * w.x - dr * w.y;
    }
    workgroupBarrier();
    half = half >> 1u;
    shift++;
  }
}

fn fft_inverse(tid: u32) {
  var half = 1u;
  var shift = LOGN - 1u;
  for (var s = 0u; s < LOGN; s++) {
    for (var b = tid; b < HALF_N; b += T) {
      let pos = b & (half - 1u);
      let i0 = ((b - pos) << 1u) + pos;
      let i1 = i0 + half;
      let w = tw[pos << shift];
      let br = wre[i1]; let bi = wim[i1];
      let tr = br * w.x - bi * w.y;
      let ti = br * w.y + bi * w.x;
      let ar = wre[i0]; let ai = wim[i0];
      wre[i1] = ar - tr; wim[i1] = ai - ti;
      wre[i0] = ar + tr; wim[i0] = ai + ti;
    }
    workgroupBarrier();
    half = half << 1u;
    shift--;
  }
}

// Spectral coefficients of both packed fields for the index pair (k, N - k).
struct Pair { a: vec2f, b: vec2f };  // a = (A[k], B[k]), b = (A[N-k], B[N-k])

fn spectrum_pair(k: u32) -> Pair {
  let k2 = (N - k) & (N - 1u);
  let i1 = brev(k); let i2 = brev(k2);
  let z1 = vec2f(wre[i1], wim[i1]);
  let z2 = vec2f(wre[i2], wim[i2]);
  let va = 0.5 * vec2f(z1.x + z2.x, z1.y - z2.y);
  let vb = 0.5 * vec2f(z1.y + z2.y, z2.x - z1.x);
  let p1 = tw[HALF_N + k];
  var out: Pair;
  out.a = vec2f(va.x * p1.x + va.y * p1.y, vb.x * p1.x + vb.y * p1.y);
  let p2 = tw[HALF_N + k2];
  out.b = vec2f(va.x * p2.x - va.y * p2.y, vb.x * p2.x - vb.y * p2.y);
  return out;
}

// Inverse of spectrum_pair: writes the FFT input for the pair (k, N - k).
fn store_pair(k: u32, p: Pair) {
  let k2 = (N - k) & (N - 1u);
  var a = p.a; var b = p.b;
  if (k == 0u) { b = vec2f(0.0); }
  let p1 = tw[HALF_N + k];
  // V[k] = e^{i theta_k} (X[k] - i X[N-k]) for each field, Z = Va + i Vb.
  let va = vec2f(a.x * p1.x + b.x * p1.y, a.x * p1.y - b.x * p1.x);
  let vb = vec2f(a.y * p1.x + b.y * p1.y, a.y * p1.y - b.y * p1.x);
  let i1 = brev(k);
  wre[i1] = va.x - vb.y; wim[i1] = va.y + vb.x;
  if (k != 0u && k != HALF_N) {
    let p2 = tw[HALF_N + k2];
    let wa = vec2f(b.x * p2.x + a.x * p2.y, b.x * p2.y - a.x * p2.x);
    let wb = vec2f(b.y * p2.x + a.y * p2.y, b.y * p2.y - a.y * p2.x);
    let i2 = brev(k2);
    wre[i2] = wa.x - wb.y; wim[i2] = wa.y + wb.x;
  }
}
`;
}

function rowFwdWgsl(N) {
  return /* wgsl */ `
@group(0) @binding(0) var<storage, read> tw: array<vec2f>;
@group(0) @binding(1) var<storage, read> S: array<vec2f>;
@group(0) @binding(2) var<storage, read_write> Tb: array<vec2f>;
${fftWgsl(N)}
@compute @workgroup_size(${Math.min(256, N / 2)})
fn main(@builtin(local_invocation_index) tid: u32, @builtin(workgroup_id) wg: vec3u) {
  let base = wg.x * N;
  for (var m = tid; m < N; m += T) {
    let v = S[base + m];
    let p = perm(m);
    wre[p] = v.x; wim[p] = v.y;
  }
  workgroupBarrier();
  fft_forward(tid);
  for (var k = tid; k <= HALF_N; k += T) {
    let pr = spectrum_pair(k);
    Tb[base + k] = pr.a;
    if (k != 0u && k != HALF_N) { Tb[base + N - k] = pr.b; }
  }
}
`;
}

function rowInvWgsl(N) {
  return /* wgsl */ `
@group(0) @binding(0) var<storage, read> tw: array<vec2f>;
@group(0) @binding(1) var<storage, read> Tb: array<vec2f>;
@group(0) @binding(2) var<storage, read_write> S: array<vec2f>;
${fftWgsl(N)}
@compute @workgroup_size(${Math.min(256, N / 2)})
fn main(@builtin(local_invocation_index) tid: u32, @builtin(workgroup_id) wg: vec3u) {
  let base = wg.x * N;
  for (var k = tid; k <= HALF_N; k += T) {
    var pr: Pair;
    pr.a = Tb[base + k];
    pr.b = Tb[base + ((N - k) & (N - 1u))];
    store_pair(k, pr);
  }
  workgroupBarrier();
  fft_inverse(tid);
  let scale = 1.0 / f32(N);
  for (var m = tid; m < N; m += T) {
    let p = perm(m);
    S[base + m] = vec2f(wre[p], wim[p]) * scale;
  }
}
`;
}

function colWgsl(N, stride) {
  return COMMON + /* wgsl */ `
@group(0) @binding(0) var<storage, read> tw: array<vec2f>;
@group(0) @binding(1) var<storage, read_write> Tb: array<vec2f>;
@group(0) @binding(2) var<storage, read> prop: array<vec4f>;
@group(0) @binding(3) var<uniform> P: Params;
@group(0) @binding(4) var<storage, read> bodies: array<Body, ${MAX_BODIES}>;
const STRIDE: u32 = ${stride}u;
${fftWgsl(N)}
fn advance(v: vec2f, m: vec4f) -> vec2f {
  return vec2f(m.x * v.x + m.y * v.y, m.z * v.x + m.w * v.y);
}

// Change of the surface mode (i, j) over one step caused by the bodies.
fn forcing(i: u32, j: u32) -> f32 {
  let kx = PI * f32(i) / P.size.x;
  let kz = PI * f32(j) / P.size.y;
  let k = sqrt(kx * kx + kz * kz);
  let h = P.depth;
  var acc = 0.0;
  for (var b = 0u; b < P.nBodies; b++) {
    let B = bodies[b];
    let D = B.aux.x;
    let e = exp(-k * D);
    if (e < 1e-6 || dot(B.src, B.src) == 0.0) { continue; }
    let a = exp(-2.0 * k * max(h - D, 0.0));
    let c = 1.0 / (1.0 + exp(-2.0 * k * h));
    let fc = e * (1.0 + a) * c;     // cosh(k (h - D)) / cosh(k h)
    let fs = e * (1.0 - a) * c;     // sinh(k (h - D)) / cosh(k h)
    let cx = cos(kx * B.pos.x); let sx = sin(kx * B.pos.x);
    let cz = cos(kz * B.pos.z); let sz = sin(kz * B.pos.z);
    acc += (B.src.w * cx * cz - B.src.x * kx * sx * cz - B.src.z * kz * cx * sz) * fc + B.src.y * k * cx * cz * fs;
  }
  return acc * P.dt / (P.cell.x * P.cell.y);
}

@compute @workgroup_size(${Math.min(256, N / 2)})
fn main(@builtin(local_invocation_index) tid: u32, @builtin(workgroup_id) wg: vec3u) {
  let col = wg.x;
  for (var m = tid; m < N; m += T) {
    let v = Tb[m * STRIDE + col];
    let p = perm(m);
    wre[p] = v.x; wim[p] = v.y;
  }
  workgroupBarrier();
  fft_forward(tid);
  // Each thread owns the pair (k, N - k): read both, force, rotate, write both back.
  for (var k = tid; k <= HALF_N; k += T) {
    var pr = spectrum_pair(k);
    let k2 = (N - k) & (N - 1u);
    pr.a.x += forcing(col, k);
    pr.b.x += forcing(col, k2);
    pr.a = advance(pr.a, prop[k * STRIDE + col]);
    pr.b = advance(pr.b, prop[k2 * STRIDE + col]);
    store_pair(k, pr);
  }
  workgroupBarrier();
  fft_inverse(tid);
  let scale = 1.0 / f32(N);
  for (var m = tid; m < N; m += T) {
    let p = perm(m);
    Tb[m * STRIDE + col] = vec2f(wre[p], wim[p]) * scale;
  }
}
`;
}

const BODY_WGSL = COMMON + /* wgsl */ `
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> S: array<vec2f>;
@group(0) @binding(2) var<storage, read> bodiesIn: array<Body, ${MAX_BODIES}>;
@group(0) @binding(3) var<storage, read_write> bodiesOut: array<Body, ${MAX_BODIES}>;
@group(0) @binding(4) var<uniform> controls: array<Control, ${MAX_BODIES}>;

var<workgroup> accF: array<vec4f, 256>;  // sum of d * (-dzeta/dx, 1, -dzeta/dz), weight
var<workgroup> accW: array<vec4f, 256>;  // weighted zeta, weighted grad phi (x, z), -

fn at(q: vec2i) -> vec2f {
  let n = vec2i(P.n);
  let c = clamp(q, vec2i(0), n - vec2i(1));
  return S[u32(c.y) * P.n.x + u32(c.x)];
}

fn capVolume(hc: f32, R: f32) -> f32 { return PI * hc * hc * (3.0 * R - hc) / 3.0; }

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) tid: u32, @builtin(workgroup_id) wg: vec3u) {
  let bi = wg.x;
  let b = bodiesIn[bi];
  let R = b.radius;
  let c = vec2i(floor(b.pos.xz / P.cell));
  let half = vec2i(ceil(vec2f(R) / P.cell)) + vec2i(1);
  let dA = P.cell.x * P.cell.y;

  // Pressure rho g (zeta - y) integrated over the wetted surface. By the
  // divergence theorem this is rho g * sum over columns of d * (-grad zeta, 1),
  // d = length of the column that is inside both the body and the water.
  var f = vec4f(0.0);
  var w = vec4f(0.0);
  for (var j = i32(tid); j <= 2 * half.y; j += 256) {
    let iz = c.y - half.y + j;
    for (var i = 0; i <= 2 * half.x; i++) {
      let q = vec2i(c.x - half.x + i, iz);
      let xz = (vec2f(q) + 0.5) * P.cell;
      let dq = xz - b.pos.xz;
      let r2 = dot(dq, dq);
      if (r2 >= R * R) { continue; }
      let s = sqrt(R * R - r2);
      let v = at(q);
      let gx = (at(q + vec2i(1, 0)) - at(q - vec2i(1, 0))) / (2.0 * P.cell.x);
      let gz = (at(q + vec2i(0, 1)) - at(q - vec2i(0, 1))) / (2.0 * P.cell.y);
      let d = clamp(v.x - (b.pos.y - s), 0.0, 2.0 * s);
      f += vec4f(-d * gx.x, d, -d * gz.x, s) * dA;
      w += vec4f(v.x, gx.y, gz.y, 0.0) * s * dA;
    }
  }
  accF[tid] = f;
  accW[tid] = w;
  workgroupBarrier();
  if (tid != 0u) { return; }

  var F = vec4f(0.0);
  var W = vec4f(0.0);
  for (var i = 0u; i < 256u; i++) { F += accF[i]; W += accW[i]; }

  let ctl = controls[bi];
  var o = b;
  o.mass = ctl.mass;
  let vol = 4.0 / 3.0 * PI * R * R * R;

  // Water level and water velocity at the body.
  var level = b.level;
  var uw = vec3f(0.0);
  if (F.w > 0.0) {
    level = mix(b.level, W.x / F.w, clamp(P.dt / P.levelTau, 0.0, 1.0));
    uw = vec3f(W.y / F.w, (level - b.level) / P.dt, W.z / F.w);
  }
  o.level = level;

  let hc0 = b.aux.y;
  let v0 = capVolume(hc0, R);
  let subFrac = v0 / vol;
  let vRel = b.vel - uw * step(1e-4, subFrac);

  var force = P.rho * P.g * F.xyz;
  force.y -= o.mass * P.g;
  // Form drag of the unresolved viscous wake (potential flow has none).
  let area = PI * R * R * pow(subFrac, 2.0 / 3.0);
  force -= 0.5 * P.rho * P.cd * area * length(vRel) * vRel;
  // Water entry: the added mass grows with the submerged volume and takes its
  // momentum from the body (von Karman).
  force -= P.ca * P.rho * max(b.src.w, 0.0) * vRel;
  if (ctl.grab > 0.5) {
    var fs = ctl.k_spring * (ctl.target_pos - b.pos) - ctl.c_spring * b.vel;
    // grab = 1 holds the body horizontally and leaves it free to bob.
    if (ctl.grab < 1.5) { fs.y = 0.0; }
    let m = length(fs);
    if (m > ctl.max_force) { fs *= ctl.max_force / m; }
    force += fs;
  }
  o.force = force;

  let mEff = o.mass + P.ca * P.rho * v0;
  o.vel = b.vel + P.dt * force / mEff;
  o.pos = b.pos + P.dt * o.vel;

  // Pool floor and walls.
  let e = 0.35;
  let lo = vec3f(R, -P.depth + R, R);
  let hi = vec3f(P.size.x - R, 4.0, P.size.y - R);
  for (var a = 0; a < 3; a++) {
    if (o.pos[a] < lo[a]) { o.pos[a] = lo[a]; if (o.vel[a] < 0.0) { o.vel[a] = -e * o.vel[a]; } }
    if (o.pos[a] > hi[a]) { o.pos[a] = hi[a]; if (o.vel[a] > 0.0) { o.vel[a] = -e * o.vel[a]; } }
  }
  if (ctl.reset > 0.5) { o.pos = ctl.reset_pos; o.vel = vec3f(0.0); o.level = 0.0; }

  // Singularities that represent the submerged part for the next step.
  let hc = clamp(o.level - (o.pos.y - R), 0.0, 2.0 * R);
  let v1 = capVolume(hc, R);
  var src = vec4f(0.0);
  var depth = R;
  if (hc > 1e-5 && ctl.reset < 0.5) {
    let centroid = o.pos.y - 3.0 * (2.0 * R - hc) * (2.0 * R - hc) / (4.0 * (3.0 * R - hc));
    let a2 = hc * (2.0 * R - hc);          // waterplane radius squared
    let dc = max(o.level - centroid, 0.0);
    let vr = o.vel - uw;
    src = vec4f((1.0 + P.ca) * (v1 * vr - vec3f(0.0, vr.y * PI * a2 * dc, 0.0)), (v1 - v0) / P.dt);
    // The source is spread over the wetted hull, so it is no more concentrated
    // than a point at a depth comparable to the hull's own size.
    depth = max(sqrt(dc * dc + 0.5 * a2 + 0.25 * hc * hc), 3.0 * max(P.cell.x, P.cell.y));
  }
  o.src = src;
  o.aux = vec4f(depth, hc, v1 / vol, 0.0);
  bodiesOut[bi] = o;
}
`;

// Per frame: surface height and slopes, for rendering.
const SURFACE_WGSL = COMMON + /* wgsl */ `
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> S: array<vec2f>;
@group(0) @binding(2) var outTex: texture_storage_2d<rgba16float, write>;

fn eta(q: vec2i) -> f32 {
  let n = vec2i(P.n);
  // Mirror at the walls: the cosine basis is even about them.
  var p = q;
  if (p.x < 0) { p.x = -p.x - 1; }
  if (p.y < 0) { p.y = -p.y - 1; }
  if (p.x >= n.x) { p.x = 2 * n.x - 1 - p.x; }
  if (p.y >= n.y) { p.y = 2 * n.y - 1 - p.y; }
  return S[u32(p.y) * P.n.x + u32(p.x)].x;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= P.n.x || id.y >= P.n.y) { return; }
  let q = vec2i(id.xy);
  let h = eta(q);
  // Fourth-order central differences.
  let dx = (8.0 * (eta(q + vec2i(1, 0)) - eta(q - vec2i(1, 0))) - (eta(q + vec2i(2, 0)) - eta(q - vec2i(2, 0)))) / (12.0 * P.cell.x);
  let dz = (8.0 * (eta(q + vec2i(0, 1)) - eta(q - vec2i(0, 1))) - (eta(q + vec2i(0, 2)) - eta(q - vec2i(0, 2)))) / (12.0 * P.cell.y);
  let phi = S[id.y * P.n.x + id.x].y;
  textureStore(outTex, q, vec4f(h, dx, dz, phi));
}
`;

function twiddles(N) {
  const a = new Float32Array((N / 2 + N) * 2);
  for (let j = 0; j < N / 2; j++) {
    a[2 * j] = Math.cos((2 * Math.PI * j) / N);
    a[2 * j + 1] = Math.sin((2 * Math.PI * j) / N);
  }
  for (let k = 0; k < N; k++) {
    a[N + 2 * k] = Math.cos((Math.PI * k) / (2 * N));
    a[N + 2 * k + 1] = Math.sin((Math.PI * k) / (2 * N));
  }
  return a;
}

export class WaveSim {
  constructor(device, opts = {}) {
    this.device = device;
    this.nx = opts.nx ?? 1024;
    this.nz = opts.nz ?? 512;
    this.lx = opts.lx ?? 4.8;
    this.lz = opts.lz ?? 2.4;
    this.depth = opts.depth ?? 1.2;
    this.rim = opts.rim ?? 0.12;
    this.dt = opts.dt ?? 1 / 240;
    this.g = opts.g ?? 9.81;
    this.rho = 1000;
    this.sigma = opts.sigma ?? 0.0728;      // surface tension of water, N/m
    this.nu = opts.nu ?? 1.0e-6;            // kinematic viscosity of water, m^2/s
    this.extraDamping = opts.extraDamping ?? 0.0;  // 1/s, uniform
    this.cd = opts.cd ?? 0.47;              // sphere drag coefficient
    this.ca = opts.ca ?? 0.5;               // sphere added-mass coefficient
    this.levelTau = opts.levelTau ?? 0.12; // s, filter on the water level seen by a body
    this.nBodies = opts.nBodies ?? 1;
    this.frame = 0;
    this.parity = 0;
    this._build();
  }

  get cellX() { return this.lx / this.nx; }
  get cellZ() { return this.lz / this.nz; }

  _build() {
    const d = this.device;
    const { nx, nz } = this;
    const cells = nx * nz;
    const mkStorage = (size, extra = 0) => d.createBuffer({ size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC | extra });

    this.stateBuf = mkStorage(cells * 8);
    this.specBuf = mkStorage(cells * 8);
    this.propBuf = mkStorage(cells * 16);
    this.paramBuf = d.createBuffer({ size: 64, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.controlBuf = d.createBuffer({ size: 48 * MAX_BODIES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.bodyBufs = [0, 1].map(() => mkStorage(BODY_FLOATS * 4 * MAX_BODIES));
    this.bodyRead = d.createBuffer({ size: BODY_FLOATS * 4 * MAX_BODIES, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    this.bodyReadBusy = false;
    this.bodies = new Float32Array(BODY_FLOATS * MAX_BODIES);
    this.controls = new Float32Array(12 * MAX_BODIES);

    const twX = twiddles(nx), twZ = twiddles(nz);
    this.twX = mkStorage(twX.byteLength); d.queue.writeBuffer(this.twX, 0, twX);
    this.twZ = mkStorage(twZ.byteLength); d.queue.writeBuffer(this.twZ, 0, twZ);

    this.surfaceTex = d.createTexture({
      size: [nx, nz], format: 'rgba16float',
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
    });

    const pipe = (code, label) => d.createComputePipeline({ label, layout: 'auto', compute: { module: d.createShaderModule({ code, label }), entryPoint: 'main' } });
    this.pBody = pipe(BODY_WGSL, 'body');
    this.pRowFwd = pipe(rowFwdWgsl(nx), 'rowFwd');
    this.pCol = pipe(colWgsl(nz, nx), 'col');
    this.pRowInv = pipe(rowInvWgsl(nx), 'rowInv');
    this.pSurface = pipe(SURFACE_WGSL, 'surface');

    const bg = (p, bufs) => d.createBindGroup({ layout: p.getBindGroupLayout(0), entries: bufs.map((r, i) => ({ binding: i, resource: r.createView ? r.createView() : { buffer: r } })) });
    this.gBody = [0, 1].map((i) => bg(this.pBody, [this.paramBuf, this.stateBuf, this.bodyBufs[i], this.bodyBufs[1 - i], this.controlBuf]));
    this.gRowFwd = bg(this.pRowFwd, [this.twX, this.stateBuf, this.specBuf]);
    // The column pass reads the body state written by the body pass of the same substep.
    this.gCol = [0, 1].map((i) => bg(this.pCol, [this.twZ, this.specBuf, this.propBuf, this.paramBuf, this.bodyBufs[1 - i]]));
    this.gRowInv = bg(this.pRowInv, [this.twX, this.specBuf, this.stateBuf]);
    this.gSurface = bg(this.pSurface, [this.paramBuf, this.stateBuf, this.surfaceTex]);

    this.updatePropagator();
    this.writeParams();
  }

  writeParams() {
    const buf = new ArrayBuffer(64);
    const u = new Uint32Array(buf), f = new Float32Array(buf);
    u[0] = this.nx; u[1] = this.nz; u[2] = this.nBodies; u[3] = this.frame;
    f[4] = this.cellX; f[5] = this.cellZ; f[6] = this.lx; f[7] = this.lz;
    f[8] = this.dt; f[9] = this.g; f[10] = this.depth; f[11] = this.rho;
    f[12] = this.cd; f[13] = this.ca; f[14] = this.rim; f[15] = this.levelTau;
    this.device.queue.writeBuffer(this.paramBuf, 0, buf);
  }

  // Exact one-step evolution of every mode.
  updatePropagator() {
    const { nx, nz, lx, lz, depth, g, dt } = this;
    const s = this.sigma / this.rho;
    const a = new Float32Array(nx * nz * 4);
    const kxm = Math.PI / this.cellX, kzm = Math.PI / this.cellZ;
    for (let j = 0; j < nz; j++) {
      const kz = (Math.PI * j) / lz;
      for (let i = 0; i < nx; i++) {
        const kx = (Math.PI * i) / lx;
        const k = Math.hypot(kx, kz);
        const o = (j * nx + i) * 4;
        if (k === 0) { a[o] = 1; continue; }  // mean level is conserved; mean potential is irrelevant
        const G = k * Math.tanh(k * depth);
        const w = Math.sqrt((g * k + s * k * k * k) * Math.tanh(k * depth));
        const kr = Math.hypot(kx / kxm, kz / kzm);
        // Viscous decay, optional uniform decay, and a roll-off of the last
        // tenth of the band where the grid cannot represent the wave.
        const damp = Math.exp(-(2 * this.nu * k * k + this.extraDamping) * dt - 40 * dt * Math.pow(kr / 0.92, 16));
        const c = Math.cos(w * dt) * damp, sn = Math.sin(w * dt) * damp;
        a[o] = c;
        a[o + 1] = (G / w) * sn;
        a[o + 2] = -(w / G) * sn;
        a[o + 3] = c;
      }
    }
    this.device.queue.writeBuffer(this.propBuf, 0, a);
  }

  setBody(i, { pos, radius, density, vel = [0, 0, 0] }) {
    const o = i * BODY_FLOATS;
    const mass = density * (4 / 3) * Math.PI * radius ** 3;
    const hc = Math.min(Math.max(-(pos[1] - radius), 0), 2 * radius);
    this.bodies.fill(0, o, o + BODY_FLOATS);
    this.bodies.set([pos[0], pos[1], pos[2], radius, vel[0], vel[1], vel[2], mass], o);
    this.bodies[o + 16] = radius; this.bodies[o + 17] = hc;
    this.setControl(i, { mass });
    for (const b of this.bodyBufs) this.device.queue.writeBuffer(b, o * 4, this.bodies.subarray(o, o + BODY_FLOATS));
  }

  setControl(i, c) {
    const o = i * 12, a = this.controls;
    if (c.target) a.set(c.target, o);
    if (c.grab !== undefined) a[o + 3] = Number(c.grab);
    if (c.resetPos) { a.set(c.resetPos, o + 4); a[o + 7] = 1; }
    if (c.kSpring !== undefined) a[o + 8] = c.kSpring;
    if (c.cSpring !== undefined) a[o + 9] = c.cSpring;
    if (c.maxForce !== undefined) a[o + 10] = c.maxForce;
    if (c.mass !== undefined) a[o + 11] = c.mass;
    this._controlsDirty = true;
  }

  // Encode n substeps and the surface texture update.
  step(encoder, n) {
    const d = this.device;
    if (this._controlsDirty) {
      d.queue.writeBuffer(this.controlBuf, 0, this.controls);
      this._controlsDirty = false;
      this._clearReset = false;
      for (let i = 0; i < MAX_BODIES; i++) if (this.controls[i * 12 + 7]) { this.controls[i * 12 + 7] = 0; this._clearReset = true; }
    } else if (this._clearReset) {
      d.queue.writeBuffer(this.controlBuf, 0, this.controls);
      this._clearReset = false;
    }
    const pass = encoder.beginComputePass();
    for (let s = 0; s < n; s++) {
      const p = this.parity;
      if (this.nBodies > 0) {
        pass.setPipeline(this.pBody); pass.setBindGroup(0, this.gBody[p]); pass.dispatchWorkgroups(this.nBodies);
      }
      pass.setPipeline(this.pRowFwd); pass.setBindGroup(0, this.gRowFwd); pass.dispatchWorkgroups(this.nz);
      pass.setPipeline(this.pCol); pass.setBindGroup(0, this.gCol[p]); pass.dispatchWorkgroups(this.nx);
      pass.setPipeline(this.pRowInv); pass.setBindGroup(0, this.gRowInv); pass.dispatchWorkgroups(this.nz);
      if (this.nBodies > 0) this.parity = 1 - p;
    }
    pass.setPipeline(this.pSurface); pass.setBindGroup(0, this.gSurface);
    pass.dispatchWorkgroups(Math.ceil(this.nx / 8), Math.ceil(this.nz / 8));
    pass.end();
    this.frame++;
  }

  get currentBodyBuf() { return this.bodyBufs[this.parity]; }

  // Asynchronous copy of the body state to the CPU (for picking and UI).
  // Call after the frame's commands are submitted.
  readBodies() {
    if (this.bodyReadBusy) return;
    this.bodyReadBusy = true;
    const d = this.device;
    const enc = d.createCommandEncoder();
    enc.copyBufferToBuffer(this.currentBodyBuf, 0, this.bodyRead, 0, this.bodyRead.size);
    d.queue.submit([enc.finish()]);
    this.bodyRead.mapAsync(GPUMapMode.READ).then(() => {
      this.bodies.set(new Float32Array(this.bodyRead.getMappedRange()));
      this.bodyRead.unmap();
      this.bodyReadBusy = false;
    }).catch(() => { this.bodyReadBusy = false; });
  }

  writeState(data) { this.device.queue.writeBuffer(this.stateBuf, 0, data); }

  async readState() {
    const d = this.device;
    const size = this.nx * this.nz * 8;
    const tmp = d.createBuffer({ size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = d.createCommandEncoder();
    enc.copyBufferToBuffer(this.stateBuf, 0, tmp, 0, size);
    d.queue.submit([enc.finish()]);
    await tmp.mapAsync(GPUMapMode.READ);
    const out = new Float32Array(tmp.getMappedRange().slice(0));
    tmp.unmap(); tmp.destroy();
    return out;
  }

  async readBodiesNow() {
    const d = this.device;
    const size = BODY_FLOATS * 4 * MAX_BODIES;
    const tmp = d.createBuffer({ size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = d.createCommandEncoder();
    enc.copyBufferToBuffer(this.currentBodyBuf, 0, tmp, 0, size);
    d.queue.submit([enc.finish()]);
    await tmp.mapAsync(GPUMapMode.READ);
    const out = new Float32Array(tmp.getMappedRange().slice(0));
    tmp.unmap(); tmp.destroy();
    return out;
  }

  destroy() {
    for (const b of [this.stateBuf, this.specBuf, this.propBuf, this.paramBuf, this.controlBuf, this.twX, this.twZ, this.bodyRead, ...this.bodyBufs]) b.destroy();
    this.surfaceTex.destroy();
  }
}
