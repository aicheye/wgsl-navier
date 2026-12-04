// Two-phase incompressible Navier-Stokes on a staggered grid, on WebGPU.
//
// One velocity field and one pressure field cover water, air and the space
// taken by rigid bodies. phi is the water fraction of the fluid in a cell,
// carried by a conservative volume-of-fluid scheme (THINC). A body leaves the
// fluid a share of each cell it cuts, and the water in a cell is that share
// times phi. Each step:
//
//   1. the rigid body moves with the velocity of the last solve
//   2. velocity: semi-Lagrangian transport, interpolating momentum and density
//      so that water momentum is not mixed into the 830 times lighter air
//   3. phi: directionally split flux-form transport with a tanh reconstruction.
//      The velocity on a face is the flux through the whole face,
//      a u + (1 - a) V; water crosses with the fluid's part a u alone, and a
//      cell's share changes by the body's part
//   4. open air (air connected to the top of the domain) is found by a flood
//      fill and held at atmospheric pressure
//   5. pressure and body velocity, as one linear system:
//        div((a / rho) grad p) = div(a u* + (1 - a) V) / dt
//        M (V - V_old) / dt = F_ext + integral of p over the body surface
//      with the real density of each phase and face area fractions a at the
//      body. Closed air pockets stay in the system, which is what keeps a
//      bubble's volume constant.
//   6. velocity is made divergence free. Faces inside the body then take
//      the fluid's velocity mirrored in the surface, so that the transport of
//      the next step reads a field that slides along the body.
//
// In step 5 the body's velocity is eliminated: the pressure force on the body
// is G^T p, where G holds the closed face areas, so the system for p alone is
//   (A + (dx^3 / M) G G^T) p = b,
// symmetric and positive definite like A. Buoyancy, added mass, wave radiation
// damping and the pull of a cavity all come out of this one solve. The solve
// takes each cell's pressure at the cell's centre; gravity's part of the
// pressure change from there to the hull is added to F_ext (bodyHullWgsl). It
// is solved by conjugate gradients with one multigrid cycle on A as the
// preconditioner. Every field of the solve is one f32 per cell: the passes are
// limited by memory traffic, not by arithmetic.
//
// A bubble is a set of cells tied to each other 830 times more strongly than
// to the water around them, and a standard coarse grid cannot represent
// "raise the pressure of this bubble". Coarse cells therefore carry two
// unknowns, one for their air part and one for their water part, with
// Galerkin coupling between them. The coarsest level is solved by conjugate
// gradients inside a single workgroup.

export const MAX_BODIES = 2;
// The solver unknown is pressure times DT_REF / dx, whatever the step
// is, so the last solution stays a good first guess when the step changes.
// P.pk is DT_REF / dt.
const DT_REF = 1 / 120;
export const BODY_FLOATS = 16;

const fl = (x) => { const s = String(+x); return /[.e]/.test(s) ? s : s + '.0'; };
// Side of the box of cells around the ball that the cut table covers: the
// largest radius plus the five cells the transport near the ball reaches.
const cutReach = (dx, maxRadius) => 2 * Math.ceil(maxRadius / dx + 5) + 2;

const head = (g) => /* wgsl */ `
const DX = ${fl(g.dx)};
const INV_DX = ${fl(1 / g.dx)};
const DIMS = vec3f(${fl(g.nx)}, ${fl(g.ny)}, ${fl(g.nz)});
const IDIMS = vec3i(${g.nx}, ${g.ny}, ${g.nz});
const STR = vec3i(1, ${g.nx}, ${g.nx * g.ny});
const NCELL = ${g.nx * g.ny * g.nz};
struct Params {
  dt: f32, g: f32, rhoW: f32, rhoA: f32,
  maxSubs: f32, subs: f32, vmax: f32, nBodies: u32,   // subs: transport sub-steps per step, 0 to choose them from the speed
  volTarget: f32, volGain: f32, pk: f32, cw: f32,   // cw: 1 / rhoW, the coefficient of a face in water
  volA: u32, volB: u32, pad1: f32, pad2: f32,        // volTarget in the units of the volume counter
};
struct Body {
  pos: vec3f, radius: f32,
  vel: vec3f, mass: f32,
  force: vec3f, lift: f32,   // force: the fluid's force of the last solve, N; lift: see bodyHullWgsl
  dv: vec3f, inertia: f32,   // dv: change of velocity by that force; inertia: see bodyMoveWgsl
};
fn idx(c: vec3i) -> i32 { return c.x + ${g.nx} * (c.y + ${g.ny} * c.z); }
// Index of a cell in the fields of the pressure solve, which hold the cells
// with even x + y + z first and the odd ones after them (see SCELL).
const HX = ${g.nx / 2};
const HXY = ${(g.nx / 2) * g.ny};
const HALF = ${(g.nx * g.ny * g.nz) / 2};
fn sidx(c: vec3i) -> i32 { return ((c.x + c.y + c.z) & 1) * HALF + (c.x >> 1u) + HX * (c.y + ${g.ny} * c.z); }
fn inside(c: vec3i) -> bool { return all(c >= vec3i(0)) && all(c < IDIMS); }
fn unit(d: i32) -> vec3i { var e = vec3i(0); e[d] = 1; return e; }
// The transport leaves rounding errors of about 1e-7 in cells full of water. A
// face within FULL_EPS of full counts as full (see faceFluid), so that the
// density there is exactly rhoW and the cell can be of kind 1 (see KIND).
// FULL_EPS is the fraction below which the transport treats a cell as holding
// no interface.
const FULL_EPS = 1e-4;
`;

const CELL = /* wgsl */ `
@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let c = vec3i(gid);
  if (!inside(c)) { return; }
  let i = idx(c);
`;

// Cell kinds, two bits per cell, 16 cells along x per word:
//   0 open air held at p = 0     1 water whose faces all have the coefficient
//   3 inside a body                1 / rhoW (most of the tank)
//   2 any other cell of the pressure system: its coefficients are in coef
// The passes of the pressure solve are limited by memory traffic, and with
// this map a cell of kind 0, 1 or 3 costs no coefficient loads.
//
// Four bits per cell. The low two are the kind for the system that is solved.
// The high two are the kind for its preconditioner (kindPre). After violent
// motion most water cells hold a trace of air, a fraction of 1e-5 to 1e-2
// left by bubbles smaller than a cell, and are not of kind 1. The
// preconditioner takes a face whose coefficient is within the factor NEAR of
// water's as a water face (nearW), in its smoother and in its coarse levels
// alike, so it is the multigrid cycle of one symmetric matrix that differs
// from the system's by under 10% in those faces. Conjugate gradients still
// solve the system with the coefficients as they are: NEAR changes how fast
// the residual falls, like the number of smoothing sweeps, and not what it
// falls towards. Measured on one system after 4 s of thrashing on 128x64x64
// (tools/f-conv.js --NEAR=1 --VS=...): the residual after two iterations is
// 0.015 of its start with NEAR 1 and 1.01, 0.016 with 1.1, 0.020 with 1.3
// and 0.033 with 2, and an iteration takes 2.90, 2.42, 2.29, 2.19 and
// 2.24 ms. 1.1 gives the most digits per millisecond.
const NEARW = (g) => /* wgsl */ `
const NEAR = ${fl(g.near)};
fn isNear(x: f32, cw: f32) -> bool { return x >= 0.999999 * cw && x <= NEAR * cw; }
fn nearW(x: vec3f, cw: f32) -> vec3f { return select(x, vec3f(cw), (x >= vec3f(0.999999 * cw)) & (x <= vec3f(NEAR * cw))); }
`;
const KIND = (g) => /* wgsl */ `
fn kindBits(c: vec3i) -> u32 { return kind[(c.x >> 3u) + ${g.nx / 8} * (c.y + ${g.ny} * c.z)] >> (4u * u32(c.x & 7)); }
fn kindOf(c: vec3i) -> u32 { return kindBits(c) & 3u; }
fn kindPre(c: vec3i) -> u32 { return (kindBits(c) >> 2u) & 3u; }
` + NEARW(g);
// The fields of the pressure solve are stored by colour: all cells with even
// x + y + z, then all odd ones, each in x, y, z order with x halved. A
// red-black sweep then reads one half and writes the other half densely.
// Writing every other element of an array costs more on a GPU than writing
// all of it (53 against 31 microseconds for 221 k cells on a Radeon 760M).
// SCELL is the start of a pass over all cells: c is the cell, i its index in
// that layout. (Visiting the cells in layout order instead was slower.)
const SCELL = /* wgsl */ `
@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let c = vec3i(gid);
  if (!inside(c)) { return; }
  let i = sidx(c);
`;
// Coefficients and neighbour values of cell c (layout index i, kind kd) for
// the field V: km, kp are the coefficients of the lower and upper faces, vm,
// vp the values across them, dg the diagonal, nbs the off-diagonal sum, cls
// the cell class. No branches around the six loads of V, so they go out
// together. Only a cell of kind 2 loads coefficients.
// pre: for the preconditioner, with faces near water's coefficient taken as
// water faces.
const STENCIL = (V, pre = false) => /* wgsl */ `
    let o = i + HALF * (1 - 2 * ((c.x + c.y + c.z) & 1));
    let q = c.x & 1;
    let lo = vec3f(c > vec3i(0)); let hi = vec3f(c < IDIMS - 1);
    let vm = vec3f(${V}[max(o - 1 + q, 0)], ${V}[max(o - HX, 0)], ${V}[max(o - HXY, 0)]);
    let vp = vec3f(${V}[min(o + q, NCELL - 1)], ${V}[min(o + HX, NCELL - 1)], ${V}[min(o + HXY, NCELL - 1)]);
    var km = lo * P.cw; var kp = hi * P.cw; var cls = 1.0;
    if (kd != 1u) {
      let ni = idx(c); let cf = coef[ni]; cls = cf.w;
      km = lo * ${pre ? 'nearW(cf.xyz, P.cw)' : 'cf.xyz'};
      kp = hi * ${pre ? 'nearW(' : '('}vec3f(coef[min(ni + STR.x, NCELL - 1)].x, coef[min(ni + STR.y, NCELL - 1)].y, coef[min(ni + STR.z, NCELL - 1)].z)${pre ? ', P.cw)' : ')'};
    }
    let dg = km.x + km.y + km.z + kp.x + kp.y + kp.z;
    let nbs = dot(km, vm) + dot(kp, vp);
`;

// ---- velocity transport ---------------------------------------------------
// x rounded to the nearest number a 16-bit float holds (11 significant bits).
// The textures hold 16-bit floats, and a GPU may round towards zero when it
// stores into them (a Radeon 760M does), which shrinks what is read back by
// 2.4e-4 of itself per step on average.
const Q16 = /* wgsl */ `
fn q16(x: vec3f) -> vec3f { let fr = frexp(x); return ldexp(round(fr.fract * 2048.0) / 2048.0, fr.exp); }
`;

// Transport of velocity along the flow. Velocity is momentum over density,
// both interpolated at the point the fluid came from, so that where water and
// air mix the result is the velocity of the mass that arrives.
//
// One such look-up smooths the field by the interpolation, which damps a
// vortex or a ripple a few cells wide within a few steps. The error is
// measured by carrying the result back along the same flow and comparing with
// the field it started from: half of the difference is what one look-up lost
// (MacCormack; Selle et al. 2008). The first pass (advectWgsl) stores the
// first look-up as momentum and density. The coefficient pass, which is the
// only reader of the transported velocity, carries it back with the same
// density-weighted interpolation and adds the correction (CARRIED). The
// corrected value is kept within the eight values the first look-up was
// interpolated from, so no new extremum appears.
// Momentum and density of a face are read together and always as a pair, so
// the two textures hold them side by side: pairA (x momentum, x density, y
// momentum, y density) and pairB (z momentum, z density). A look-up of one
// component is then one sample, where a texture of momentum and one of
// density took two.
const PAIRS = /* wgsl */ `
// (momentum, density) of component d interpolated at texture coordinate tc.
fn pairAt(tc: vec3f, d: i32) -> vec2f {
  if (d == 2) { return textureSampleLevel(pairB, lin, tc, 0.0).xy; }
  let s = textureSampleLevel(pairA, lin, tc, 0.0);
  return select(s.xy, s.zw, d == 1);
}
// The same of texel t.
fn pairOf(t: vec3i, d: i32) -> vec2f {
  if (d == 2) { return textureLoad(pairB, t, 0).xy; }
  let s = textureLoad(pairA, t, 0);
  return select(s.xy, s.zw, d == 1);
}
`;
const LOOKUP = PAIRS + /* wgsl */ `
fn coord(q: vec3f, d: i32) -> vec3f { var off = vec3f(0.0); off[d] = 0.5; return (q + off) / DIMS; }
// The face at the far wall is not stored: velocity falls to zero towards it.
fn far(q: vec3f, d: i32) -> f32 { return clamp(DIMS[d] - q[d], 0.0, 1.0); }
// Velocity component d at position q (in cells): momentum over density, both
// interpolated on the staggered lattice of that component.
fn comp(q: vec3f, d: i32) -> f32 {
  let s = pairAt(coord(q, d), d);
  return s.x / max(s.y, 1e-3) * far(q, d);
}
fn velAt(q: vec3f) -> vec3f { return vec3f(comp(q, 0), comp(q, 1), comp(q, 2)); }
`;
// The first look-up, written to hatA and hatB for CARRIED.
const advectWgsl = (g) => head(g) + /* wgsl */ `
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var pairA: texture_3d<f32>;
@group(0) @binding(2) var pairB: texture_3d<f32>;
@group(0) @binding(3) var lin: sampler;
@group(0) @binding(4) var<storage, read> kind: array<u32>;
@group(0) @binding(5) var hatA: texture_storage_3d<rgba16float, write>;
@group(0) @binding(6) var hatB: texture_storage_3d<rgba16float, write>;
@group(0) @binding(7) var hatC: texture_storage_3d<rgba16float, write>;
@group(0) @binding(8) var wetA: texture_3d<f32>;
@group(0) @binding(9) var wetB: texture_3d<f32>;
${KIND(g)}${Q16}${LOOKUP}
// Velocity component d of the fluid of the pressure system around position
// q (in cells): its momentum over its mass, from the table of wetBuildWgsl.
// Zero where the table holds none.
fn wetAt(q: vec3f, d: i32) -> f32 {
  let tc = coord(q, d);
  var s: vec2f;
  if (d == 2) { s = textureSampleLevel(wetB, lin, tc, 0.0).xy; }
  else { let t = textureSampleLevel(wetA, lin, tc, 0.0); s = select(t.xy, t.zw, d == 1); }
  if (s.y > 0.0) { return s.x / s.y; }
  return 0.0;
}
fn wetVel(q: vec3f) -> vec3f { return vec3f(wetAt(q, 0), wetAt(q, 1), wetAt(q, 2)); }
` + CELL + /* wgsl */ `
  let k = P.dt * INV_DX;
  // Momentum and density of the three faces. given: bit d is set when the
  // value of face d is not a look-up and gets no correction.
  var mo = vec3f(0.0); var ro = vec3f(textureLoad(pairA, c, 0).yw, textureLoad(pairB, c, 0).y); var given = 0u;
  let pinned = kindOf(c) == 0u;
  for (var d = 0; d < 3; d++) {
    if (c[d] == 0) { given |= 1u << u32(d); continue; }
    if (pinned && kindOf(c - unit(d)) == 0u) {
      // A face inside open air, which the pressure solve does not cover. Open
      // air has no dynamics here, so the velocity on the face has one use: it
      // is what water has when it arrives there, and what carries it there.
      // Water that enters open air keeps its own velocity, so the face takes
      // the velocity of the fluid of the system around it (the mean over its
      // mass), followed back along that same field for one step. Taking the
      // mean of the six neighbouring faces instead moves the water's velocity
      // one cell into the air per step; water crossing more than a cell in a
      // step then enters faces at rest and loses its momentum to them (38% of
      // the energy of a collapsing column at 1.16 cells a step).
      given |= 1u << u32(d);
      var q0 = vec3f(c) + 0.5; q0[d] -= 0.5;
      let v1 = wetVel(q0);
      let v2 = wetVel(clamp(q0 - 0.5 * k * v1, vec3f(0.0), DIMS));
      let qd = clamp(q0 - k * v2, vec3f(0.0), DIMS);
      mo[d] = ro[d] * wetAt(qd, d) * far(qd, d);
      continue;
    }
    var q0 = vec3f(c) + 0.5; q0[d] -= 0.5;
    let v1 = velAt(q0);
    let v2 = velAt(clamp(q0 - 0.5 * k * v1, vec3f(0.0), DIMS));
    let qd = clamp(q0 - k * v2, vec3f(0.0), DIMS);
    let s = pairAt(coord(qd, d), d);
    mo[d] = s.x * far(qd, d);
    ro[d] = s.y;
  }
  // The same layout as pairA and pairB, with given beside the z pair.
  let mq = q16(mo); let rq = q16(ro);
  textureStore(hatA, c, vec4f(mq.x, rq.x, mq.y, rq.y));
  textureStore(hatB, c, vec4f(mq.z, rq.z, f32(given), 0.0));
  // The velocity itself, for a look-up that is not weighted by mass.
  textureStore(hatC, c, vec4f(q16(mq / max(rq, vec3f(1e-3))), 0.0));
}
`;
// The transported velocity at the faces of cell c with the correction.
// The including shader declares P, pairA, pairB, hatA, hatB and lin.
const CARRIED = LOOKUP + /* wgsl */ `
fn hatAt(tc: vec3f, d: i32) -> vec2f {
  if (d == 2) { return textureSampleLevel(hatB, lin, tc, 0.0).xy; }
  let s = textureSampleLevel(hatA, lin, tc, 0.0);
  return select(s.xy, s.zw, d == 1);
}
// first: the first look-up. corr: the correction, as a velocity. lo, hi: the
// range of the values the first look-up was interpolated from. r0: the
// density the face had before the transport.
struct Carried { first: vec3f, corr: vec3f, lo: vec3f, hi: vec3f, r0: vec3f };
// The smaller of two estimates of the same sign, and zero when they differ.
fn minmod(a: f32, b: f32) -> f32 { if (a * b <= 0.0) { return 0.0; } return sign(a) * min(abs(a), abs(b)); }
fn carried(c: vec3i) -> Carried {
  let k = P.dt * INV_DX;
  let ha = textureLoad(hatA, c, 0); let hb = textureLoad(hatB, c, 0); let given = u32(hb.z);
  let mh = vec3f(ha.xz, hb.x); let rg = vec3f(ha.yw, hb.y);
  let a0 = textureLoad(pairA, c, 0); let b0 = textureLoad(pairB, c, 0);
  let m0 = vec3f(a0.xz, b0.x); let r0 = vec3f(a0.yw, b0.y);
  var o: Carried; o.r0 = r0;
  for (var d = 0; d < 3; d++) {
    let first = mh[d] / max(rg[d], 1e-3);
    o.first[d] = first; o.lo[d] = first; o.hi[d] = first;
    if (((given >> u32(d)) & 1u) == 1u) { continue; }
    var q0 = vec3f(c) + 0.5; q0[d] -= 0.5;
    let v1 = velAt(q0);
    // Where the fluid at this face goes, and what the first look-up gives
    // when it is carried back from there.
    let w2 = velAt(clamp(q0 + 0.5 * k * v1, vec3f(0.0), DIMS));
    let qa = clamp(q0 + k * w2, vec3f(0.0), DIMS);
    let hs = hatAt(coord(qa, d), d);
    let back = hs.x / max(hs.y, 1e-3) * far(qa, d);
    let plain = textureSampleLevel(hatC, lin, coord(qa, d), 0.0)[d] * far(qa, d);
    // The eight values the first look-up was interpolated from.
    let v2 = velAt(clamp(q0 - 0.5 * k * v1, vec3f(0.0), DIMS));
    let base = vec3i(floor(coord(clamp(q0 - k * v2, vec3f(0.0), DIMS), d) * DIMS - 0.5));
    var lo = first; var hi = first;
    for (var e = 0; e < 8; e++) {
      let t = clamp(base + vec3i(e & 1, (e >> 1) & 1, e >> 2), vec3i(0), IDIMS - 1);
      let s = pairOf(t, d);
      let v = s.x / max(s.y, 1e-3);
      lo = min(lo, v); hi = max(hi, v);
    }
    // What one look-up lost is estimated twice: with the back look-up
    // weighted by mass, as the first is, and unweighted. In fluid of one
    // density the two agree. At a jump in density each is wrong on one side.
    // Weighted by mass, a face of the lighter fluid gets the heavier fluid's
    // velocity back however short the path, so the estimate is the whole
    // difference between the two fluids at any time step, and half of it
    // was added per step (air and mist above a falling water surface
    // reached 31 m/s). Unweighted, a face of the heavier fluid gets the
    // lighter fluid's velocity mixed in. The smaller of the two is the one
    // that is not wrong, and where they differ in sign there is none.
    let u0 = m0[d] / max(r0[d], 1e-3);
    o.corr[d] = 0.5 * minmod(u0 - back, u0 - plain); o.lo[d] = lo; o.hi[d] = hi;
  }
  return o;
}
`;

// ---- the velocity of the fluid around a point of open air ---------------------
// Open air is held at atmospheric pressure and is not part of the pressure
// system, so its faces have no velocity of their own (see advectWgsl). This
// table gives them the velocity of the fluid of the system around them. It is
// built once a step in three stages:
//   build:  per block of 2 cells, the mean momentum and the mean density of
//           the block's faces that touch a cell of the system, for each of
//           the three components (the layout of pairA and pairB). The
//           projection writes this level (projectWgsl), because it has the
//           values at hand: reading the two full-size textures back in a
//           pass of its own cost 0.17 ms on 128x64x64, against 0.04 ms here;
//   reduce: the same for blocks of 4, 8 and 16 cells, each from the eight
//           blocks below it;
//   push:   from the largest blocks down, each block adds the level above,
//           interpolated at its centre.
// A look-up in the finished table is then momentum over density, each summed
// over the four block sizes around the point: the mean velocity of the mass
// within about 16 cells, with the mass nearest the point counted at every
// size and so weighted most. Where water is near, it is the water's.
// The next level: the mean of the eight blocks below.
const wetReduceWgsl = () => /* wgsl */ `
@group(0) @binding(0) var srcA: texture_3d<f32>;
@group(0) @binding(1) var srcB: texture_3d<f32>;
@group(0) @binding(2) var dstA: texture_storage_3d<rgba16float, write>;
@group(0) @binding(3) var dstB: texture_storage_3d<rgba16float, write>;
${Q16}
@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let b = vec3i(gid);
  if (any(b >= vec3i(textureDimensions(dstA)))) { return; }
  var a = vec4f(0.0); var z = vec4f(0.0);
  for (var e = 0; e < 8; e++) {
    let t = 2 * b + vec3i(e & 1, (e >> 1) & 1, e >> 2);
    a += textureLoad(srcA, t, 0); z += textureLoad(srcB, t, 0);
  }
  textureStore(dstA, b, vec4f(q16(a.xyz / 8.0), q16(vec3f(a.w / 8.0)).x));
  textureStore(dstB, b, vec4f(q16(z.xyz / 8.0), 0.0));
}
`;
// A level plus the sum of the levels above it, interpolated at each block's
// centre. own: this level of the table; up: the sum for the level above.
const wetPushWgsl = () => /* wgsl */ `
@group(0) @binding(0) var ownA: texture_3d<f32>;
@group(0) @binding(1) var ownB: texture_3d<f32>;
@group(0) @binding(2) var upA: texture_3d<f32>;
@group(0) @binding(3) var upB: texture_3d<f32>;
@group(0) @binding(4) var lin: sampler;
@group(0) @binding(5) var dstA: texture_storage_3d<rgba16float, write>;
@group(0) @binding(6) var dstB: texture_storage_3d<rgba16float, write>;
${Q16}
@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let b = vec3i(gid); let dims = vec3i(textureDimensions(dstA));
  if (any(b >= dims)) { return; }
  let tc = (vec3f(b) + 0.5) / vec3f(dims);
  let a = textureLoad(ownA, b, 0) + textureSampleLevel(upA, lin, tc, 0.0);
  let z = textureLoad(ownB, b, 0) + textureSampleLevel(upB, lin, tc, 0.0);
  textureStore(dstA, b, vec4f(q16(a.xyz), q16(vec3f(a.w)).x));
  textureStore(dstB, b, vec4f(q16(z.xyz), 0.0));
}
`;

// ---- volume fraction transport (THINC, one direction per pass) -------------
// The cut of every cell of the box around the ball, once a step: the open
// areas of the cell's three lower faces and the share of the cell that the
// ball leaves to the fluid. It is written after the ball has moved and the
// volume transport has run. The pressure solve of the step reads it, and so
// does the transport of the next step, which needs the ball as that solve
// saw it. A face has one entry, so the two cells it joins use the same area.
const cutTableWgsl = (g) => head(g) + /* wgsl */ `
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<uniform> bodies: array<Body, ${MAX_BODIES}>;
@group(0) @binding(2) var cutT: texture_storage_3d<rgba32float, write>;
` + (g.box ? /* wgsl */ `
// The body is a box with its faces along the axes (the option box): half its
// size in cells.
const BOX = vec3f(${g.box.map((h) => fl(h / g.dx)).join(', ')});
// Length of the part of [a - 0.5, a + 0.5] inside [-h, h].
fn within(a: f32, h: f32) -> f32 { return clamp(min(a + 0.5, h) - max(a - 0.5, -h), 0.0, 1.0); }
// Open area of the lower face of cell u along d: the square without the
// rectangle the box cuts from its plane. A face in the plane of a face of the
// box is closed (to 1e-4 cells, which covers the rounding of the positions).
fn lowerFace(u: vec3i, d: i32) -> f32 {
  var x = ((vec3f(u) + 0.5) * DX - bodies[0].pos) * INV_DX; x[d] -= 0.5;
  if (abs(x[d]) > BOX[d] + 1e-4) { return 1.0; }
  let a = (d + 1) % 3; let b = (d + 2) % 3;
  return 1.0 - within(x[a], BOX[a]) * within(x[b], BOX[b]);
}
// The share of a cell that the box leaves to the fluid.
fn shareOf(sum: f32, gk: vec3f, rel: vec3f, rc: f32) -> f32 {
  return 1.0 - within(rel.x, BOX.x) * within(rel.y, BOX.y) * within(rel.z, BOX.z);
}
` : geom() + /* wgsl */ `
fn lowerFace(u: vec3i, d: i32) -> f32 {
  var x = (vec3f(u) + 0.5) * DX - bodies[0].pos; x[d] -= 0.5 * DX;
  return faceOpen(x, bodies[0].radius, d);
}
`) + /* wgsl */ `
@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  if (P.nBodies == 0u || any(gid >= vec3u(${g.reach}u))) { return; }
  let u = vec3i(floor(bodies[0].pos * INV_DX)) - ${g.reach / 2} + vec3i(gid);
  var am = vec3f(0.0); var gk = vec3f(0.0); var sum = 0.0;
  for (var d = 0; d < 3; d++) {
    var e = vec3i(0); e[d] = 1;
    am[d] = lowerFace(u, d); let ap = lowerFace(u + e, d);
    gk[d] = am[d] - ap; sum += am[d] + ap;
  }
  let rel = ((vec3f(u) + 0.5) * DX - bodies[0].pos) * INV_DX;
  textureStore(cutT, vec3i(gid), vec4f(am, shareOf(sum, gk, rel, bodies[0].radius * INV_DX)));
}
`;

// ball: the pass for the cells within reach of the ball, which the main pass
// leaves out. It is a separate, small dispatch so that the main shader stays
// short.
const thincWgsl = (g, dir, first, last, clampPhi = true, ball = 0) => head(g) + /* wgsl */ `
@group(0) @binding(0) var<storage, read> vel: array<f32>;   // the component along DIR
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, ${first ? 'read_write' : 'read'}> flag: array<u32>;   // one bit per cell, 4 cells along x per word
@group(0) @binding(3) var<storage, read_write> dst: array<f32>;
@group(0) @binding(4) var<storage, read> sub: array<f32>;   // [0]: cells per unit of velocity in one sub-step, [1]: sub-steps
@group(0) @binding(5) var<uniform> which: vec4f;            // x: the index of this sub-step, y: 1 when the passes run z y x
${first && !ball ? '@group(0) @binding(7) var<storage, read> kind: array<u32>;' + KIND(g) : ''}
// The ball as it was when the velocities were made: centre and radius,
// velocity and mass. The mass is zero when they were made without a ball.
struct Ball { pos: vec3f, radius: f32, vel: vec3f, mass: f32 };
@group(0) @binding(6) var<uniform> B0: Ball;
fn nearBall(c: vec3i) -> bool {
  let rb = (vec3f(c) + 0.5) * DX - B0.pos; let reach = B0.radius + 5.0 * DX;
  return B0.mass > 0.0 && dot(rb, rb) < reach * reach;
}
const DIR = ${dir};
const E = vec3i(${dir === 0 ? 1 : 0}, ${dir === 1 ? 1 : 0}, ${dir === 2 ? 1 : 0});
const EPS = 1e-4;
// A cell with a smaller share of fluid than this has no water fraction to divide by.
const NO_FLUID = 1e-3;

${first && !ball ? 'fn on(c: vec3i, f: f32) -> bool { let kd = kindOf(c); return f >= 0.5 && (kd == 1u || kd == 2u); }' : ''}
const ST = ${[1, g.nx, g.nx * g.ny][dir]};   // index step along DIR
const ND = ${[g.nx, g.ny, g.nz][dir]};       // cells along DIR
// The fraction in cell c for the reconstruction. One cell beyond a tank wall
// it continues linearly from the two cells inside. (Repeating the cell at the
// wall instead made every cell at a wall a uniform mixture along the wall's
// normal: a film on the floor thinner than a cell then weighed on the face
// above it with half its mass, where its surface is below that face's control
// volume, and the pressure that answered pushed its edge outward without end.)
fn phiC(c: vec3i) -> f32 {
  let k = clamp(c, vec3i(0), IDIMS - 1);
  if (all(k == c)) { return src[idx(k)]; }
  return 2.0 * src[idx(k)] - src[idx(clamp(2 * k - c, vec3i(0), IDIMS - 1))];
}
fn pure(f: f32) -> bool { return f < EPS || f > 1.0 - EPS; }
fn lncosh(z: f32) -> f32 { let a = abs(z); return a + log(1.0 + exp(-2.0 * a)) - 0.6931472; }
${ball ? /* wgsl */ `
// ---- cells near the ball ----
@group(0) @binding(7) var cutT: texture_3d<f32>;
// The open areas of the lower faces of cell u and its fluid share. Outside
// the table's box every face is open and the cell is all fluid.
fn cutAt(u: vec3i) -> vec4f {
  let t = u - (vec3i(floor(B0.pos * INV_DX)) - ${ball / 2});
  if (any(t < vec3i(0)) || any(t >= vec3i(${ball}))) { return vec4f(1.0); }
  return textureLoad(cutT, t, 0);
}
// phi is the water fraction of the fluid, and the ball leaves the fluid a
// share of each cell. The velocity on a face is the flux through the whole
// face, a u + (1 - a) V. Water crosses only with the fluid, a u. Moving the
// water with the whole flux carried it along with the ball where the surface
// slides past a cell, which lifted the water at the waterline of a rising
// ball without any force doing the work.
fn bpos() -> vec3f { return B0.pos; }
fn bvel() -> vec3f { return B0.vel; }
// Per axis, the number of passes along it that are complete in this step.
fn passes() -> vec3f {
  ${first ? 'return vec3f(which.x);' : last ? 'return vec3f(which.x) + 1.0 - vec3f(E);' : 'var n = vec3f(which.x); if (which.y > 0.5) { n.z += 1.0; } else { n.x += 1.0; } return n;'}
}
// x: the fluid's share of cell u at this point of the step, which is its
// share at the start plus what the ball's flux through the closed parts of
// the faces has changed in the passes done so far. y: what this pass adds.
fn shareNow(u: vec3i) -> vec2f {
  let ct = cutAt(u);
  // The open area of each lower face minus that of the upper face: the area
  // of the cut as a vector pointing into the ball.
  let gk = ct.xyz - vec3f(cutAt(u + vec3i(1, 0, 0)).x, cutAt(u + vec3i(0, 1, 0)).y, cutAt(u + vec3i(0, 0, 1)).z);
  let v = sub[0] * gk * bvel();
  return vec2f(ct.w + dot(passes(), v), v[DIR]);
}
// The fluid's water fraction in a neighbour u of a swept cell, for the
// reconstruction. A neighbour without fluid takes the swept cell's value.
fn fluidIn(v: vec3i, other: f32) -> f32 {
  if (shareNow(v).x < NO_FLUID) { return other; }
  return src[idx(v)];
}
// Beyond a tank wall the fraction continues linearly, as in phiC().
fn fluidOf(u: vec3i, other: f32) -> f32 {
  let v = clamp(u, vec3i(0), IDIMS - 1);
  let fv = fluidIn(v, other);
  if (all(v == u)) { return fv; }
  return 2.0 * fv - fluidIn(clamp(2 * v - u, vec3i(0), IDIMS - 1), fv);
}
// part() and flux() for cells near the ball. cu is the cell the face belongs
// to and q the position along DIR of the cell that is swept.
fn partB(q: i32, cu: vec3i, s: f32, plus: bool) -> f32 {
  if (s <= 0.0 || q < 0 || q >= ND) { return 0.0; }
  var u = cu; u[DIR] = q;
  // The swept cell's own fraction is used whatever its share: the fluid that
  // leaves it carries it, and where all is water every flux then carries
  // water alone, which keeps the fraction at exactly 1.
  let f = src[idx(u)];
  let fm = fluidOf(u - E, f); let fp = fluidOf(u + E, f);
  if (f < EPS || f > 1.0 - EPS || (fp - f) * (f - fm) <= 0.0) { return f * s; }
  let n = vec3f(fluidOf(u + vec3i(1, 0, 0), f) - fluidOf(u - vec3i(1, 0, 0), f), fluidOf(u + vec3i(0, 1, 0), f) - fluidOf(u - vec3i(0, 1, 0), f), fluidOf(u + vec3i(0, 0, 1), f) - fluidOf(u - vec3i(0, 0, 1), f));
  let bt = 2.3 * abs(n[DIR]) / max(length(n), 1e-12) + 0.01;
  let gam = sign(fp - fm);
  let K = bt * (2.0 * f - 1.0) / gam;
  let xt = log((exp(bt) - exp(K)) / (exp(K) - exp(-bt))) / (2.0 * bt);
  var v: f32;
  if (plus) { v = 0.5 * (s + gam / bt * (lncosh(bt * (1.0 - xt)) - lncosh(bt * (1.0 - s - xt)))); }
  else { v = 0.5 * (s + gam / bt * (lncosh(bt * (s - xt)) - lncosh(bt * xt))); }
  return clamp(v, max(0.0, f - (1.0 - s)), min(s, f));
}
fn fluxB(q0: i32, cu: vec3i, cn: f32) -> f32 {
  var acc = 0.0; var u = cu;
  if (cn > 0.0) {
    let n = i32(floor(cn)); var q = q0 - 1;
    for (var m = 0; m < n; m++) { if (q >= 0) { u[DIR] = q; acc += src[idx(u)]; } q--; }
    return acc + partB(q, cu, cn - f32(n), true);
  }
  let a = -cn; let n = i32(floor(a)); var q = q0;
  for (var m = 0; m < n; m++) { if (q < ND) { u[DIR] = q; acc += src[idx(u)]; } q++; }
  return -(acc + partB(q, cu, a - f32(n), false));
}
// Signed water volume crossing the lower face of the cell at u, in cell
// volumes: the open area times the flux of the fluid's water fraction at the
// fluid's own Courant number.
fn waterB(u: vec3i) -> f32 {
  let q = u[DIR];
  if (q <= 0 || q >= ND) { return 0.0; }
  let a = cutAt(u)[DIR];
  if (a <= 0.0) { return 0.0; }
  let cf = (vel[idx(u)] - (1.0 - a) * bvel()[DIR]) * sub[0];
  return a * fluxB(q, u, clamp(cf / a, -2.9, 2.9));
}
` : ''}

// The cells along DIR are addressed by index j and position q along DIR; cu
// is a cell on the same line (its position along DIR is not used).
// Water volume that leaves cell (j, q) when a fraction s of its width is
// swept out through its upper (plus) or lower face along DIR.
fn part(j: i32, q: i32, cu: vec3i, s: f32, plus: bool) -> f32 {
  if (s <= 0.0 || q < 0 || q >= ND) { return 0.0; }
  let f = src[j];
  var u = cu; u[DIR] = q;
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
// Cells crossed in this sub-step at the lower face of cell (j, q).
fn courant(j: i32, q: i32) -> f32 {
  if (q <= 0 || q >= ND) { return 0.0; }
  return clamp(vel[j] * sub[0], -2.9, 2.9);
}
// Signed water volume crossing the lower face of cell (j, q), in cell
// volumes, for the Courant number cn of that face.
fn flux(j0: i32, q0: i32, cu: vec3i, cn: f32) -> f32 {
  var acc = 0.0;
  if (cn > 0.0) {
    let n = i32(floor(cn)); var j = j0 - ST; var q = q0 - 1;
    for (var m = 0; m < n; m++) { if (q >= 0) { acc += src[j]; } j -= ST; q--; }
    return acc + part(j, q, cu, cn - f32(n), true);
  }
  let a = -cn; let n = i32(floor(a)); var j = j0; var q = q0;
  for (var m = 0; m < n; m++) { if (q < ND) { acc += src[j]; } j += ST; q++; }
  return -(acc + part(j, q, cu, a - f32(n), false));
}
` + (ball ? /* wgsl */ `
@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let c = vec3i(floor(B0.pos * INV_DX)) - ${ball / 2} + vec3i(gid);
  if (!inside(c) || !nearBall(c)) { return; }
  let i = idx(c);
` : CELL) + /* wgsl */ `
  // A sub-step this step does not need does nothing: the volume fraction is
  // in the same buffer before and after a sub-step.
  if (which.x >= sub[1]) { return; }
  let f0 = src[i];
  // The compression term uses one indicator for all three passes of a step,
  // so the three terms sum to (indicator * div u), which is zero in the cells
  // the pressure solve covered. It is off elsewhere, so volume is conserved.
  // It is one bit. The first pass stores it for the two later ones, four
  // cells along x to a word: a word is one row of a workgroup, and the first
  // thread of the row writes it whole, so no atomic operation is needed.
  let wi = (c.x >> 2u) + ${g.nx / 4} * (c.y + ${g.ny} * c.z);
  var ind: f32;
  ${first && !ball ? `ind = f32(on(c, f0));
  if ((c.x & 3) == 0) {
    var bits = u32(ind);
    for (var k = 1; k < 4; k++) { let q = c + vec3i(k, 0, 0); if (q.x < IDIMS.x && on(q, src[i + k])) { bits |= 1u << u32(k); } }
    flag[wi] = bits;
  }` : 'ind = f32((flag[wi] >> u32(c.x & 3)) & 1u);'}
  let q = c[DIR]; let cl = courant(i, q); let ch = courant(i + ST, q + 1);
  // Most cells are far from the interface: the cell and its two neighbours
  // along DIR hold water or air alone and the faces move under one cell. The
  // fluxes are then the donor's fraction times the Courant number, the same
  // numbers flux() returns, without its loops and calls.
  let fm = src[select(i, i - ST, q > 0)]; let fp = src[select(i, i + ST, q < ND - 1)];
  ${ball ? `{
    // The water in the cell is its fluid share times the fraction. The share
    // changes with the pass, and the new fraction is the new water over the
    // new share. Where the fluid is all water the two change by the same
    // amount and the fraction stays 1.
    let sh = shareNow(c); let after = sh.x + sh.y;
    var fb = f0;
    if (after >= NO_FLUID) { fb = (sh.x * f0 + waterB(c) - waterB(c + E) + ind * (ch - cl)) / after; }
    ${last && clampPhi ? 'fb = clamp(fb, 0.0, 1.0);' : ''}
    dst[i] = fb;
  }` : `// The cells within reach of the ball (its radius, the three cells a face
  // can sweep and the neighbours the reconstruction reads) belong to the
  // pass that follows this one.
  if (nearBall(c)) { return; }
  var fl = 0.0; var fh = 0.0;
  if (abs(cl) < 1.0 && abs(ch) < 1.0 && pure(fm) && pure(f0) && pure(fp)) {
    fl = select(f0, fm, cl > 0.0) * cl; fh = select(fp, f0, ch > 0.0) * ch;
  } else { fl = flux(i, q, c, cl); fh = flux(i + ST, q + 1, c, ch); }
  var f = f0 + fl - fh + ind * (ch - cl);
  ${last && clampPhi ? 'f = clamp(f, 0.0, 1.0);' : ''}
  dst[i] = f;`}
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
const floodPackWgsl = (g) => head(g) + floodHead(g) + /* wgsl */ `
@group(0) @binding(0) var<storage, read> phi: array<f32>;
@group(0) @binding(1) var<storage, read_write> air: array<u32>;
@group(0) @binding(2) var<storage, read_write> vol: array<atomic<u32>, 2>;
@group(0) @binding(3) var<uniform> P: Params;
@group(0) @binding(4) var<uniform> bodies: array<Body, ${MAX_BODIES}>;
${bodyAt(g, 5)}
@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let c = vec3i(gid);
  if (c.x >= WX || c.y >= NY || c.z >= NZ) { return; }
  let base = 32 * c.x + ${g.nx} * (c.y + NY * c.z);
  var m = 0u; var sum = 0.0;
  // Near the ball a cell counts the water in the share the ball leaves it,
  // and a cell the ball fills holds no fluid and is not air.
  var near = false;
  if (P.nBodies > 0u) {
    let x0 = vec3f(32.0 * f32(c.x) + 0.5, f32(c.y) + 0.5, f32(c.z) + 0.5) * DX;
    var rel = bodies[0].pos - x0; rel.x -= clamp(rel.x, 0.0, 31.0 * DX);
    let reach = bodies[0].radius + DX;
    near = dot(rel, rel) < reach * reach;
  }
  if (near) {
    for (var b = 0; b < 32; b++) { let f = phi[base + b]; let t = share(vec3i(32 * c.x + b, c.y, c.z)); sum += f * t; m |= u32(f < 0.5 && t > 0.0) << u32(b); }
  } else { for (var b = 0; b < 32; b++) { let f = phi[base + b]; sum += f; m |= u32(f < 0.5) << u32(b); } }
  air[widx(c.x, c.y, c.z)] = m;
  // Total water volume: vol[0] counts 1/64 of a cell and vol[1] what is left
  // of each sum in units of 2^-22 cell, so the total is known to about 1e-10
  // of itself. A 32-bit float would hold it to 1e-7.
  let q = max(sum, 0.0) * 64.0; let whole = floor(q);
  // vol[1] wraps at 2^32 units, which are 1024 cells or 65536 units of
  // vol[0]: on a grid of more than 65536 words the thread that sees the wrap
  // carries it over.
  let part = u32((q - whole) * 65536.0 + 0.5);
  let before = atomicAdd(&vol[1], part);
  atomicAdd(&vol[0], u32(whole) + select(0u, 65536u, before + part < before));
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
// Geometry of a cell cut by a sphere. rel is a position relative to the
// sphere's centre in metres and R its radius.
const geom = () => /* wgsl */ `
// Area of the part of the disc of squared radius r2 about the origin that
// lies in the triangle (origin, p, q), signed by the triangle's orientation.
// Summed over the edges of a polygon it is the area the disc and the polygon
// share. sectorOf is only called with points on or outside the circle.
fn sectorOf(u: vec2f, v: vec2f, r2: f32) -> f32 { return 0.5 * r2 * atan2(u.x * v.y - u.y * v.x, dot(u, v)); }
fn discTri(p: vec2f, q: vec2f, r2: f32) -> f32 {
  // The edge p + t (q - p) meets the circle where a t^2 + 2 b t + c = 0.
  let e = q - p; let a = dot(e, e); let b = dot(p, e); let c = dot(p, p) - r2;
  let disc = b * b - a * c;
  if (disc <= 0.0) { return sectorOf(p, q, r2); }
  let s = sqrt(disc); let t1 = (-b - s) / a; let t2 = (-b + s) / a;
  if (t1 >= 1.0 || t2 <= 0.0) { return sectorOf(p, q, r2); }
  let pa = p + max(t1, 0.0) * e; let pb = p + min(t2, 1.0) * e;
  var area = 0.5 * (pa.x * pb.y - pa.y * pb.x);
  if (t1 > 0.0) { area += sectorOf(p, pa, r2); }
  if (t2 < 1.0) { area += sectorOf(pb, q, r2); }
  return area;
}
// Open area fraction of the face centred at rel with its normal along axis d:
// the face is a square, the sphere cuts its plane in a disc, and the open
// part is the square without the disc. The areas of a cell's faces then
// belong to one cut of the cell by the sphere itself, which is what makes the
// flux condition say that the fluid slides along the surface, and the closed
// areas of the faces across the sphere add up to its cross-section.
fn faceOpen(rel: vec3f, R: f32, d: i32) -> f32 {
  let sc = (length(rel) - R) * INV_DX;
  // The corners are 0.71 cells from the centre of the face.
  if (sc >= 0.71) { return 1.0; }
  if (sc <= -0.71) { return 0.0; }
  let x = rel * INV_DX; let rc = R * INV_DX;
  let r2 = rc * rc - x[d] * x[d];
  if (r2 <= 0.0) { return 1.0; }
  let o = vec2f(x[(d + 1) % 3], x[(d + 2) % 3]);
  let P = array<vec2f, 4>(o + vec2f(-0.5, -0.5), o + vec2f(0.5, -0.5), o + vec2f(0.5, 0.5), o + vec2f(-0.5, 0.5));
  // A square with its four corners in the disc is closed exactly.
  if (max(max(dot(P[0], P[0]), dot(P[1], P[1])), max(dot(P[2], P[2]), dot(P[3], P[3]))) <= r2) { return 0.0; }
  var area = 0.0;
  for (var k = 0; k < 4; k++) { area += discTri(P[k], P[(k + 1) & 3], r2); }
  return clamp(1.0 - area, 0.0, 1.0);
}
// The share of a cell that the sphere leaves to the fluid, from the open
// areas of its faces: sum, the six areas added up; gk, the area of each lower
// face minus that of the upper face, which is the integral of the fluid's
// outward normal over the piece of the sphere in the cell; rel, the cell
// centre from the sphere's centre in cells; rc, the radius in cells. By the
// divergence theorem the volume is a third of the integral of
// (x - cell centre) . n over the boundary: half a cell times the area on
// each face, and on the sphere (centre - cell centre) . gk - R S, where S is
// the area of the piece. S is that of the spherical cap whose integral of
// the normal has the size of gk.
fn shareOf(sum: f32, gk: vec3f, rel: vec3f, rc: f32) -> f32 {
  let n = length(gk);
  let piece = 2.0 * n / (1.0 + sqrt(max(1.0 - n / (${fl(Math.PI)} * rc * rc), 0.0)));
  return clamp(sum / 6.0 + (-dot(rel, gk) - rc * piece) / 3.0, 0.0, 1.0);
}
`;
// The body as the passes of the pressure solve see it, read from the cut
// table (see cutTableWgsl). binding: where the shader binds the table, or
// null if it declares cutT itself.
const bodyAt = (g, binding) => (binding === null ? '' : `@group(0) @binding(${binding}) var cutT: texture_3d<f32>;\n`) + /* wgsl */ `
// The open areas of the lower faces of cell u and its fluid share. Outside
// the table's box every face is open and the cell is all fluid.
fn cutAt(u: vec3i) -> vec4f {
  let t = u - (vec3i(floor(bodies[0].pos * INV_DX)) - ${g.reach / 2});
  if (any(t < vec3i(0)) || any(t >= vec3i(${g.reach}))) { return vec4f(1.0); }
  return textureLoad(cutT, t, 0);
}
// Open area fraction of the face centred at world position x with its normal
// along axis d, and the velocity of the body that covers the rest of it.
fn solid(x: vec3f, d: i32) -> vec4f {
  if (P.nBodies == 0u) { return vec4f(1.0, 0.0, 0.0, 0.0); }
  // The face is the lower one along d of the cell half a cell above x.
  var q = x * INV_DX; q[d] += 0.5;
  let a = cutAt(vec3i(floor(q)))[d];
  return vec4f(a, select(vec3f(0.0), bodies[0].vel, a < 1.0));
}
// Whether cell c or one of its neighbours can be cut by the body.
fn nearCut(c: vec3i) -> bool {
  if (P.nBodies == 0u) { return false; }
  let rel = (vec3f(c) + 0.5) * DX - bodies[0].pos; let reach = bodies[0].radius + 2.0 * DX;
  return dot(rel, rel) < reach * reach;
}
// Share of cell c that the body leaves to the fluid.
fn share(c: vec3i) -> f32 {
  if (P.nBodies == 0u) { return 1.0; }
  return cutAt(c).w;
}
`;
// The density on a face is the mass in the face's control volume, which is
// the half of each of its two cells next to it. The water in a half cell
// comes from the reconstruction that the transport uses (part() there), so a
// water surface inside a cell puts its water in the half it is in. The plain
// mean of the two cells' fractions does not: under a surface 0.3 of a cell
// above a cell boundary it gives the face below 0.65 of water's density where
// the column holds 0.8, and the pressure below then answers a change of the
// surface with half the weight of the water added.
const faceCv = () => /* wgsl */ `
fn lncosh(z: f32) -> f32 { let a = abs(z); return a + log(1.0 + exp(-2.0 * a)) - 0.6931472; }
// The fraction in cell c; beyond a tank wall it continues linearly, as in the
// transport (phiC in thincWgsl).
fn phiCl(c: vec3i) -> f32 {
  let k = clamp(c, vec3i(0), IDIMS - 1);
  if (all(k == c)) { return phi[idx(k)]; }
  return 2.0 * phi[idx(k)] - phi[idx(clamp(2 * k - c, vec3i(0), IDIMS - 1))];
}
// Water fraction of the half of cell c below (plus = false) or above its
// centre along axis d. f is the cell's fraction, with an interface in it.
fn halfWater(c: vec3i, d: i32, plus: bool, f: f32) -> f32 {
  let e = unit(d);
  let fm = phiCl(c - e); let fp = phiCl(c + e);
  if ((fp - f) * (f - fm) <= 0.0) { return f; }
  let n = vec3f(phiCl(c + vec3i(1, 0, 0)) - phiCl(c - vec3i(1, 0, 0)), phiCl(c + vec3i(0, 1, 0)) - phiCl(c - vec3i(0, 1, 0)), phiCl(c + vec3i(0, 0, 1)) - phiCl(c - vec3i(0, 0, 1)));
  let bt = 2.3 * abs(n[d]) / max(length(n), 1e-12) + 0.01;
  let gam = sign(fp - fm);
  let K = bt * (2.0 * f - 1.0) / gam;
  let xt = log((exp(bt) - exp(K)) / (exp(K) - exp(-bt))) / (2.0 * bt);
  var v: f32;
  if (plus) { v = 0.5 * (0.5 + gam / bt * (lncosh(bt * (1.0 - xt)) - lncosh(bt * (0.5 - xt)))); }
  else { v = 0.5 * (0.5 + gam / bt * (lncosh(bt * (0.5 - xt)) - lncosh(bt * xt))); }
  return 2.0 * clamp(v, max(0.0, f - 0.5), min(0.5, f));
}
// Water fraction of the fluid in the control volume of the face between cell
// up and the cell below it along d, whose fractions are fUp and fLow. phi is
// the water fraction of the fluid, so near the ball (cut) each half counts
// with the share of its cell that the ball leaves to the fluid.
fn faceFluid(up: vec3i, d: i32, fUp: f32, fLow: f32, cut: bool) -> f32 {
  var hu = clamp(fUp, 0.0, 1.0); var hl = clamp(fLow, 0.0, 1.0);
  if (hu >= FULL_EPS && hu <= 1.0 - FULL_EPS) { hu = halfWater(up, d, false, hu); }
  if (hl >= FULL_EPS && hl <= 1.0 - FULL_EPS) { hl = halfWater(up - unit(d), d, true, hl); }
  var m = 0.5 * (hu + hl);
  if (cut && nearCut(up)) {
    let t0 = share(up); let t1 = share(up - unit(d));
    if (t0 + t1 >= 1e-6) { m = (t0 * hu + t1 * hl) / (t0 + t1); }
  }
  m = clamp(m, 0.0, 1.0);
  return select(m, 1.0, m > 1.0 - FULL_EPS);
}
`;
const coefWgsl = (g) => head(g) + /* wgsl */ `
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> phi: array<f32>;
@group(0) @binding(2) var<storage, read> open: array<u32>;
@group(0) @binding(3) var lin: sampler;
@group(0) @binding(4) var<uniform> bodies: array<Body, ${MAX_BODIES}>;
@group(0) @binding(5) var<storage, read_write> coef: array<vec4f>;
@group(0) @binding(6) var<storage, read_write> velX: array<f32>;
@group(0) @binding(7) var<storage, read_write> velY: array<f32>;
@group(0) @binding(8) var<storage, read_write> velZ: array<f32>;
@group(0) @binding(9) var<storage, read_write> p: array<f32>;
@group(0) @binding(10) var<storage, read_write> kind: array<atomic<u32>>;
@group(0) @binding(11) var pairA: texture_3d<f32>;
@group(0) @binding(12) var pairB: texture_3d<f32>;
@group(0) @binding(13) var hatA: texture_3d<f32>;
@group(0) @binding(14) var hatB: texture_3d<f32>;
@group(0) @binding(15) var hatC: texture_3d<f32>;
${Q16}${CARRIED}
fn isOpen(c: vec3i) -> bool { return ((open[(c.x >> 5u) + ${g.nx / 32} * (c.y + ${g.ny} * c.z)] >> u32(c.x & 31)) & 1u) == 1u; }
// A cell with fraction f of water holds more air than water by mass. Such a
// cell in open air is air: it is held at p = 0 and its velocity is the
// water's around it. With more water than that it is part of the water and
// in the pressure system.
fn mostlyAir(f: f32) -> bool { return f * P.rhoW < (1.0 - f) * P.rhoA; }
` + NEARW(g) + bodyAt(g, 16) + faceCv() + CELL + /* wgsl */ `
  let f0 = phi[i];
  let open0 = isOpen(c);
  let pin0 = open0 && mostlyAir(f0);
  let cw = carried(c);
  var w = vec3f(0.0);
  var o = vec4f(0.0);
  var sumOpen = 0.0;
  // plain: every face of the cell is fully open and full of water.
  // near: every face has water's coefficient to within NEAR.
  var plain = true; var near = true;
  for (var d = 0; d < 3; d++) {
    var xf = (vec3f(c) + 0.5) * DX;
    if (c[d] < IDIMS[d] - 1) {
      var xp = xf; xp[d] += 0.5 * DX; let sp = solid(xp, d).x; sumOpen += sp;
      let fu = faceFluid(c + unit(d), d, phi[i + STR[d]], f0, true);
      if (sp < 1.0 || fu < 1.0) { plain = false; near = near && isNear(sp / mix(P.rhoA, P.rhoW, fu), P.cw); }
    }
    if (c[d] == 0) { w[d] = 0.0; continue; }
    xf[d] -= 0.5 * DX;
    let nb = i - STR[d];
    let fn_ = phi[nb];
    let s = solid(xf, d);
    let fw = faceFluid(c, d, f0, fn_, true);
    let rn = mix(P.rhoA, P.rhoW, fw);
    o[d] = s.x / rn;
    if (s.x < 1.0 || fw < 1.0) { plain = false; near = near && isNear(o[d], P.cw); }
    sumOpen += s.x;
    // The correction is the momentum the first look-up lost: the velocity
    // difference times the mass it was measured on, which is the mass that
    // was at the face before the transport. The face keeps the share of it
    // that belongs to mass still there. (Applied as a velocity whatever the
    // mass, it gave water that arrived at a face the speed of the air that
    // was there before: the kinetic energy of a dam break run at 1/960 s
    // grew to 4.2 times the potential energy it started with.)
    let kept = min(cw.r0[d], q16(vec3f(rn)).x) / q16(vec3f(rn)).x;
    var u = clamp(cw.first[d] + kept * cw.corr[d], cw.lo[d], cw.hi[d]);
    if (d == 1 && !(pin0 && isOpen(c - unit(d)) && mostlyAir(fn_))) { u -= P.g * P.dt; }
    // The fluid's velocity through the open part of the face. A closed face
    // carries the body's velocity.
    w[d] = select(s.yzw[d], u, s.x > 0.0);
  }
  var cls = 0.0;
  if (sumOpen == 0.0) { cls = 4.0; } else if (pin0) { cls = 3.0; } else if (open0) { cls = 2.0; } else if (f0 >= 0.5) { cls = 1.0; }
  o.w = cls;
  // A cell outside the system holds p = 0 for its neighbours.
  if (cls > 2.5) { p[sidx(c)] = 0.0; }
  coef[i] = o;
  var kd = 2u;
  if (cls > 3.5) { kd = 3u; } else if (cls > 2.5) { kd = 0u; } else if (cls == 1.0 && plain) { kd = 1u; }
  var kp = kd;
  if (kd == 2u && cls == 1.0 && near) { kp = 1u; }
  let sh = 4u * u32(c.x & 7); let wi = (c.x >> 3u) + ${g.nx / 8} * (c.y + ${g.ny} * c.z);
  atomicAnd(&kind[wi], ~(15u << sh)); atomicOr(&kind[wi], (kd | (kp << 2u)) << sh);
  velX[i] = w.x; velY[i] = w.y; velZ[i] = w.z;
}
`;

// ---- pressure solve ---------------------------------------------------------
// S x = b with S = A + (dx^3 / M) G G^T. A is the pressure operator of water
// and air. Column k of G is, per cell, the open area of the lower face minus
// that of the upper face along axis k: the volume the body pushes out of the
// cell per unit of its velocity, and by the same numbers the pressure force on
// the body per unit of the cell's pressure.
const GK = /* wgsl */ `
// A face is cut only if its centre is within radius + dx / 2 of the body, so
// a cell further than this from it has no cut face.
fn nearBody(c: vec3i) -> bool {
  if (P.nBodies == 0u) { return false; }
  let rel = (vec3f(c) + 0.5) * DX - bodies[0].pos; let reach = bodies[0].radius + 1.5 * DX;
  return dot(rel, rel) < reach * reach;
}
fn gkAt(c: vec3i) -> vec3f {
  var gk = vec3f(0.0);
  if (!nearBody(c)) { return gk; }
  let xc = (vec3f(c) + 0.5) * DX;
  for (var d = 0; d < 3; d++) {
    var am = 1.0; var ap = 1.0;
    if (c[d] > 0) { var x = xc; x[d] -= 0.5 * DX; am = solid(x, d).x; }
    if (c[d] < IDIMS[d] - 1) { var x = xc; x[d] += 0.5 * DX; ap = solid(x, d).x; }
    gk[d] = am - ap;
  }
  return gk;
}
`;
// sv = (S V)[i] for cell c. cgs[0].xyz holds (dx^3 / M) G^T V, summed by the
// bodyDot pass.
const applyS = (V) => STENCIL(V) + /* wgsl */ `
    var sv = dg * ${V}[i] - nbs;
    let gk = gkAt(c);
    if (any(gk != vec3f(0.0))) { sv += dot(gk, cgs[0].xyz); }
`;

// Residual of the last step's pressure: r = b - S x, where b is minus the
// divergence of the transported velocity.
// Transport and the unfinished pressure solve lose or gain a little water in
// violent motion (about 1.5e-4 of the volume per step while the ball is
// thrashed, half of it where the transport clips the fraction to [0, 1] and
// half from the divergence the solve leaves). The total is counted every
// step, and what is missing is returned in the next one as a uniform
// expansion rate of the water.
const residWgsl = (g) => head(g) + /* wgsl */ `
@group(0) @binding(0) var<storage, read> velX: array<f32>;
@group(0) @binding(1) var<storage, read> coef: array<vec4f>;
@group(0) @binding(2) var<storage, read> x: array<f32>;
@group(0) @binding(3) var<storage, read_write> r: array<f32>;
@group(0) @binding(4) var<uniform> P: Params;
@group(0) @binding(5) var<storage, read_write> vol: array<atomic<u32>, 2>;
@group(0) @binding(6) var<uniform> bodies: array<Body, ${MAX_BODIES}>;
@group(0) @binding(7) var<uniform> cgs: array<vec4f, 4>;
@group(0) @binding(8) var<storage, read> kind: array<u32>;
@group(0) @binding(9) var<storage, read> velY: array<f32>;
@group(0) @binding(10) var<storage, read> velZ: array<f32>;
fn velComp(i: i32, d: i32) -> f32 { if (d == 0) { return velX[i]; } if (d == 1) { return velY[i]; } return velZ[i]; }
` + KIND(g) + bodyAt(g, 11) + GK + SCELL + /* wgsl */ `
  let kd = kindOf(c);
  if (kd == 0u || kd == 3u) { r[i] = 0.0; return; }
  let n = idx(c);
  // Missing volume in cells, and the expansion rate that returns it in one step.
  // The whole units that vol[1] holds (see the pack pass) go to vol[0]
  // first, so both differences are small integers.
  let low = atomicLoad(&vol[1]);
  let missing = f32(i32(P.volA - (atomicLoad(&vol[0]) + (low >> 16u)))) / 64.0 + f32(i32(P.volB - (low & 0xffffu))) / 4194304.0;
  let rate = P.volGain * missing / (max(P.volTarget, 1.0) * P.dt);
  // Flux through a face: the fluid through its open part and the body through
  // the rest.
  let v = vec3f(velX[n], velY[n], velZ[n]);
  var div = 0.0;
  if (nearBody(c)) {
    let xc = (vec3f(c) + 0.5) * DX;
    for (var d = 0; d < 3; d++) {
      if (c[d] > 0) { var x = xc; x[d] -= 0.5 * DX; let s = solid(x, d); div -= s.x * v[d] + (1.0 - s.x) * s.yzw[d]; }
      if (c[d] < IDIMS[d] - 1) { var x = xc; x[d] += 0.5 * DX; let s = solid(x, d); div += s.x * velComp(n + STR[d], d) + (1.0 - s.x) * s.yzw[d]; }
    }
  } else {
    div = -(v.x + v.y + v.z);
    if (c.x < IDIMS.x - 1) { div += velX[n + STR.x]; }
    if (c.y < IDIMS.y - 1) { div += velY[n + STR.y]; }
    if (c.z < IDIMS.z - 1) { div += velZ[n + STR.z]; }
  }
` + applyS('x') + /* wgsl */ `
  let src = select(0.0, rate * DX, abs(cls - 1.0) < 0.5);
  r[i] = (src - div) * P.pk - sv;
}
`;

// After the solve: the pressure gradient changes the fluid's velocity u at
// every open face. Two fields come out. The flux through the whole face, the
// fluid through its open part and the body through the rest, is divergence
// free and carries the volume fraction. Momentum transport takes u itself, so
// the body's surface does not drag the water along it.
const projectWgsl = (g) => head(g) + /* wgsl */ `
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> p: array<f32>;
@group(0) @binding(2) var<storage, read> phi: array<f32>;
@group(0) @binding(3) var<storage, read_write> velX: array<f32>;
@group(0) @binding(4) var pairA: texture_storage_3d<rgba16float, write>;
@group(0) @binding(5) var pairB: texture_storage_3d<rgba16float, write>;
@group(0) @binding(6) var<storage, read_write> fastest: atomic<u32>;
@group(0) @binding(7) var<storage, read> bodies: array<Body, ${MAX_BODIES}>;
@group(0) @binding(8) var<storage, read_write> velY: array<f32>;
@group(0) @binding(9) var<storage, read_write> velZ: array<f32>;
@group(0) @binding(11) var<storage, read> kind: array<u32>;
@group(0) @binding(12) var wetA: texture_storage_3d<rgba16float, write>;
@group(0) @binding(13) var wetB: texture_storage_3d<rgba16float, write>;
${KIND(g)}${Q16}` + bodyAt(g, 10) + faceCv() + /* wgsl */ `
fn sys(bits: u32) -> bool { let kd = bits & 3u; return kd == 1u || kd == 2u; }
// What a cell adds to the table of the velocity around open air (see
// wetPushWgsl): momentum and density of its three lower faces, for the
// faces that touch a cell of the system.
struct Share { m: vec3f, r: vec3f };
var<workgroup> shares: array<Share, 64>;
fn cell(c: vec3i) -> Share {
  let i = idx(c);
  var w = vec3f(velX[i], velY[i], velZ[i]);
  let f0 = phi[i];
  let pi = p[sidx(c)];
  var rho = vec3f(mix(P.rhoA, P.rhoW, clamp(f0, 0.0, 1.0)));
  var uf = vec3f(0.0);
  for (var d = 0; d < 3; d++) {
    if (c[d] == 0) { w[d] = 0.0; continue; }
    let nb = i - STR[d];
    var xf = (vec3f(c) + 0.5) * DX; xf[d] -= 0.5 * DX;
    rho[d] = mix(P.rhoA, P.rhoW, faceFluid(c, d, f0, phi[nb], true));
    // solid() returns the body's new velocity here.
    let s = solid(xf, d);
    var u = s.yzw[d];
    if (s.x > 0.0) { u = clamp(w[d] - (pi - p[sidx(c - unit(d))]) / (P.pk * rho[d]), -P.vmax, P.vmax); }
    uf[d] = u;
    w[d] = s.x * u + (1.0 - s.x) * s.yzw[d];
  }
  velX[i] = w.x; velY[i] = w.y; velZ[i] = w.z;
  // Largest velocity component in mm/s, read back to choose the number of
  // transport sub-steps.
  let sp = u32(max(abs(w.x), max(abs(w.y), abs(w.z))) * 1000.0);
  if (sp > atomicLoad(&fastest)) { atomicMax(&fastest, sp); }
  // The textures hold 16-bit floats, and a GPU may round towards zero when it
  // stores into them (a Radeon 760M does). Velocity is momentum over density
  // read back from them every step, so that rounding shrank the momentum by
  // 2.4e-4 of itself per step on average and the density of water (998 stored
  // as 997.5) by 5e-4. Both are rounded to nearest here, and the momentum is
  // made from the rounded density, so the ratio has no bias.
  let rq = q16(rho); let mq = q16(rq * uf);
  textureStore(pairA, c, vec4f(mq.x, rq.x, mq.y, rq.y));
  textureStore(pairB, c, vec4f(mq.z, rq.z, 0.0, 0.0));
  var ok = vec3<bool>(sys(kindBits(c)));
  if (!ok.x) { ok = vec3<bool>(sys(kindBits(c - vec3i(1, 0, 0))), sys(kindBits(c - vec3i(0, 1, 0))), sys(kindBits(c - vec3i(0, 0, 1)))); }
  ok = ok & (c > vec3i(0));
  return Share(select(vec3f(0.0), mq, ok), select(vec3f(0.0), rq, ok));
}
// The table's first level is written here, where the values are at hand:
// the cells of a block of 2 are in one workgroup, which sums their shares.
@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let c = vec3i(gid);
  var s = Share(vec3f(0.0), vec3f(0.0));
  if (inside(c)) { s = cell(c); }
  shares[lid.x + 4u * (lid.y + 4u * lid.z)] = s;
  workgroupBarrier();
  if (any((lid & vec3u(1u)) != vec3u(0u)) || !inside(c)) { return; }
  var m = vec3f(0.0); var r = vec3f(0.0);
  for (var e = 0u; e < 8u; e++) {
    let k = (lid.x + (e & 1u)) + 4u * ((lid.y + ((e >> 1u) & 1u)) + 4u * (lid.z + (e >> 2u)));
    m += shares[k].m; r += shares[k].r;
  }
  // A quarter of the block's mean, so that the sum of the four levels stays
  // in the range of the 16-bit floats of the textures.
  let mq = q16(m / 32.0); let rq = q16(r / 32.0);
  textureStore(wetA, c / 2, vec4f(mq.x, rq.x, mq.y, rq.y));
  textureStore(wetB, c / 2, vec4f(mq.z, rq.z, 0.0, 0.0));
}
`;

// Free slip at the ball, for the velocity transport. The transport reads the
// fluid's velocity at points next to the surface and at faces the surface has
// just uncovered, so the field has to continue into the ball. The wall says
// how: the normal velocity is the ball's, and a fluid without viscosity gains
// no vorticity at the wall, so the tangential velocity relative to the ball
// times the distance r from the centre has no gradient along the normal. Each
// closed face therefore takes the fluid's velocity at its mirror image in the
// surface (at 2R - r), with the normal part reversed and the tangential part
// times (2R - r) / r, and the density found there. Faces deeper than half the
// radius take the ball's velocity. This pass rewrites the texels of the cells
// around the ball that have a closed face.
const bodySlipWgsl = (g, span) => head(g) + /* wgsl */ `
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> bodies: array<Body, ${MAX_BODIES}>;
@group(0) @binding(2) var<storage, read> phi: array<f32>;
@group(0) @binding(3) var<storage, read> velX: array<f32>;
@group(0) @binding(4) var<storage, read> velY: array<f32>;
@group(0) @binding(5) var<storage, read> velZ: array<f32>;
@group(0) @binding(6) var pairA: texture_storage_3d<rgba16float, write>;
@group(0) @binding(7) var pairB: texture_storage_3d<rgba16float, write>;
const SPAN = ${span};
${g.box ? `const BOXM = vec3f(${g.box.map(fl).join(', ')});   // half the box's size in metres` : ''}
fn velComp(i: i32, d: i32) -> f32 { if (d == 0) { return velX[i]; } if (d == 1) { return velY[i]; } return velZ[i]; }
${Q16}` + bodyAt(g, 8) + faceCv() + /* wgsl */ `
// The fluid's velocity and density on the lower face of cell c along d, and
// 1 if the face has an open part. The velocity buffers hold the flux through
// the whole face, a u + (1 - a) V.
fn faceOf(c: vec3i, d: i32, own: bool) -> vec3f {
  if (!inside(c) || c[d] == 0) { return vec3f(0.0); }
  var xf = (vec3f(c) + 0.5) * DX; xf[d] -= 0.5 * DX;
  let s = solid(xf, d);
  if (s.x == 0.0) { return vec3f(0.0); }
  let i = idx(c);
  // A cell's own face gets the density the projection wrote. A face read for
  // an image is outside the ball, where the shares matter only if the water
  // surface crosses a cut cell.
  let fw = faceFluid(c, d, phi[i], phi[i - STR[d]], own);
  return vec3f((velComp(i, d) - (1.0 - s.x) * s.yzw[d]) / s.x, mix(P.rhoA, P.rhoW, fw), 1.0);
}
// Momentum, density and weight of component d at position q (in cells),
// interpolated from the faces with an open part.
fn openAt(q: vec3f, d: i32) -> vec3f {
  var t = q - 0.5; t[d] += 0.5;
  let base = vec3i(floor(t)); let fr = t - vec3f(base);
  var sum = vec3f(0.0);
  for (var e = 0; e < 8; e++) {
    let o = vec3i(e & 1, (e >> 1) & 1, e >> 2);
    let f = faceOf(base + o, d, false);
    let w3 = mix(1.0 - fr, fr, vec3f(o));
    sum += w3.x * w3.y * w3.z * f.z * vec3f(f.x * f.y, f.y, 1.0);
  }
  return sum;
}
@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  if (P.nBodies == 0u || any(gid >= vec3u(u32(SPAN)))) { return; }
  let B = bodies[0];
  let c = vec3i(floor((B.pos - B.radius) * INV_DX)) - 1 + vec3i(gid);
  ${g.box ? 'if (!inside(c)) { return; }' : `// A cell whose centre is more than 1.21 cells outside the surface has no
  // closed face: its faces are half a cell from it and a face is open when
  // its centre is 0.71 cells outside.
  if (!inside(c) || length((vec3f(c) + 0.5) * DX - B.pos) - B.radius > 1.21 * DX) { return; }`}
  {
    var uf = vec3f(0.0); var rho = vec3f(mix(P.rhoA, P.rhoW, clamp(phi[idx(c)], 0.0, 1.0)));
    var closed = false;
    for (var d = 0; d < 3; d++) {
      if (c[d] == 0) { continue; }
      let own = faceOf(c, d, true);
      if (own.z > 0.0) { uf[d] = own.x; rho[d] = own.y; continue; }
      closed = true;
      var xf = (vec3f(c) + 0.5) * DX; xf[d] -= 0.5 * DX;
      ${g.box ? `// The box (option box): the face takes the fluid's velocity at its
      // mirror image in the nearest face of the box that has fluid on it (one
      // inside the tank), with the normal part reversed. A flat wall leaves
      // the tangential part as it is.
      let rel = xf - B.pos;
      uf[d] = B.vel[d]; rho[d] = P.rhoA;
      var depth = 1e9; var ax = -1; var sg = 0.0;
      for (var a = 0; a < 3; a++) {
        for (var k = 0; k < 2; k++) {
          let sk = f32(2 * k - 1);
          let plane = (B.pos[a] + sk * BOXM[a]) * INV_DX;
          if (plane < 1e-4 || plane > DIMS[a] - 1e-4) { continue; }
          let dk = BOXM[a] - sk * rel[a];
          if (dk < depth) { depth = dk; ax = a; sg = sk; }
        }
      }
      if (ax < 0) { continue; }
      var xm = xf; xm[ax] += 2.0 * sg * depth;
      let qm = clamp(xm * INV_DX, vec3f(0.0), DIMS);
      var um = B.vel;
      for (var e = 0; e < 3; e++) {
        let s = openAt(qm, e);
        if (s.z > 0.0 && s.y > 0.0) { um[e] = s.x / s.y; if (e == d) { rho[d] = s.y / s.z; } }
      }
      var ur = um - B.vel; ur[ax] = -ur[ax];
      uf[d] = (B.vel + ur)[d];` : `let rel = xf - B.pos; let r = length(rel);
      uf[d] = B.vel[d]; rho[d] = P.rhoA;
      if (r < 0.5 * B.radius) { continue; }
      let nrm = rel / r;
      let qm = clamp((B.pos + (2.0 * B.radius - r) * nrm) * INV_DX, vec3f(0.0), DIMS);
      var um = B.vel;
      for (var e = 0; e < 3; e++) {
        let s = openAt(qm, e);
        if (s.z > 0.0 && s.y > 0.0) { um[e] = s.x / s.y; if (e == d) { rho[d] = s.y / s.z; } }
      }
      let ur = um - B.vel; let un = dot(ur, nrm) * nrm;
      uf[d] = (B.vel - un + (ur - un) * ((2.0 * B.radius - r) / r))[d];`}
    }
    if (!closed) { return; }
    let rq = q16(rho); let mq = q16(rq * uf);
    textureStore(pairA, c, vec4f(mq.x, rq.x, mq.y, rq.y));
    textureStore(pairB, c, vec4f(mq.z, rq.z, 0.0, 0.0));
  }
}
`;

// The pressure of a cell belongs to the cell's centre, and the solve sums it
// over the closed face areas (G) as the force on the ball. The piece of the
// hull in the cell is not at the centre. Between the two the pressure changes
// by rho (g - Du/Dt) times the distance, and gravity's part of that is known.
// Integrated over the piece it is, by the divergence theorem, g times (the
// mass of fluid the ball's part of the cell displaces - the weight the closed
// parts of the cell's upper and lower faces already carry in the solve, which
// is half a cell of fluid on each). The cell's two halves, below and above
// its centre, have the densities the face densities are made from (faceCv),
// and the ball's volume is divided between them as a cross-section that is
// quadratic in height divides it: half each, plus or minus an eighth of the
// difference of the two closed areas. Without this term the lift on a
// floating ball is rho g times the ball's volume as the face areas sample
// it, whose change with height is wrong by up to dx / radius. The part from
// the fluid's acceleration is not known before the solve and is left out.
// The pass runs after the ball has moved and the cut table and the water are
// those of the solve, and adds the force to the ball's velocity as the weight
// was added.
const bodyHullWgsl = (g, span) => head(g) + /* wgsl */ `
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read_write> bodies: array<Body, ${MAX_BODIES}>;
@group(0) @binding(2) var<storage, read> phi: array<f32>;
const SPAN = ${span};
var<workgroup> part: array<f32, 256>;
` + bodyAt(g, 3) + faceCv() + /* wgsl */ `
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) t: u32) {
  let B = bodies[0];
  let lo = vec3i(floor((B.pos - B.radius) * INV_DX)) - 1;
  var w = 0.0;
  for (var n = i32(t); n < SPAN * SPAN * SPAN; n += 256) {
    let c = lo + vec3i(n % SPAN, (n / SPAN) % SPAN, n / (SPAN * SPAN));
    if (!inside(c)) { continue; }
    let ct = cutAt(c);
    let below = 1.0 - ct.y; let above = 1.0 - cutAt(c + vec3i(0, 1, 0)).y;
    if (ct.w >= 1.0 && below + above == 0.0) { continue; }
    let f = clamp(phi[idx(c)], 0.0, 1.0);
    var fl = f; var fu = f;
    if (f >= FULL_EPS && f <= 1.0 - FULL_EPS) { fl = halfWater(c, 1, false, f); fu = halfWater(c, 1, true, f); }
    let rl = mix(P.rhoA, P.rhoW, fl); let ru = mix(P.rhoA, P.rhoW, fu);
    let half = 0.5 * (1.0 - ct.w); let tilt = 0.125 * (below - above);
    w += rl * (half + tilt - 0.5 * below) + ru * (half - tilt - 0.5 * above);
  }
  part[t] = w;
  workgroupBarrier();
  if (t != 0u || P.nBodies == 0u) { return; }
  var sum = 0.0;
  for (var k = 0; k < 256; k++) { sum += part[k]; }
  let lift = P.g * DX * DX * DX * sum;
  bodies[0].vel.y = B.vel.y + P.dt * lift / B.inertia;
  bodies[0].lift = lift;
}
`;
// (dx^3 / M) G^T v into cgs[0], summed over the cells around the body by 256
// threads. span: the side of the cube of cells summed; 0 for a body that
// does not move (the box), whose sum is zero.
const bodyDotWgsl = (g, span) => head(g) + /* wgsl */ `
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> v: array<f32>;
@group(0) @binding(2) var<storage, read> bodies: array<Body, ${MAX_BODIES}>;
@group(0) @binding(3) var<storage, read_write> cgs: array<vec4f, 4>;
const SPAN = ${Math.max(span, 1)};
const CELLS = ${span ** 3};
var<workgroup> pF: array<vec3f, 256>;
` + bodyAt(g, 4) + GK + /* wgsl */ `
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) t: u32) {
  let B = bodies[0];
  let lo = vec3i(floor((B.pos - B.radius) * INV_DX)) - 1;
  var F = vec3f(0.0);
  for (var n = i32(t); n < CELLS; n += 256) {
    let c = lo + vec3i(n % SPAN, (n / SPAN) % SPAN, n / (SPAN * SPAN));
    if (!inside(c)) { continue; }
    F += v[sidx(c)] * gkAt(c);
  }
  pF[t] = F;
  workgroupBarrier();
  if (t != 0u) { return; }
  var sum = vec3f(0.0);
  if (P.nBodies > 0u) {
    for (var k = 0; k < 256; k++) { sum += pF[k]; }
    sum *= DX * DX * DX / B.inertia;
  }
  cgs[0] = vec4f(sum, 0.0);
}
`;

// t = S z, and per workgroup the sums of r z, z t and z s (s = S d of the
// last iteration), which give the step length and the next direction.
// first: the first iteration of a step has no last direction, and s is not
// read. keep: false when nothing reads t afterwards (the last iteration of
// a step), and t is not stored.
const matvecWgsl = (g, wg, first, keep = true) => head(g) + ['var<storage, read> coef: array<vec4f>', 'var<storage, read> z: array<f32>', 'var<storage, read> r: array<f32>',
  'var<storage, read_write> part: array<vec4f>', 'var<uniform> cgs: array<vec4f, 4>', 'var<uniform> P: Params', `var<uniform> bodies: array<Body, ${MAX_BODIES}>`,
  'var<storage, read> kind: array<u32>', 'var cutT: texture_3d<f32>', ...(keep ? ['var<storage, read_write> t: array<f32>'] : []), ...(first ? [] : ['var<storage, read> s: array<f32>'])]
  .map((v, k) => `@group(0) @binding(${k}) ${v};\n`).join('') + /* wgsl */ `
var<workgroup> ws: array<vec3f, 64>;
` + KIND(g) + bodyAt(g, null) + GK + /* wgsl */ `
@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(local_invocation_index) li: u32, @builtin(workgroup_id) wid: vec3u) {
  let c = vec3i(gid);
  var acc = vec3f(0.0);
  if (inside(c)) {
    let i = sidx(c);
    let kd = kindOf(c);
    if (kd == 0u || kd == 3u) { ${keep ? 't[i] = 0.0;' : ''} } else {
` + applyS('z') + /* wgsl */ `
      let zi = z[i];
      ${keep ? 't[i] = sv;' : ''}
      acc = vec3f(r[i] * zi, zi * sv, ${first ? '0.0' : 'zi * s[i]'});
    }
  }
  ws[li] = acc;
  workgroupBarrier();
  if (li == 0u) {
    var a = vec3f(0.0);
    for (var k = 0; k < 64; k++) { a += ws[k]; }
    part[wid.x + ${wg[0]}u * (wid.y + ${wg[1]}u * wid.z)] = vec4f(a, 0.0);
  }
}
`;
// Step length alpha and direction weight beta from the sums. The new
// direction d = z + beta d_old is made conjugate to the old one explicitly
// (beta = -z.S d_old / d_old.S d_old), which does not rely on the
// preconditioner being exactly symmetric.
// cgs[1] = (alpha, beta, d.S d, r.z).
const reduceWgsl = (count, first) => /* wgsl */ `
@group(0) @binding(0) var<storage, read> part: array<vec4f>;
@group(0) @binding(1) var<storage, read_write> cgs: array<vec4f, 4>;
var<workgroup> ws: array<vec3f, 64>;
@compute @workgroup_size(64)
fn main(@builtin(local_invocation_index) t: u32) {
  var a = vec3f(0.0);
  for (var i = i32(t); i < ${count}; i += 64) { a += part[i].xyz; }
  ws[t] = a;
  workgroupBarrier();
  if (t != 0u) { return; }
  a = vec3f(0.0);
  for (var k = 0; k < 64; k++) { a += ws[k]; }
  var beta = 0.0;
  ${first ? '' : 'let old = cgs[1].z; if (old > 0.0) { beta = -a.z / old; }'}
  let delta = a.y + beta * a.z;
  var alpha = 0.0;
  if (delta > 0.0) { alpha = a.x / delta; }
  cgs[1] = vec4f(alpha, beta, delta, a.x);
}
`;
// d = z + beta d, s = t + beta s, x += alpha d, r -= alpha s, in the cells of
// the system. Outside it z and t are zero and nothing reads d or s, so those
// cells are left alone, which is 40% of the tank at rest. mode:
//   'first'  beta is zero in the first iteration of a step: d = z, s = t
//   'mid'    the general update
//   'last'   the last iteration of a step only needs x
//   'two'    the first iteration of a step of two. The second V cycle writes
//            its z into another array, so this one's z and t stay as d and s
//            and are not copied: x += alpha z, r -= alpha t.
const updateWgsl = (g, mode) => {
  const first = mode === 'first', last = mode === 'last', two = mode === 'two';
  const vars = ['var<uniform> cgs: array<vec4f, 4>', 'var<storage, read> z: array<f32>', 'var<storage, read> kind: array<u32>', 'var<storage, read_write> x: array<f32>',
    ...(two ? [] : [`var<storage, ${last ? 'read' : 'read_write'}> d: array<f32>`]),
    ...(last ? [] : ['var<storage, read> t: array<f32>', 'var<storage, read_write> r: array<f32>']), ...(first || mode === 'mid' ? ['var<storage, read_write> s: array<f32>'] : [])];
  return head(g) + vars.map((v, k) => `@group(0) @binding(${k}) ${v};\n`).join('') + KIND(g) + SCELL + /* wgsl */ `
  let kd = kindOf(c);
  if (kd == 0u || kd == 3u) { return; }
  let k = cgs[1];
  let dn = ${first || two ? 'z[i]' : 'z[i] + k.y * d[i]'};
  ${last ? 'x[i] += k.x * dn;' : `let sn = ${first || two ? 't[i]' : 't[i] + k.y * s[i]'}; ${two ? '' : 'd[i] = dn; s[i] = sn; '}x[i] += k.x * dn; r[i] -= k.x * sn;`}
}
`;
};
const smoothFineWgsl = (g, color, first, w = 1) => head(g) + /* wgsl */ `
@group(0) @binding(0) var<storage, read> coef: array<vec4f>;
@group(0) @binding(1) var<storage, read> f: array<f32>;
@group(0) @binding(2) var<storage, read_write> u: array<f32>;
@group(0) @binding(3) var<storage, read> kind: array<u32>;
@group(0) @binding(4) var<uniform> P: Params;
` + KIND(g) + /* wgsl */ `
// One thread per cell of this colour.
@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let sg = vec3i(gid);
  if (sg.x >= HX || sg.y >= IDIMS.y || sg.z >= IDIMS.z) { return; }
  let c = vec3i(2 * sg.x + ((sg.y + sg.z + ${color}) & 1), sg.y, sg.z);
  let i = ${color} * HALF + sg.x + HX * (sg.y + IDIMS.y * sg.z);
  let kd = kindPre(c);
  if (kd == 0u || kd == 3u) { ${first ? 'u[i] = 0.0; ' : ''}return; }
` + STENCIL('u', true) + /* wgsl */ `
  // The first sweep of a cycle on colour 0 has zeros for neighbours.
  if (dg > 0.0) {
    let gs = (f[i]${first && color === 0 ? '' : ' + nbs'}) / dg;
    u[i] = ${w === 1 ? 'gs' : first ? `${fl(w)} * gs` : `u[i] + ${fl(w)} * (gs - u[i])`};
  }${first ? ' else { u[i] = 0.0; }' : ''}
}
`;

// Coarse level operator C, four vec4 per cell:
//   [0]      x: coupling between the cell's air and water unknowns
//            y, z: coupling of air and of water to cells held at p = 0
//   [1 + d]  coupling across the lower face in direction d:
//            air-air, air-water, water-air, water-water (this cell first)
// D, two vec4 per cell: the diagonal (air, water, air-water coupling) and the
// inverse of that 2 x 2 block (air-air, water-water, air-water).
// Coarse vectors hold one vec2 per cell: (air, water).
// K, one u32 per cell: 0 no unknown, 2 a cell whose couplings are in C, and
// 1 a cell made only of fine cells of kind 1 (plain water). A plain cell has
// a water unknown only, coupled to each neighbour's water unknown by
// 2^level / rhoW (WL), so it loads no coefficients. Level 1 moves 64 bytes of
// C per cell where the fine level moves 4, and most of the tank is plain.
const coarseHead = (L) => /* wgsl */ `
const CN = vec3i(${L.nx}, ${L.ny}, ${L.nz});
const CSTR = vec3i(1, ${L.nx}, ${L.nx * L.ny});
const WL = ${fl(L.w)};
fn cix(c: vec3i) -> i32 { return c.x + ${L.nx} * (c.y + ${L.ny} * c.z); }
const NCC = ${L.nx * L.ny * L.nz};
`;
// Sum of coupling times neighbour value, reading values from array X (offset OFF).
// A neighbour's value is loaded only if something couples to it: cells in
// open air hold nothing.
const offdFn = (X, off = '0', name = 'C') => /* wgsl */ `
fn offd(c: vec3i) -> vec2f {
  let ci = cix(c);
  var t = vec2f(0.0);
${[0, 1, 2].map((e) => { const a = 'xyz'[e]; return `
  if (c.${a} > 0) {
    let k = ${name}[4 * ci + ${1 + e}];
    if (any(k != vec4f(0.0))) { let v = ${X}[${off} + ci - CSTR.${a}]; t += vec2f(k.x * v.x + k.y * v.y, k.z * v.x + k.w * v.y); }
  }
  if (c.${a} < CN.${a} - 1) {
    let k = ${name}[4 * (ci + CSTR.${a}) + ${1 + e}];
    if (any(k != vec4f(0.0))) { let v = ${X}[${off} + ci + CSTR.${a}]; t += vec2f(k.x * v.x + k.z * v.y, k.y * v.x + k.w * v.y); }
  }`; }).join('')}
  return t;
}
`;
// Vectors of a coarse level (right side f, unknown x) hold an air and a water
// value per cell. On the bottom level, which one workgroup solves, they are
// one vec2 per cell in x, y, z order. On a level with a smoother (L.packed)
// they are stored as the fine level's fields are: all water values, then all
// air values, each with the cells of even x + y + z first and x halved. A
// sweep over one colour then reads one half of the water values and writes
// the other half densely, and a plain cell, which has no air unknown, moves
// 4 bytes per value where a vec2 moved 8. The air value of a plain cell
// stays zero.
// vec(L): the WGSL type, the index of cell c (an identifier), and reading
// and writing the pair (air, water) at an index.
const vec = (L) => {
  const n = L.nx * L.ny * L.nz;
  if (!L.packed) return {
    type: 'array<vec2f>', at: (c) => `(${c}.x + ${L.nx} * (${c}.y + ${L.ny} * ${c}.z))`,
    get: (X, i) => `${X}[${i}]`, water: (X, i) => `${X}[${i}].y`, air: (X, i) => `${X}[${i}].x`, set: (X, i, v) => `${X}[${i}] = ${v};`,
  };
  return {
    type: 'array<f32>', at: (c) => `(((${c}.x + ${c}.y + ${c}.z) & 1) * ${n / 2} + (${c}.x >> 1u) + ${L.nx / 2} * (${c}.y + ${L.ny} * ${c}.z))`,
    get: (X, i) => `vec2f(${X}[${n} + ${i}], ${X}[${i}])`, water: (X, i) => `${X}[${i}]`, air: (X, i) => `${X}[${n} + ${i}]`,
    set: (X, i, v) => `{ let sv = ${v}; ${X}[${i}] = sv.y; ${X}[${n} + ${i}] = sv.x; }`,
  };
};
// For a packed level, with coarseHead(L). A cell c of packed index i has its
// neighbours in the other colour's half: o is i moved to that half and q is
// c.x & 1, and the neighbours across the lower and upper faces are at
// o - 1 + q, o - VHX, o - VHXY and o + q, o + VHX, o + VHXY.
const packedHead = (L) => /* wgsl */ `
const VHX = ${L.nx / 2};
const VHXY = ${(L.nx / 2) * L.ny};
const VHALF = ${(L.nx * L.ny * L.nz) / 2};
const VAIR = ${L.nx * L.ny * L.nz};   // the air values follow the water values
`;
// plainNb: for a plain cell and the field X, (number of neighbours, sum of
// their water values). offd: the sum of coupling times neighbour value.
const plainPacked = (X) => /* wgsl */ `
fn plainNb(c: vec3i, o: i32, q: i32) -> vec2f {
  let lo = vec3f(c > vec3i(0)); let hi = vec3f(c < CN - 1);
  let m = vec3f(${X}[max(o - 1 + q, 0)], ${X}[max(o - VHX, 0)], ${X}[max(o - VHXY, 0)]);
  let p = vec3f(${X}[min(o + q, NCC - 1)], ${X}[min(o + VHX, NCC - 1)], ${X}[min(o + VHXY, NCC - 1)]);
  return vec2f(lo.x + lo.y + lo.z + hi.x + hi.y + hi.z, dot(lo, m) + dot(hi, p));
}
`;
const offdPacked = (X, name = 'C') => /* wgsl */ `
fn offd(c: vec3i, ci: i32, o: i32, q: i32) -> vec2f {
  var t = vec2f(0.0);
${[0, 1, 2].map((e) => { const a = 'xyz'[e], lo = ['o - 1 + q', 'o - VHX', 'o - VHXY'][e], hi = ['o + q', 'o + VHX', 'o + VHXY'][e]; return `
  if (c.${a} > 0) {
    let k = ${name}[4 * ci + ${1 + e}];
    if (any(k != vec4f(0.0))) { let j = ${lo}; let v = vec2f(${X}[VAIR + j], ${X}[j]); t += vec2f(k.x * v.x + k.y * v.y, k.z * v.x + k.w * v.y); }
  }
  if (c.${a} < CN.${a} - 1) {
    let k = ${name}[4 * (ci + CSTR.${a}) + ${1 + e}];
    if (any(k != vec4f(0.0))) { let j = ${hi}; let v = vec2f(${X}[VAIR + j], ${X}[j]); t += vec2f(k.x * v.x + k.z * v.y, k.y * v.x + k.w * v.y); }
  }`; }).join('')}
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
@group(0) @binding(1) var<storage, read_write> C: array<vec4f>;
@group(0) @binding(2) var<storage, read> kind: array<u32>;
@group(0) @binding(3) var<storage, read_write> K: array<u32>;
const CN = vec3i(${L.nx}, ${L.ny}, ${L.nz});
const WL = ${fl(L.w)};
const CW = 0.5 * WL;   // 1 / rhoW
fn cix(c: vec3i) -> i32 { return c.x + ${L.nx} * (c.y + ${L.ny} * c.z); }
` + KIND(g) + COARSE_CELL + /* wgsl */ `
  var plain = true;
  for (var o = 0; o < 8; o++) { if (kindPre(2 * c + vec3i(o & 1, (o >> 1) & 1, o >> 2)) != 1u) { plain = false; } }
  if (plain) {
    K[ci] = 1u;
    C[4 * ci] = vec4f(0.0);
    for (var d = 0; d < 3; d++) { C[4 * ci + 1 + d] = vec4f(0.0, 0.0, 0.0, select(0.0, WL, c[d] > 0)); }
    return;
  }
  K[ci] = 2u;
  var g = 0.0; var gr = vec2f(0.0);
  var F: array<vec4f, 3>;
  for (var o = 0; o < 8; o++) {
    let off = vec3i(o & 1, (o >> 1) & 1, o >> 2);
    let f = 2 * c + off; let i = idx(f);
    // A cell held at p = 0 or inside a body has no unknown, and its kind
    // says so without loading its coefficients.
    let kf = kindOf(f);
    if (kf == 0u || kf == 3u) { continue; }
    let me = vec4f(nearW(coef[i].xyz, CW), coef[i].w); let cl = i32(me.w + 0.5);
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
        let nq = coef[i + STR[d]]; let w = nearW(nq.xyz, CW)[d]; let cq = i32(nq.w + 0.5);
        if (w > 0.0) {
          if (cq > 1) { gr[cl] += w; }
          else if (off[d] == 0 && cq != cl) { g += 0.5 * w; }
        }
      }
    }
  }
  C[4 * ci] = vec4f(g, gr, 0.0);
  for (var d = 0; d < 3; d++) { C[4 * ci + 1 + d] = F[d]; }
}
`;
const buildNWgsl = (Lf, L) => /* wgsl */ `
@group(0) @binding(0) var<storage, read> Cf: array<vec4f>;
@group(0) @binding(1) var<storage, read_write> C: array<vec4f>;
@group(0) @binding(2) var<storage, read> Kf: array<u32>;
@group(0) @binding(3) var<storage, read_write> K: array<u32>;
const CN = vec3i(${L.nx}, ${L.ny}, ${L.nz});
const WL = ${fl(L.w)};
fn cix(c: vec3i) -> i32 { return c.x + ${L.nx} * (c.y + ${L.ny} * c.z); }
fn fix(c: vec3i) -> i32 { return c.x + ${Lf.nx} * (c.y + ${Lf.ny} * c.z); }
` + COARSE_CELL + /* wgsl */ `
  var plain = true;
  for (var o = 0; o < 8; o++) { if (Kf[fix(2 * c + vec3i(o & 1, (o >> 1) & 1, o >> 2))] != 1u) { plain = false; } }
  if (plain) {
    K[ci] = 1u;
    C[4 * ci] = vec4f(0.0);
    for (var d = 0; d < 3; d++) { C[4 * ci + 1 + d] = vec4f(0.0, 0.0, 0.0, select(0.0, WL, c[d] > 0)); }
    return;
  }
  K[ci] = 2u;
  var g = 0.0; var gr = vec2f(0.0);
  var F: array<vec4f, 3>;
  for (var o = 0; o < 8; o++) {
    let off = vec3i(o & 1, (o >> 1) & 1, o >> 2);
    let b = 4 * fix(2 * c + off);
    let h = Cf[b];
    g += h.x; gr += h.yz;
    for (var d = 0; d < 3; d++) {
      let k = Cf[b + 1 + d];
      if (off[d] == 1) { g += k.y + k.z; }
      else { F[d] += 0.5 * k; }
    }
  }
  C[4 * ci] = vec4f(g, gr, 0.0);
  for (var d = 0; d < 3; d++) { C[4 * ci + 1 + d] = F[d]; }
}
`;
// Diagonal blocks of a coarse level and their inverses.
const diagWgsl = (L) => /* wgsl */ `
@group(0) @binding(0) var<storage, read> C: array<vec4f>;
@group(0) @binding(1) var<storage, read_write> D: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> K: array<u32>;
` + coarseHead(L) + COARSE_CELL + /* wgsl */ `
  if (K[ci] == 1u) {
    let nb = dot(vec3f(c > vec3i(0)) + vec3f(c < CN - 1), vec3f(1.0));
    D[2 * ci] = vec4f(0.0, nb * WL, 0.0, 0.0);
    D[2 * ci + 1] = vec4f(0.0, 1.0 / (nb * WL), 0.0, 0.0);
    return;
  }
  let h = C[4 * ci]; let g = h.x;
  var d = vec2f(h.y + g, h.z + g);
  for (var e = 0; e < 3; e++) {
    let k = C[4 * ci + 1 + e];
    d += vec2f(k.x + k.y, k.z + k.w);
    if (c[e] < CN[e] - 1) { let q = C[4 * (ci + CSTR[e]) + 1 + e]; d += vec2f(q.x + q.z, q.y + q.w); }
  }
  var inv = vec3f(0.0);
  let det = d.x * d.y - g * g;
  if (d.x > 0.0 && d.y > 0.0 && det > 1e-6 * d.x * d.y) { inv = vec3f(d.y, d.x, g) / det; }
  else {
    if (d.x > 0.0) { inv.x = 1.0 / d.x; }
    if (d.y > 0.0) { inv.y = 1.0 / d.y; }
  }
  D[2 * ci] = vec4f(d, g, 0.0);
  D[2 * ci + 1] = vec4f(inv, 0.0);
  if (inv.x == 0.0 && inv.y == 0.0) { K[ci] = 0u; }
}
`;
const smoothCoarseWgsl = (L, color, w = 1) => /* wgsl */ `
@group(0) @binding(0) var<storage, read> C: array<vec4f>;
@group(0) @binding(1) var<storage, read> D: array<vec4f>;
@group(0) @binding(2) var<storage, read> f: array<f32>;
@group(0) @binding(3) var<storage, read_write> x: array<f32>;
@group(0) @binding(4) var<storage, read> K: array<u32>;
` + coarseHead(L) + packedHead(L) + offdPacked('x') + plainPacked('x') + /* wgsl */ `
// One thread per cell of this colour.
@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let sg = vec3i(gid);
  if (sg.x >= VHX || sg.y >= CN.y || sg.z >= CN.z) { return; }
  let c = vec3i(2 * sg.x + ((sg.y + sg.z + ${color}) & 1), sg.y, sg.z);
  let i = ${color} * VHALF + sg.x + VHX * (sg.y + CN.y * sg.z);
  let ci = cix(c);
  let kd = K[ci];
  if (kd == 0u) { return; }
  let o = i + VHALF * ${1 - 2 * color}; let q = c.x & 1;
  if (kd == 1u) {
    let nb = plainNb(c, o, q);
    let gs = (f[i] + WL * nb.y) / (WL * nb.x);
    x[i] = ${w === 1 ? 'gs' : `x[i] + ${fl(w)} * (gs - x[i])`};
    return;
  }
  let inv = D[2 * ci + 1];
  let rr = vec2f(f[VAIR + i], f[i]) + offd(c, ci, o, q);
  let ga = inv.x * rr.x + inv.z * rr.y; let gw = inv.z * rr.x + inv.y * rr.y;
  x[VAIR + i] = ${w === 1 ? 'ga' : `x[VAIR + i] + ${fl(w)} * (ga - x[VAIR + i])`};
  x[i] = ${w === 1 ? 'gw' : `x[i] + ${fl(w)} * (gw - x[i])`};
}
`;
const restrictFineWgsl = (g, L) => head(g) + /* wgsl */ `
@group(0) @binding(0) var<storage, read> coef: array<vec4f>;
@group(0) @binding(1) var<storage, read> f: array<f32>;
@group(0) @binding(2) var<storage, read> u: array<f32>;
@group(0) @binding(3) var<storage, read_write> fc: ${vec(L).type};
@group(0) @binding(4) var<storage, read_write> xc: ${vec(L).type};
@group(0) @binding(5) var<storage, read> kind: array<u32>;
@group(0) @binding(6) var<uniform> P: Params;
const CN = vec3i(${L.nx}, ${L.ny}, ${L.nz});
fn cix(c: vec3i) -> i32 { return c.x + ${L.nx} * (c.y + ${L.ny} * c.z); }
` + KIND(g) + /* wgsl */ `
@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let cc = vec3i(gid);
  if (any(cc >= CN)) { return; }
  let ci = ${vec(L).at('cc')};
  var acc = vec2f(0.0);
  for (var k8 = 0; k8 < 8; k8++) {
    let c = 2 * cc + vec3i(k8 & 1, (k8 >> 1) & 1, k8 >> 2);
    // The last smoothing pass solved the odd cells, so their residual is zero.
    if (((c.x + c.y + c.z) & 1) == 1) { continue; }
    let i = sidx(c);
    let kd = kindPre(c);
    if (kd == 0u || kd == 3u) { continue; }
` + STENCIL('u', true) + /* wgsl */ `
    let cl = i32(cls + 0.5);
    if (cl > 1) { continue; }
    acc[cl] += f[i] - (dg * u[i] - nbs);
  }
  ${vec(L).set('fc', 'ci', 'acc')}
  ${vec(L).set('xc', 'ci', 'vec2f(0.0)')}
}
`;
const restrictCoarseWgsl = (Lf, L) => /* wgsl */ `
@group(0) @binding(0) var<storage, read> Cf: array<vec4f>;
@group(0) @binding(1) var<storage, read> Df: array<vec4f>;
@group(0) @binding(2) var<storage, read> ff: array<f32>;
@group(0) @binding(3) var<storage, read> xf: array<f32>;
@group(0) @binding(4) var<storage, read_write> fc: ${vec(L).type};
@group(0) @binding(5) var<storage, read_write> xc: ${vec(L).type};
@group(0) @binding(6) var<storage, read> Kf: array<u32>;
` + coarseHead(Lf) + packedHead(Lf) + offdPacked('xf', 'Cf') + plainPacked('xf') + /* wgsl */ `
const PN = vec3i(${L.nx}, ${L.ny}, ${L.nz});
@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let pc = vec3i(gid);
  if (any(pc >= PN)) { return; }
  var acc = vec2f(0.0);
  for (var k8 = 0; k8 < 8; k8++) {
    let c = 2 * pc + vec3i(k8 & 1, (k8 >> 1) & 1, k8 >> 2); let ci = cix(c);
    // The last smoothing pass solved the odd cells, so their residual is zero.
    if (((c.x + c.y + c.z) & 1) == 1) { continue; }
    let kd = Kf[ci];
    if (kd == 0u) { continue; }
    let i = (c.x >> 1u) + VHX * (c.y + CN.y * c.z); let o = i + VHALF; let q = c.x & 1;
    if (kd == 1u) {
      let nb = plainNb(c, o, q);
      acc.y += ff[i] - WL * (nb.x * xf[i] - nb.y);
      continue;
    }
    let d = Df[2 * ci];
    let v = vec2f(xf[VAIR + i], xf[i]); let t = offd(c, ci, o, q);
    acc += vec2f(ff[VAIR + i], ff[i]) - vec2f(d.x * v.x - d.z * v.y - t.x, d.y * v.y - d.z * v.x - t.y);
  }
  let pi = ${vec(L).at('pc')};
  ${vec(L).set('fc', 'pi', 'acc')}
  ${vec(L).set('xc', 'pi', 'vec2f(0.0)')}
}
`;
// With a post sweep the cells of colour 1 are left out: that sweep comes
// first, takes its values from the neighbours alone and overwrites them.
const prolongFineWgsl = (g, L, half) => head(g) + /* wgsl */ `
@group(0) @binding(0) var<storage, read> coef: array<vec4f>;
@group(0) @binding(1) var<storage, read> xc: ${vec(L).type};
@group(0) @binding(2) var<storage, read_write> u: array<f32>;
@group(0) @binding(3) var<storage, read> kind: array<u32>;
` + KIND(g) + (half ? /* wgsl */ `
@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let sg = vec3i(gid);
  if (sg.x >= HX || sg.y >= IDIMS.y || sg.z >= IDIMS.z) { return; }
  let c = vec3i(2 * sg.x + ((sg.y + sg.z) & 1), sg.y, sg.z);
  let i = sg.x + HX * (sg.y + IDIMS.y * sg.z);
` : SCELL) + /* wgsl */ `
  let kd = kindPre(c);
  if (kd == 0u || kd == 3u) { return; }
  var cl = 1;
  if (kd == 2u) { cl = i32(coef[idx(c)].w + 0.5); }
  if (cl > 1) { return; }
  let h = c / 2; let hi = ${vec(L).at('h')};
  if (cl == 1) { u[i] += ${vec(L).water('xc', 'hi')}; } else { u[i] += ${vec(L).air('xc', 'hi')}; }
}
`;
// A plain cell takes the water value only.
const prolongCoarseWgsl = (Lf, L) => /* wgsl */ `
@group(0) @binding(0) var<storage, read> xc: ${vec(L).type};
@group(0) @binding(1) var<storage, read_write> xf: array<f32>;
@group(0) @binding(2) var<storage, read> Kf: array<u32>;
const CN = vec3i(${Lf.nx}, ${Lf.ny}, ${Lf.nz});
fn cix(c: vec3i) -> i32 { return c.x + ${Lf.nx} * (c.y + ${Lf.ny} * c.z); }
` + packedHead(Lf) + COARSE_CELL + /* wgsl */ `
  let i = ${vec(Lf).at('c')};
  let h = c / 2; let hi = ${vec(L).at('h')};
  let v = ${vec(L).get('xc', 'hi')};
  xf[i] += v.y;
  if (Kf[ci] != 1u) { xf[VAIR + i] += v.x; }
}
`;
// Conjugate gradients on the coarsest level, in one workgroup of 64 threads
// (barriers across more threads cost five times as much on the GPU this was
// timed on). S holds the residual, the search direction and a work vector,
// one vec2 per cell each.
const cgWgsl = (L, iters, T) => {
  const n = L.nx * L.ny * L.nz;
  return /* wgsl */ `
@group(0) @binding(0) var<storage, read> C: array<vec4f>;
@group(0) @binding(1) var<storage, read> D: array<vec4f>;
@group(0) @binding(2) var<storage, read> f: array<vec2f>;
@group(0) @binding(3) var<storage, read_write> x: array<vec2f>;
@group(0) @binding(4) var<storage, read_write> S: array<vec2f>;
const NC = ${n};
const PD = ${n};
const WK = ${2 * n};
` + coarseHead(L) + offdFn('S', 'PD') + /* wgsl */ `
var<workgroup> part: array<f32, ${T}>;
var<workgroup> sA: f32;
var<workgroup> sB: f32;
fn cell(i: i32) -> vec3i { return vec3i(i % ${L.nx}, (i / ${L.nx}) % ${L.ny}, i / ${L.nx * L.ny}); }
fn over(a: f32, b: f32) -> f32 { if (b > 0.0) { return a / b; } return 0.0; }
fn pre(r: vec2f, d: vec4f) -> vec2f { return vec2f(over(r.x, d.x), over(r.y, d.y)); }
fn total() -> f32 { var s = 0.0; for (var k = 0; k < ${T}; k++) { s += part[k]; } return s; }
fn ratio(a: f32, b: f32) -> f32 { if (b > 1e-30) { return a / b; } return 0.0; }

@compute @workgroup_size(${T})
fn main(@builtin(local_invocation_index) t: u32) {
  var acc = 0.0;
  for (var i = i32(t); i < NC; i += ${T}) {
    let r = f[i]; let z = pre(r, D[2 * i]);
    x[i] = vec2f(0.0);
    S[i] = r; S[PD + i] = z;
    acc += dot(r, z);
  }
  part[t] = acc;
  workgroupBarrier(); storageBarrier();
  if (t == 0u) { sA = total(); }
  workgroupBarrier();
  for (var it = 0; it < ${iters}; it++) {
    acc = 0.0;
    for (var i = i32(t); i < NC; i += ${T}) {
      let c = cell(i); let d = D[2 * i]; let g = d.z;
      let p = S[PD + i]; let o = offd(c);
      let w = vec2f(d.x * p.x - g * p.y - o.x, d.y * p.y - g * p.x - o.y);
      S[WK + i] = w;
      acc += dot(p, w);
    }
    part[t] = acc;
    workgroupBarrier(); storageBarrier();
    if (t == 0u) { sB = ratio(sA, total()); }
    workgroupBarrier();
    let alpha = sB;
    acc = 0.0;
    for (var i = i32(t); i < NC; i += ${T}) {
      x[i] += alpha * S[PD + i];
      let r = S[i] - alpha * S[WK + i];
      let z = pre(r, D[2 * i]);
      S[i] = r; S[WK + i] = z;
      acc += dot(r, z);
    }
    part[t] = acc;
    workgroupBarrier(); storageBarrier();
    if (t == 0u) { let s = total(); sB = ratio(s, sA); sA = s; }
    workgroupBarrier();
    let beta = sB;
    for (var i = i32(t); i < NC; i += ${T}) { S[PD + i] = S[WK + i] + beta * S[PD + i]; }
    storageBarrier(); workgroupBarrier();
  }
}
`;
};

// ---- rigid body ------------------------------------------------------------
const CONTROL = /* wgsl */ `
struct Control {
  target_pos: vec3f, grab: f32,
  reset_pos: vec3f, reset: f32,
  k_spring: f32, c_spring: f32, max_force: f32, max_speed: f32,
};
`;
// Start of a step: the body moves with the velocity of the last solve, then
// gravity and the hand act on it. The pressure force follows from the solve.
const bodyMoveWgsl = (g) => head(g) + CONTROL + /* wgsl */ `
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<uniform> ctl: array<Control, ${MAX_BODIES}>;
@group(0) @binding(2) var<storage, read_write> bodies: array<Body, ${MAX_BODIES}>;
@group(0) @binding(3) var<storage, read_write> vol: array<atomic<u32>, 2>;
@group(0) @binding(4) var<storage, read_write> fastest: atomic<u32>;
@group(0) @binding(5) var<storage, read_write> sub: array<f32>;
@compute @workgroup_size(1)
fn main() {
  // Sub-steps of the volume transport for this step. One pass follows 2.9
  // cells, and the velocity that moves the water is the one the last
  // projection left, whose largest component that projection recorded. The
  // page dispatches P.maxSubs sub-steps, chosen from a reading that is one
  // or two frames old; the ones beyond n do nothing.
  var n = P.subs;
  if (n == 0.0) { n = clamp(ceil((f32(atomicLoad(&fastest)) + 1.0) * 0.001 * P.dt * INV_DX / ${fl(g.cfl)}), 1.0, P.maxSubs); }
  sub[0] = P.dt / n * INV_DX; sub[1] = n;
  atomicStore(&vol[0], 0u); atomicStore(&vol[1], 0u); atomicStore(&fastest, 0u);
  // The box of the option box is fixed: it does not move and takes no force.
  if (P.nBodies == 0u${g.box ? ' || true' : ''}) { return; }
  var B = bodies[0];
  let C = ctl[0];
  if (C.reset > 0.5) { B.pos = C.reset_pos; B.vel = vec3f(0.0); B.dv = vec3f(0.0); B.force = vec3f(0.0); }
  else { B.pos += B.vel * P.dt; }
  var Fe = vec3f(0.0, -B.mass * P.g, 0.0);
  B.inertia = B.mass;
  if (C.grab > 0.5) {
    // The hand: a damped spring to the pointer, with limited strength.
    // The damper's force belongs to the velocity the step ends with, which
    // the water's pressure decides together with the hand:
    //   M v' = M v + dt (gravity + spring + pressure) - dt c v'
    // so in this step and in the pressure solve the ball has the inertia
    // M + dt c, and every other force on it is divided by that. (Solving
    // the damper for the ball's mass alone, before the pressure, left the
    // hand with a damping ratio of 0.58 in water where it should have 0.71:
    // the ball passed a pointer that stopped by 13 mm and ran 13% faster
    // than a pointer moving back and forth.)
    let hold = C.k_spring * (C.target_pos - B.pos) - C.c_spring * B.vel;
    let soft = B.mass + P.dt * C.c_spring;
    // The hand's force if the water did not answer. Beyond the hand's
    // strength it is that strength along the same line, a given force.
    let Fs = hold - C.c_spring * P.dt * (Fe + hold) / soft;
    let m = length(Fs);
    if (m > C.max_force) { Fe += Fs * (C.max_force / m); }
    else { Fe += hold; B.inertia = soft; }
  }
  B.vel += P.dt * Fe / B.inertia;
  bodies[0] = B;
}
`;
// After the pressure solve: the pressure force on the body, G^T p, summed
// over the cells around it by 256 threads, and the body's new velocity.
const bodySolveWgsl = (g, span) => head(g) + CONTROL + /* wgsl */ `
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> p: array<f32>;
@group(0) @binding(2) var<uniform> ctl: array<Control, ${MAX_BODIES}>;
@group(0) @binding(3) var<storage, read_write> bodies: array<Body, ${MAX_BODIES}>;
@group(0) @binding(4) var<storage, read_write> ball0: array<vec4f, 2>;
const SPAN = ${span};
var<workgroup> pF: array<vec3f, 256>;
` + bodyAt(g, 5) + GK + /* wgsl */ `
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) t: u32) {
  let B = bodies[0];
  let lo = vec3i(floor((B.pos - B.radius) * INV_DX)) - 1;
  var F = vec3f(0.0);
  for (var n = i32(t); n < SPAN * SPAN * SPAN; n += 256) {
    let c = lo + vec3i(n % SPAN, (n / SPAN) % SPAN, n / (SPAN * SPAN));
    if (!inside(c)) { continue; }
    F += p[sidx(c)] * gkAt(c);
  }
  pF[t] = F;
  workgroupBarrier();
  if (t != 0u || P.nBodies == 0u) { return; }
  var F0 = vec3f(0.0);
  for (var k = 0; k < 256; k++) { F0 += pF[k]; }
  // F0 / pk is pressure times dt / dx summed over closed face areas in cells,
  // which is an impulse after multiplying by dx^3.
  let impulse = DX * DX * DX * F0 / P.pk;
  let C = ctl[0];
  var nb = B;
  ${g.box ? `// The fixed box keeps its velocity of zero; the force is recorded.
  var v = B.vel + 0.0 * C.max_speed;` : `var v = B.vel + impulse / B.inertia;
  let sp = length(v);
  if (sp > C.max_speed) { v *= C.max_speed / sp; }
  // Walls: arrive exactly at the wall, then stay.
  let lim = DIMS * DX;
  for (var d = 0; d < 3; d++) {
    let a = B.radius + DX; let b = lim[d] - B.radius - DX;
    v[d] = clamp(v[d], (a - B.pos[d]) / P.dt, (b - B.pos[d]) / P.dt);
  }`}
  nb.dv = v - B.vel;
  nb.vel = v;
  nb.force = impulse / P.dt + vec3f(0.0, B.lift, 0.0);
  bodies[0] = nb;
  // The ball as the projection that follows sees it. The next step's volume
  // transport splits the flux on each face into the fluid's part and the
  // ball's with it. The mass is zero while there is no such record.
  ball0[0] = vec4f(nb.pos, nb.radius); ball0[1] = vec4f(nb.vel, nb.mass);
}
`;

// ---- field for rendering ----------------------------------------------------
// Volume fraction smoothed with a (1 c 1)/(c + 2) kernel per axis. A larger c
// keeps smaller bubbles and drops above the 0.5 level: with c = 6 a pocket two
// cells wide survives, with c = 2 it needs three. A cell inside a body holds no
// fluid and the fraction stored there has no meaning, so cells inside or cut
// by a body take the value found 1.5 cells outside its surface instead.
const fieldWgsl = (g, centre) => head(g) + /* wgsl */ `
const WC = ${fl(centre)};
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> phi: array<f32>;
@group(0) @binding(2) var<storage, read> bodies: array<Body, ${MAX_BODIES}>;
@group(0) @binding(3) var<storage, read_write> field: array<f32>;
${Q16}fn phiAt(c0: vec3i) -> f32 {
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
  // The 27 cells are within 1.74 dx of this one, so none of them is within
  // dx of a body that is 3 dx or more from here, and phiAt is a plain load.
  var clear = true;
  for (var b = 0u; b < P.nBodies; b++) {
    if (length((vec3f(c) + 0.5) * DX - bodies[b].pos) - bodies[b].radius < 3.0 * DX) { clear = false; }
  }
  var s = 0.0;
  for (var dz = -1; dz <= 1; dz++) { for (var dy = -1; dy <= 1; dy++) { for (var dx = -1; dx <= 1; dx++) {
    let o = vec3i(dx, dy, dz);
    let w = select(vec3f(1.0), vec3f(WC), o == vec3i(0));
    var v: f32;
    if (clear) { v = phi[idx(clamp(c + o, vec3i(0), IDIMS - 1))]; } else { v = phiAt(c + o); }
    s += w.x * w.y * w.z * v;
  } } }
  let norm = (WC + 2.0) * (WC + 2.0) * (WC + 2.0);
  // Rounded to what the renderer's 16-bit texture holds, so the range of a
  // block that the renderer takes from these values is the range of what it
  // samples.
  field[i] = q16(vec3f(s / norm)).x;
}
`;

// ---- moving the state to another grid ----------------------------------------
// A Fluid can take over the state of another one that covers the same tank
// with a different cell size, so the page can change resolution while the
// water moves. Three passes run on the target grid:
//   phi:      exact overlap of every target cell with the source cells. Inside
//             a source cell the water is placed by the same tanh profile that
//             the transport uses, along the axis the interface faces most. The
//             parts of a source cell sum to its content, so volume is
//             conserved, and the interface stays as sharp as it was.
//   velocity: momentum over density, both interpolated at the target's faces,
//             which is the interpolation of the velocity transport.
//   pressure: trilinear interpolation, as the first guess of the next solve.
const adoptHead = (g, s) => head(g) + /* wgsl */ `
const SN = vec3i(${s.nx}, ${s.ny}, ${s.nz});
const NS = ${s.nx};   // cells along x of the source, and of this grid
const NT = ${g.nx};
`;
const adoptPhiWgsl = (g, s) => adoptHead(g, s) + /* wgsl */ `
@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
const EPS = 1e-4;
fn sphi(c: vec3i) -> f32 { let q = clamp(c, vec3i(0), SN - 1); return src[q.x + SN.x * (q.y + SN.y * q.z)]; }
fn lncosh(z: f32) -> f32 { let a = abs(z); return a + log(1.0 + exp(-2.0 * a)) - 0.6931472; }
// Mean water fraction of the part of source cell u between a and b (in cell
// widths, per axis).
fn partOf(u: vec3i, a: vec3f, b: vec3f) -> f32 {
  let f = sphi(u);
  if (f < EPS || f > 1.0 - EPS) { return f; }
  let n = vec3f(sphi(u + vec3i(1, 0, 0)) - sphi(u - vec3i(1, 0, 0)), sphi(u + vec3i(0, 1, 0)) - sphi(u - vec3i(0, 1, 0)), sphi(u + vec3i(0, 0, 1)) - sphi(u - vec3i(0, 0, 1)));
  let m = abs(n);
  var d = 0;
  if (m.y >= m.x && m.y >= m.z) { d = 1; } else if (m.z >= m.x) { d = 2; }
  let w = b[d] - a[d];
  let e = unit(d);
  let fm = sphi(u - e); let fp = sphi(u + e);
  if (w > 1.0 - 1e-6 || (fp - f) * (f - fm) <= 0.0) { return f; }
  let bt = 2.3 * m[d] / max(length(n), 1e-12) + 0.01;
  let gam = sign(fp - fm);
  let K = bt * (2.0 * f - 1.0) / gam;
  let xt = log((exp(bt) - exp(K)) / (exp(K) - exp(-bt))) / (2.0 * bt);
  let v = 0.5 * (w + gam / bt * (lncosh(bt * (b[d] - xt)) - lncosh(bt * (a[d] - xt))));
  return clamp(v, max(0.0, f - (1.0 - w)), min(w, f)) / w;
}
` + CELL + /* wgsl */ `
  // In units of 1 / NT of a source cell, this cell spans lo to hi and source
  // cell u spans u NT to (u + 1) NT. Integers, so the overlaps are exact.
  let lo = c * NS; let hi = lo + NS;
  let u0 = lo / NT; let u1 = (hi - 1) / NT;
  var acc = 0.0;
  for (var z = u0.z; z <= u1.z; z++) { for (var y = u0.y; y <= u1.y; y++) { for (var x = u0.x; x <= u1.x; x++) {
    let u = vec3i(x, y, z);
    let a = max(lo, u * NT); let b = min(hi, (u + 1) * NT);
    let w = vec3f(b - a);
    acc += w.x * w.y * w.z * partOf(u, vec3f(a - u * NT) / f32(NT), vec3f(b - u * NT) / f32(NT));
  } } }
  dst[i] = acc / f32(NS * NS * NS);
}
`;
const adoptVelWgsl = (g, s) => adoptHead(g, s) + /* wgsl */ `
@group(0) @binding(0) var pairA: texture_3d<f32>;
@group(0) @binding(1) var pairB: texture_3d<f32>;
@group(0) @binding(2) var lin: sampler;
@group(0) @binding(3) var<storage, read_write> velX: array<f32>;
@group(0) @binding(4) var<storage, read_write> velY: array<f32>;
@group(0) @binding(5) var<storage, read_write> velZ: array<f32>;
` + PAIRS + CELL + /* wgsl */ `
  var o = vec3f(0.0);
  for (var d = 0; d < 3; d++) {
    if (c[d] == 0) { continue; }
    // The face centre, and half a source cell further along d, where the
    // source's texel for that face sits.
    var q = vec3f(c) + 0.5; q[d] -= 0.5;
    var tc = q / DIMS; tc[d] += 0.5 / f32(SN[d]);
    let s = pairAt(tc, d);
    o[d] = s.x / max(s.y, 1e-3);
  }
  velX[i] = o.x; velY[i] = o.y; velZ[i] = o.z;
}
`;
const adoptPWgsl = (g, s) => adoptHead(g, s) + /* wgsl */ `
@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
fn sp(c: vec3i) -> f32 {
  let q = clamp(c, vec3i(0), SN - 1);
  return src[((q.x + q.y + q.z) & 1) * ${(s.nx * s.ny * s.nz) / 2} + (q.x >> 1u) + ${s.nx / 2} * (q.y + SN.y * q.z)];
}
` + CELL + /* wgsl */ `
  let x = (vec3f(c) + 0.5) * (f32(NS) / f32(NT)) - 0.5;
  let b = vec3i(floor(x)); let t = x - floor(x);
  let lo = mix(mix(sp(b), sp(b + vec3i(1, 0, 0)), t.x), mix(sp(b + vec3i(0, 1, 0)), sp(b + vec3i(1, 1, 0)), t.x), t.y);
  let hi = mix(mix(sp(b + vec3i(0, 0, 1)), sp(b + vec3i(1, 0, 1)), t.x), mix(sp(b + vec3i(0, 1, 1)), sp(b + vec3i(1, 1, 1)), t.x), t.y);
  // The unknown is pressure times DT_REF / dx.
  dst[sidx(c)] = mix(lo, hi, t.z) * (f32(NT) / f32(NS));
}
`;

// One tank for every preset: 1.2 m long, 0.6 m wide, 0.6 m tall. nx must be a
// multiple of 32. Sizes that halve many times give the multigrid a small
// coarsest level.
export const QUALITY_GRIDS = {
  low: { nx: 64, ny: 32, nz: 32 },       // 1.88 cm cells, 66 k
  medium: { nx: 96, ny: 48, nz: 48 },    // 1.25 cm cells, 221 k
  high: { nx: 128, ny: 64, nz: 64 },     // 0.94 cm cells, 524 k
  ultra: { nx: 160, ny: 80, nz: 80 },    // 0.75 cm cells, 1.02 M
};

export class Fluid {
  constructor(device, opts = {}) {
    const o = this.opts = {
      nx: 64, ny: 32, nz: 32, lx: 1.2, depth: 0.36,
      dt: 1 / 120, g: 9.81, rhoW: 998, rhoA: 1.2,
      thinc: 2, cycles: 2, pre: 2, post: 2, cgIters: 4, cgThreads: 64, bottomCells: 260, near: 1.1, volGain: 1, fieldCentre: 6,
      autoThinc: false, maxThinc: 6, cfl: 2.9, omega: 1, handSpeed: 5, nBodies: 1, maxRadius: 0.08, box: null, ...opts,
    };
    // box: [hx, hy, hz], half the size in metres of a fixed box with its faces
    // along the axes, which takes the place of the ball (setBox places it).
    // The passes that find the body's cells by its radius use the radius of
    // the sphere around the box.
    if (o.box) { o.nBodies = 1; o.maxRadius = Math.max(o.maxRadius, Math.hypot(...o.box)); }
    this.device = device;
    const g = this.grid = { nx: o.nx, ny: o.ny, nz: o.nz, dx: o.lx / o.nx, cfl: o.cfl, near: o.near, reach: cutReach(o.lx / o.nx, o.maxRadius) };
    // A face in open air takes the velocity of the fluid around it
    // (advectWgsl), from a table with blocks of 2, 4, 8 and 16 cells, as far
    // as the grid divides into them.
    g.box = o.box ? Array.from(o.box) : null;
    g.wetLevels = 0;
    while (g.wetLevels < 4 && [g.nx, g.ny, g.nz].every((v) => v % (2 << g.wetLevels) === 0)) g.wetLevels++;
    this.size = [g.nx * g.dx, g.ny * g.dx, g.nz * g.dx];
    this.n = g.nx * g.ny * g.nz;
    // The coupled solve has one body.
    this.nBodies = Math.min(o.nBodies, 1);
    this.thincParity = 0;
    this.phiCur = 0;

    const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
    const res = this.resources = [];
    const buf = (bytes, usage = S) => { const b = device.createBuffer({ size: Math.ceil(bytes / 4) * 4, usage }); res.push(b); return b; };
    const n = this.n;
    // Face velocities, one buffer per component: a pass that needs one
    // component (the volume transport) reads 4 bytes a cell instead of 16.
    this.vel = [buf(n * 4), buf(n * 4), buf(n * 4)];
    // The volume fraction is in phi[0]. A transport sub-step goes 0 -> 1 -> 2 -> 0.
    this.phi = [buf(n * 4), buf(n * 4), buf(n * 4)];
    this.subBuf = buf(16);
    this.ballBuf = buf(32, S | GPUBufferUsage.UNIFORM);
    // x: the sub-step, y: 1 when the passes run z y x.
    this.whichBuf = Array.from({ length: o.maxThinc }, (_, m) => [0, 1].map((order) => { const b = buf(16, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST); device.queue.writeBuffer(b, 0, new Float32Array([m, order, 0, 0])); return b; }));
    this.dispatched = 1;
    this.flag = buf(n);
    const words = (g.nx / 32) * g.ny * g.nz;
    this.open = buf(words * 4); this.air = buf(words * 4);
    this.coef = buf(n * 16);
    this.kind = buf(n / 2);
    // Pressure, and the vectors of the conjugate gradient solve: residual r,
    // preconditioned residual z, direction d, and S z, S d.
    this.p = buf(n * 4);
    this.fieldBuf = buf(n * 4);   // the smoothed volume fraction the renderer draws
    this.r = buf(n * 4); this.z = buf(n * 4); this.t = buf(n * 4); this.d = buf(n * 4); this.s = buf(n * 4);
    this.groups = [Math.ceil(g.nx / 4), Math.ceil(g.ny / 4), Math.ceil(g.nz / 4)];
    // Workgroups of a pass over the cells of one colour.
    this.half = [Math.ceil(g.nx / 8), Math.ceil(g.ny / 4), Math.ceil(g.nz / 4)];
    this.part = buf(this.groups[0] * this.groups[1] * this.groups[2] * 16);
    this.cgs = buf(64, S | GPUBufferUsage.UNIFORM);
    this.bodyBuf = buf(MAX_BODIES * BODY_FLOATS * 4, S | GPUBufferUsage.UNIFORM);
    this.paramBuf = buf(64, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
    this.volBuf = buf(16); this.fastBuf = buf(16);
    this.maxSpeed = 0;
    this.volTarget = 0;
    this.ctlBuf = buf(MAX_BODIES * 48, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
    const tex = () => {
      const t = device.createTexture({
        size: [g.nx, g.ny, g.nz], dimension: '3d', format: 'rgba16float',
        usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
      });
      res.push(t); return t;
    };
    this.pairA = tex(); this.pairB = tex();
    this.cutTex = device.createTexture({ size: [g.reach, g.reach, g.reach], dimension: '3d', format: 'rgba32float', usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING });
    res.push(this.cutTex); this.cutView = this.cutTex.createView();
    this.hatA = tex(); this.hatB = tex(); this.hatC = tex();
    // The table of the velocity of the fluid around open air: its levels,
    // and their sums from the top down (the top level is its own sum).
    const half = (mips) => [0, 1].map(() => {
      const t = device.createTexture({
        size: [g.nx / 2, g.ny / 2, g.nz / 2], mipLevelCount: mips, dimension: '3d', format: 'rgba16float',
        usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
      });
      res.push(t); return t;
    });
    this.wet = half(g.wetLevels);
    this.wetSum = g.wetLevels > 1 ? half(g.wetLevels - 1) : this.wet;
    this.sampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge', addressModeW: 'clamp-to-edge' });

    // Coarse levels.
    this.levels = [];
    let L = g;
    while (L.nx % 2 === 0 && L.ny % 2 === 0 && L.nz % 2 === 0 && (this.levels.length === 0 || L.nx * L.ny * L.nz > o.bottomCells)) {
      L = { nx: L.nx / 2, ny: L.ny / 2, nz: L.nz / 2 };
      const m = L.nx * L.ny * L.nz;
      L.C = buf(m * 64); L.D = buf(m * 32); L.f = buf(m * 8); L.x = buf(m * 8); L.K = buf(m * 4);
      L.w = 2 ** (this.levels.length + 1) / o.rhoW;
      this.levels.push(L);
    }
    // Every level but the last has a smoother, and was halved, so its sides are even.
    this.levels.forEach((L, k) => { L.packed = k < this.levels.length - 1; });
    const bottom = this.levels.at(-1);
    bottom.S = buf(bottom.nx * bottom.ny * bottom.nz * 3 * 8);

    this.bodies = new Float32Array(MAX_BODIES * BODY_FLOATS);
    this.ctl = new Float32Array(MAX_BODIES * 12);
    this.adoptJobs = new Map();
    if (o.defer) return;
    this.#build();
    this.writeParams();
    this.reset();
  }

  // The same Fluid with its pipelines compiled off the main thread, so that
  // making one does not stall a page that is drawing. The build runs twice:
  // once to ask for every pipeline, and again when they exist. still: false
  // leaves the state unset, for a Fluid that will adopt() another one's.
  // gentle: the pipelines are made one after another, so that a page that is
  // drawing meanwhile shares the browser's GPU process with one shader at a
  // time instead of with all of them.
  static async create(device, opts = {}, still = true, gentle = false) {
    const f = new Fluid(device, { ...opts, defer: true });
    f.pipes = new Map(); f.collecting = true;
    f.#build();
    const keys = [...f.pipes.keys()], made = [];
    if (gentle) for (const make of f.pipes.values()) made.push(await make());
    else made.push(...await Promise.all([...f.pipes.values()].map((make) => make())));
    keys.forEach((k, i) => f.pipes.set(k, made[i]));
    f.collecting = false;
    f.#build();
    f.writeParams();
    if (still) f.reset();
    return f;
  }
  destroy() { for (const r of this.resources) r.destroy(); }

  #module(code, label) {
    const module = this.device.createShaderModule({ code, label });
    module.getCompilationInfo().then((info) => {
      for (const m of info.messages) if (m.type === 'error') console.error(`[${label}] ${m.lineNum}:${m.linePos} ${m.message}\n${code.split('\n')[m.lineNum - 1]}`);
    });
    return { layout: 'auto', compute: { module, entryPoint: 'main' }, label };
  }
  #pipe(code, label) {
    if (!this.pipes) return this.device.createComputePipeline(this.#module(code, label));
    const key = label + code;
    if (this.collecting && !this.pipes.has(key)) this.pipes.set(key, () => this.device.createComputePipelineAsync(this.#module(code, label)));
    return this.collecting ? null : this.pipes.get(key);
  }
  #bind(pipeline, entries) {
    if (!pipeline) return null;
    return this.device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: entries.map((r, i) => ({ binding: i, resource: r instanceof GPUBuffer ? { buffer: r } : r })),
    });
  }

  #build() {
    const g = this.grid, o = this.opts, lv = this.levels;
    const pairs = [this.pairA.createView(), this.pairB.createView()];
    const P = this.paramBuf;
    const cells = this.groups;
    const job = (pipeline, entries, count) => ({ pipeline, group: this.#bind(pipeline, entries), count });
    const J = this.jobs = {};

    const hats = [this.hatA.createView(), this.hatB.createView(), this.hatC.createView()];
    {
      const level = (ts, l) => ts.map((t) => t.createView({ baseMipLevel: l, mipLevelCount: 1 }));
      J.advect = job(this.#pipe(advectWgsl(g), 'advect'), [P, ...pairs, this.sampler, this.kind, ...hats, ...level(this.wetSum, 0)], cells);
      // The table of the velocity around open air: build, reduce, push.
      const c4 = (l) => [g.nx, g.ny, g.nz].map((v) => Math.ceil((v >> (l + 1)) / 4));
      const top = g.wetLevels - 1;
      const pr = this.#pipe(wetReduceWgsl(), 'wet-reduce'), pu = this.#pipe(wetPushWgsl(), 'wet-push');
      J.wet = [...Array.from({ length: top }, (_, l) => job(pr, [...level(this.wet, l), ...level(this.wet, l + 1)], c4(l + 1))),
        ...Array.from({ length: top }, (_, k) => { const l = top - 1 - k; return job(pu, [...level(this.wet, l), ...level(l + 1 === top ? this.wet : this.wetSum, l + 1), this.sampler, ...level(this.wetSum, l)], c4(l)); })];
    }

    // THINC: order x y z on even steps and z y x on odd ones.
    const th = {};
    for (const [key, dir, first, last] of [['fx', 0, true, false], ['fz', 2, true, false], ['my', 1, false, false], ['lz', 2, false, true], ['lx', 0, false, true]]) {
      th[key] = this.#pipe(thincWgsl(g, dir, first, last, o.clampPhi !== false), 'thinc-' + key);
      th['b' + key] = this.#pipe(thincWgsl(g, dir, first, last, o.clampPhi !== false, g.reach), 'thinc-ball-' + key);
    }
    const reachCount = Array(3).fill(Math.ceil(g.reach / 4));
    J.cut = job(this.#pipe(cutTableWgsl(g), 'cut-table'), [P, this.bodyBuf, this.cutView], reachCount);
    {
      const [a, b, c] = this.phi;
      // J.thinc[sub-step][order]: the three passes.
      J.thinc = this.whichBuf.map((w) => {
        // The passes whose name starts with f are the first of a sub-step.
        const mk = (key, s, d, order) => [
          job(th[key], [this.vel['xyz'.indexOf(key[1])], s, this.flag, d, this.subBuf, w[order], this.ballBuf, ...(key[0] === 'f' ? [this.kind] : [])], cells),
          job(th['b' + key], [this.vel['xyz'.indexOf(key[1])], s, this.flag, d, this.subBuf, w[order], this.ballBuf, this.cutView], reachCount),
        ];
        return [
          [...mk('fx', a, b, 0), ...mk('my', b, c, 0), ...mk('lz', c, a, 0)],
          [...mk('fz', a, b, 1), ...mk('my', b, c, 1), ...mk('lx', c, a, 1)],
        ];
      });
    }

    const WX = g.nx / 32;
    const c8 = (a, b) => [Math.ceil(a / 8), Math.ceil(b / 8), 1];
    const pPack = this.#pipe(floodPackWgsl(g), 'flood-pack');
    const fInit = job(this.#pipe(floodInitWgsl(g), 'flood-init'), [this.air, this.open], c8(WX, g.nz));
    const fX = job(this.#pipe(floodXWgsl(g), 'flood-x'), [this.air, this.open], c8(g.ny, g.nz));
    const fY = job(this.#pipe(floodScanWgsl(g, 1), 'flood-y'), [this.air, this.open], c8(WX, g.nz));
    const fZ = job(this.#pipe(floodScanWgsl(g, 2), 'flood-z'), [this.air, this.open], c8(WX, g.ny));
    J.flood = [0, 1].map((k) => [job(pPack, [this.phi[k], this.air, this.volBuf, P, this.bodyBuf, this.cutView], [Math.ceil(WX / 4), Math.ceil(g.ny / 4), Math.ceil(g.nz / 4)]), fInit, fX, fZ, fY, fX, fZ]);

    const pc = this.#pipe(coefWgsl(g), 'coef');
    const half = this.half;
    J.coef = [0, 1].map((k) => job(pc, [P, this.phi[k], this.open, this.sampler, this.bodyBuf, this.coef, ...this.vel, this.p, this.kind, ...pairs, ...hats, this.cutView], cells));
    J.resid = job(this.#pipe(residWgsl(g), 'resid'), [this.vel[0], this.coef, this.p, this.r, P, this.volBuf, this.bodyBuf, this.cgs, this.kind, this.vel[1], this.vel[2], this.cutView], cells);
    const pp = this.#pipe(projectWgsl(g), 'project');
    J.project = [0, 1].map((k) => job(pp, [P, this.p, this.phi[k], this.vel[0], ...pairs, this.fastBuf, this.bodyBuf, this.vel[1], this.vel[2], this.cutView, this.kind, ...this.wet.map((t) => t.createView({ baseMipLevel: 0, mipLevelCount: 1 }))], cells));

    // The multigrid cycle works on z with right-hand side r.
    // The jobs of the fine level that hold z come twice: for z in this.z, and
    // (J.alt) in this.d, where the second iteration of a step of two puts it.
    const zs = [this.z, this.d];
    // [colour 0, colour 1, colour 1 without over-relaxation]: the sweep next to
    // the coarse grid leaves a zero residual in the cells of colour 1. With
    // omega 1 the last two are one job.
    const three = (make) => W === 1 ? [make(0, 1), make(1, 1)].flatMap((j, n) => n ? [j, j] : [j]) : [make(0, W), make(1, W), make(1, 1)];
    const W = o.omega;
    const fine = (z, first) => three((col, w) => job(this.#pipe(smoothFineWgsl(g, col, first, w), `smooth0-${first ? 'first-' : ''}${col}`), [this.coef, this.r, z, this.kind, P], half));
    const [sf, sf2] = zs.map((z) => fine(z, true)), [s0, s02] = zs.map((z) => fine(z, false));
    J.smoothFirst = sf; J.smooth0 = s0; J.alt = { smoothFirst: sf2, smooth0: s02 };
    const cc = (L) => [Math.ceil(L.nx / 4), Math.ceil(L.ny / 4), Math.ceil(L.nz / 4)];
    lv.forEach((L, k) => {
      const Lf = k === 0 ? null : lv[k - 1];
      L.build = k === 0 ? job(this.#pipe(build1Wgsl(g, L), 'build1'), [this.coef, L.C, this.kind, L.K], cc(L))
        : job(this.#pipe(buildNWgsl(Lf, L), 'build' + (k + 1)), [Lf.C, L.C, Lf.K, L.K], cc(L));
      L.diag = job(this.#pipe(diagWgsl(L), 'diag' + (k + 1)), [L.C, L.D, L.K], cc(L));
      if (k === 0) [, J.alt.restrict] = zs.map((z) => job(this.#pipe(restrictFineWgsl(g, L), 'restrict0'), [this.coef, this.r, z, L.f, L.x, this.kind, P], cc(L)));
      if (k === 0) [, J.alt.prolong] = zs.map((z) => job(this.#pipe(prolongFineWgsl(g, L, o.post > 0), 'prolong0'), [this.coef, L.x, z, this.kind], o.post > 0 ? half : cells));
      L.restrict = k === 0 ? job(this.#pipe(restrictFineWgsl(g, L), 'restrict0'), [this.coef, this.r, this.z, L.f, L.x, this.kind, P], cc(L))
        : job(this.#pipe(restrictCoarseWgsl(Lf, L), 'restrict' + k), [Lf.C, Lf.D, Lf.f, Lf.x, L.f, L.x, Lf.K], cc(L));
      L.prolong = k === 0 ? job(this.#pipe(prolongFineWgsl(g, L, o.post > 0), 'prolong0'), [this.coef, L.x, this.z, this.kind], o.post > 0 ? half : cells)
        : job(this.#pipe(prolongCoarseWgsl(Lf, L), 'prolong' + k), [L.x, Lf.x, Lf.K], cc(Lf));
      if (k < lv.length - 1) L.smooth = three((col, w) => job(this.#pipe(smoothCoarseWgsl(L, col, w), `smooth${k + 1}-${col}`), [L.C, L.D, L.f, L.x, L.K], [Math.ceil(L.nx / 8), Math.ceil(L.ny / 4), Math.ceil(L.nz / 4)]));
      else L.cg = job(this.#pipe(cgWgsl(L, o.cgIters, o.cgThreads), 'cg'), [L.C, L.D, L.f, L.x, L.S], [1, 1, 1]);
    });

    const span = Math.ceil(2 * o.maxRadius / g.dx) + 3;
    J.bodyMove = job(this.#pipe(bodyMoveWgsl(g), 'body-move'), [P, this.ctlBuf, this.bodyBuf, this.volBuf, this.fastBuf, this.subBuf], [1, 1, 1]);
    J.bodySlip = [0, 1].map((k) => job(this.#pipe(bodySlipWgsl(g, span), 'body-slip'), [P, this.bodyBuf, this.phi[k], ...this.vel, ...pairs, this.cutView], [Math.ceil(span / 4), Math.ceil(span / 4), Math.ceil(span / 4)]));
    J.bodySolve = job(this.#pipe(bodySolveWgsl(g, span), 'body-solve'), [P, this.p, this.ctlBuf, this.bodyBuf, this.ballBuf, this.cutView], [1, 1, 1]);
    const ph = this.#pipe(bodyHullWgsl(g, span), 'body-hull');
    J.bodyHull = [0, 1].map((k) => job(ph, [P, this.bodyBuf, this.phi[k], this.cutView], [1, 1, 1]));
    // The fixed box has no row in the system: the sum runs over no cells.
    const pd = this.#pipe(bodyDotWgsl(g, g.box ? 0 : span), 'body-dot');
    J.bodyDotX = job(pd, [P, this.p, this.bodyBuf, this.cgs, this.cutView], [1, 1, 1]);
    J.bodyDotZ = job(pd, [P, this.z, this.bodyBuf, this.cgs, this.cutView], [1, 1, 1]);
    J.alt.bodyDotZ = job(pd, [P, this.d, this.bodyBuf, this.cgs, this.cutView], [1, 1, 1]);
    const mv = (z) => [this.coef, z, this.r, this.part, this.cgs, P, this.bodyBuf, this.kind, this.cutView];
    J.matvecFirst = job(this.#pipe(matvecWgsl(g, cells, true), 'matvec-first'), [...mv(this.z), this.t], cells);
    J.reduce = [true, false].map((first) => job(this.#pipe(reduceWgsl(cells[0] * cells[1] * cells[2], first), 'reduce'), [this.part, this.cgs], [1, 1, 1]));
    J.updateLast = job(this.#pipe(updateWgsl(g, 'last'), 'update-last'), [this.cgs, this.z, this.kind, this.p, this.d], cells);
    // A step of two iterations: the first leaves d in this.z and s in this.t,
    // the second has its z in this.d.
    J.updateTwo = job(this.#pipe(updateWgsl(g, 'two'), 'update-two'), [this.cgs, this.z, this.kind, this.p, this.t, this.r], cells);
    J.alt.matvec = job(this.#pipe(matvecWgsl(g, cells, false, false), 'matvec-last'), [...mv(this.d), this.t], cells);
    J.alt.updateLast = job(this.#pipe(updateWgsl(g, 'last'), 'update-last'), [this.cgs, this.d, this.kind, this.p, this.z], cells);
    // The jobs that only a solve of another length runs are built when one is
    // first asked for.
    const sync = (code, label) => this.device.createComputePipeline(this.#module(code, label));
    this.lateJobs = {
      matvec: () => job(sync(matvecWgsl(g, cells, false), 'matvec'), [...mv(this.z), this.t, this.s], cells),
      updateFirst: () => job(sync(updateWgsl(g, 'first'), 'update-first'), [this.cgs, this.z, this.kind, this.p, this.d, this.t, this.r, this.s], cells),
      update: () => job(sync(updateWgsl(g, 'mid'), 'update-mid'), [this.cgs, this.z, this.kind, this.p, this.d, this.t, this.r, this.s], cells),
    };
    const pf = this.#pipe(fieldWgsl(g, o.fieldCentre), 'field');
    J.field = [0, 1].map((k) => job(pf, [P, this.phi[k], this.bodyBuf, this.fieldBuf], cells));
  }

  writeParams() {
    const o = this.opts, g = this.grid;
    const b = new ArrayBuffer(64), f = new Float32Array(b), u = new Uint32Array(b);
    f[0] = o.dt; f[1] = o.g; f[2] = o.rhoW; f[3] = o.rhoA;
    f[4] = this.dispatched; f[5] = o.autoThinc ? 0 : o.thinc;
    f[6] = 2.9 * g.dx * (o.autoThinc ? o.maxThinc : o.thinc) / o.dt;     // fastest speed the phi transport can follow
    u[7] = this.nBodies;
    f[8] = this.volTarget; f[9] = o.volGain; f[10] = DT_REF / o.dt; f[11] = 1 / o.rhoW;
    u[12] = Math.floor(this.volTarget * 64); u[13] = Math.round((this.volTarget * 64 - u[12]) * 65536);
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
      p[this.sidx(i, j, k)] = o.rhoW * o.g * Math.max(0, o.depth - (j + 0.5) * g.dx) * DT_REF / g.dx;
    }
    const q = this.device.queue;
    // Kept until the first step: a ball placed in the water takes the place
    // of some of it, and setBody recounts.
    this.phi0 = phi; this.total0 = total;
    q.writeBuffer(this.ballBuf, 0, new Float32Array(8));
    this.volTarget = total; this.#retarget();
    this.phiCur = 0;
    q.writeBuffer(this.phi[0], 0, phi);
    q.writeBuffer(this.p, 0, new Float32Array(n));
    for (const v of this.vel) q.writeBuffer(v, 0, new Float32Array(n));
    q.writeBuffer(this.coef, 0, new Float32Array(n * 4));
    q.writeBuffer(this.kind, 0, new Uint32Array(n / 8).fill(0xaaaaaaaa));
    const enc = this.device.createCommandEncoder();
    const pass = enc.beginComputePass();
    // With zero pressure this pass only fills the momentum and density
    // textures. The hydrostatic first guess is written after it.
    this.runJob(pass, this.jobs.cut);
    this.runJob(pass, this.jobs.project[0]);
    this.runJob(pass, this.jobs.bodySlip[0]);
    for (const j of this.jobs.wet) this.runJob(pass, j);
    this.runJob(pass, this.jobs.field[0]);
    pass.end();
    q.submit([enc.finish()]);
    q.writeBuffer(this.p, 0, p);
  }

  // Compiles the passes that read the state of src. Needed once per source.
  async prepareAdopt(src) {
    if (this.adoptJobs.has(src)) return;
    const g = this.grid, s = src.grid, d = this.device;
    const [pPhi, pVel, pP] = await Promise.all([[adoptPhiWgsl, 'adopt-phi'], [adoptVelWgsl, 'adopt-vel'], [adoptPWgsl, 'adopt-p']]
      .map(([code, label]) => d.createComputePipelineAsync(this.#module(code(g, s), label))));
    const job = (pipeline, entries) => ({ pipeline, group: this.#bind(pipeline, entries), count: this.groups });
    this.adoptJobs.set(src, {
      phi: [0, 1].map((k) => job(pPhi, [src.phi[k], this.phi[0]])),
      vel: job(pVel, [src.pairA.createView(), src.pairB.createView(), this.sampler, ...this.vel]),
      p: job(pP, [src.p, this.p]),
    });
  }
  // Take over the state of src as it is when the encoder's commands run.
  adopt(encoder, src) {
    const A = this.adoptJobs.get(src), J = this.jobs, q = this.device.queue;
    this.volTarget = src.volTarget * this.n / src.n;
    this.maxSpeed = src.maxSpeed;
    this.bodies.set(src.bodies); this.ctl.set(src.ctl); this.held = src.held;
    q.writeBuffer(this.ctlBuf, 0, this.ctl);
    this.writeParams();
    this.phiCur = 0;
    encoder.copyBufferToBuffer(src.bodyBuf, 0, this.bodyBuf, 0, this.bodyBuf.size);
    // The first eight numbers of a body are its centre, radius, velocity and mass.
    encoder.copyBufferToBuffer(src.bodyBuf, 0, this.ballBuf, 0, 32);
    let pass = encoder.beginComputePass();
    this.runJob(pass, J.cut);
    this.runJob(pass, A.phi[src.phiCur]);
    // Open air, coefficients and cell kinds of the new volume fraction. The
    // coefficient pass also writes a velocity, which the next pass replaces.
    for (const j of J.flood[0]) this.runJob(pass, j);
    this.runJob(pass, J.coef[0]);
    this.runJob(pass, A.vel);
    pass.end();
    // With zero pressure the projection only fills the momentum and density
    // textures and the fluxes at the body.
    encoder.clearBuffer(this.p);
    pass = encoder.beginComputePass();
    this.runJob(pass, J.project[0]);
    this.runJob(pass, J.bodySlip[0]);
    for (const j of J.wet) this.runJob(pass, j);
    this.runJob(pass, J.field[0]);
    this.runJob(pass, A.p);
    pass.end();
  }

  // Index of cell (i, j, k) in the pressure field and the solver's vectors.
  sidx(i, j, k) {
    const g = this.grid;
    return ((i + j + k) & 1) * (this.n / 2) + (i >> 1) + (g.nx / 2) * (j + g.ny * k);
  }

  // The water volume the solver keeps: the fraction of each cell times the
  // share of it that the ball leaves to the fluid, by the same geometry as
  // the shaders (geom() above).
  #retarget() {
    if (!this.phi0) return;
    this.volTarget = this.water(this.phi0, this.total0, this.bodies); this.writeParams();
  }
  // Water in the field phi, in cell volumes. phi is the water fraction of the
  // fluid, so a cell counts its fraction times the share of the cell that the
  // ball b ([x, y, z, radius]) leaves to the fluid. sum is the sum of phi.
  // The share is the one the cut table holds in the shaders (shareOf).
  water(phi, sum, b) {
    const g = this.grid, o = this.opts, dx = g.dx, R = b[3];
    if (!(o.nBodies > 0 && R > 0)) return sum;
    if (g.box) {
      // The box takes the part of each cell it covers.
      const within = (a, h) => Math.min(1, Math.max(0, Math.min(a + 0.5, h) - Math.max(a - 0.5, -h)));
      const h = g.box.map((v) => v / dx), dims = [g.nx, g.ny, g.nz];
      const lo = [0, 1, 2].map((d) => Math.max(0, Math.floor(b[d] / dx - h[d]))), hi = [0, 1, 2].map((d) => Math.min(dims[d] - 1, Math.floor(b[d] / dx + h[d])));
      let total = sum;
      for (let k = lo[2]; k <= hi[2]; k++) for (let j = lo[1]; j <= hi[1]; j++) for (let i = lo[0]; i <= hi[0]; i++) {
        total -= phi[i + g.nx * (j + g.ny * k)] * within(i + 0.5 - b[0] / dx, h[0]) * within(j + 0.5 - b[1] / dx, h[1]) * within(k + 0.5 - b[2] / dx, h[2]);
      }
      return total;
    }
    const sector = (u, v, r2) => 0.5 * r2 * Math.atan2(u[0] * v[1] - u[1] * v[0], u[0] * v[0] + u[1] * v[1]);
    const discTri = (p, q, r2) => {
      const e = [q[0] - p[0], q[1] - p[1]], a = e[0] * e[0] + e[1] * e[1], bb = p[0] * e[0] + p[1] * e[1], c = p[0] * p[0] + p[1] * p[1] - r2;
      const disc = bb * bb - a * c;
      if (disc <= 0) return sector(p, q, r2);
      const s = Math.sqrt(disc), t1 = (-bb - s) / a, t2 = (-bb + s) / a;
      if (t1 >= 1 || t2 <= 0) return sector(p, q, r2);
      const ta = Math.max(t1, 0), tb = Math.min(t2, 1), pa = [p[0] + ta * e[0], p[1] + ta * e[1]], pb = [p[0] + tb * e[0], p[1] + tb * e[1]];
      return 0.5 * (pa[0] * pb[1] - pa[1] * pb[0]) + (t1 > 0 ? sector(p, pa, r2) : 0) + (t2 < 1 ? sector(pb, q, r2) : 0);
    };
    // rel and rc in cells.
    const faceOpen = (rel, rc, d) => {
      const sc = Math.hypot(...rel) - rc;
      if (sc >= 0.71) return 1;
      if (sc <= -0.71) return 0;
      const r2 = rc * rc - rel[d] * rel[d];
      if (r2 <= 0) return 1;
      const u = rel[(d + 1) % 3], v = rel[(d + 2) % 3];
      const P = [[u - 0.5, v - 0.5], [u + 0.5, v - 0.5], [u + 0.5, v + 0.5], [u - 0.5, v + 0.5]];
      if (P.every((c) => c[0] * c[0] + c[1] * c[1] <= r2)) return 0;
      let area = 0;
      for (let k = 0; k < 4; k++) area += discTri(P[k], P[(k + 1) & 3], r2);
      return Math.min(1, Math.max(0, 1 - area));
    };
    const share = (rel, rc) => {
      const sc = Math.hypot(...rel) - rc;
      if (sc >= 0.87) return 1;
      if (sc <= -0.87) return 0;
      let sum = 0; const gk = [0, 0, 0];
      for (let d = 0; d < 3; d++) {
        const x = rel.slice(); x[d] -= 0.5; const am = faceOpen(x, rc, d);
        x[d] += 1; const ap = faceOpen(x, rc, d);
        sum += am + ap; gk[d] = am - ap;
      }
      const n = Math.hypot(...gk), piece = 2 * n / (1 + Math.sqrt(Math.max(1 - n / (Math.PI * rc * rc), 0)));
      return Math.min(1, Math.max(0, sum / 6 + (-(rel[0] * gk[0] + rel[1] * gk[1] + rel[2] * gk[2]) - rc * piece) / 3));
    };
    const lo = [0, 1, 2].map((d) => Math.max(0, Math.floor((b[d] - R) / dx) - 1)), hi = [0, 1, 2].map((d) => Math.min([g.nx, g.ny, g.nz][d] - 1, Math.floor((b[d] + R) / dx) + 1));
    let total = sum;
    for (let k = lo[2]; k <= hi[2]; k++) for (let j = lo[1]; j <= hi[1]; j++) for (let i = lo[0]; i <= hi[0]; i++) {
      const f = phi[i + g.nx * (j + g.ny * k)];
      if (f > 0) total -= f * (1 - share([i + 0.5 - b[0] / dx, j + 0.5 - b[1] / dx, k + 0.5 - b[2] / dx], R / dx));
    }
    return total;
  }
  setBody(i, { pos, radius, density, vel = [0, 0, 0] }) {
    const b = this.bodies, o = i * BODY_FLOATS;
    b.fill(0, o, o + BODY_FLOATS);
    b.set(pos, o); b[o + 3] = radius; b.set(vel, o + 4);
    b[o + 7] = density * (4 / 3) * Math.PI * radius ** 3; b[o + 15] = b[o + 7];
    this.device.queue.writeBuffer(this.bodyBuf, 0, b);
    this.#retarget();
  }
  // Places the fixed box of the option box with its centre at pos.
  setBox(pos) {
    const b = this.bodies;
    b.fill(0, 0, BODY_FLOATS);
    b.set(pos, 0); b[3] = Math.hypot(...this.grid.box); b[7] = 1;
    this.device.queue.writeBuffer(this.bodyBuf, 0, b);
    this.#retarget();
  }
  // The hand has a strength (maxForce) and nothing else of its own. Its
  // spring reaches that strength when the ball is one radius from the
  // pointer, and its damper is critical for the ball's mass: the fastest
  // approach that does not pass the pointer. In water, where the water that
  // moves with the ball adds half the displaced mass, the damping ratio of
  // the page's ball is 0.71, at which a ball still moves no further than
  // its pointer at any frequency.
  setControl(i, { target = [0, 0, 0], grab = 0, resetPos = null, maxForce = 120, kSpring = maxForce / (this.bodies[i * BODY_FLOATS + 3] || this.opts.maxRadius), cSpring = 2 * Math.sqrt(kSpring * this.bodies[i * BODY_FLOATS + 7]), maxSpeed = this.opts.handSpeed }) {
    const c = this.ctl, o = i * 12;
    c.set(target, o); c[o + 3] = grab;
    this.held = grab > 0;
    c.set(resetPos || [0, 0, 0], o + 4); c[o + 7] = resetPos ? 1 : 0;
    c[o + 8] = kSpring; c[o + 9] = cSpring; c[o + 10] = maxForce; c[o + 11] = maxSpeed;
    this.device.queue.writeBuffer(this.ctlBuf, 0, c);
  }

  runJob(pass, j) {
    pass.setPipeline(j.pipeline);
    pass.setBindGroup(0, j.group);
    pass.dispatchWorkgroups(j.count[0], j.count[1], j.count[2]);
  }
  // One V cycle on A starting at level k (-1 is the fine grid, where it
  // computes z from r). Sweeps before the coarse grid run colour 0 then 1,
  // sweeps after it 1 then 0, which makes the cycle a symmetric operator.
  // alt: z is in this.d.
  vcycle(pass, k = -1, alt = false) {
    const o = this.opts, lv = this.levels, J = alt ? this.jobs.alt : this.jobs;
    const sm = k < 0 ? J.smooth0 : lv[k].smooth;
    const next = lv[k + 1];
    // The restriction relies on the last pass before it being colour 1.
    const pre = k < 0 ? o.pre : o.preC ?? o.pre, post = k < 0 ? o.post : o.postC ?? o.post;
    const n = Math.max(1, pre);
    for (let s = 0; s < n; s++) {
      const a = k < 0 && s === 0 ? J.smoothFirst : sm;
      this.runJob(pass, a[0]); this.runJob(pass, a[s === n - 1 ? 2 : 1]);
    }
    this.runJob(pass, k < 0 && alt ? J.restrict : next.restrict);
    if (next.cg) this.runJob(pass, next.cg); else this.vcycle(pass, k + 1);
    this.runJob(pass, k < 0 && alt ? J.prolong : next.prolong);
    for (let s = 0; s < post; s++) { this.runJob(pass, sm[s === 0 ? 2 : 1]); this.runJob(pass, sm[0]); }
  }
  // Residual of the last pressure, r = b - S x.
  residual(pass) {
    this.runJob(pass, this.jobs.bodyDotX);
    this.runJob(pass, this.jobs.resid);
  }
  // One iteration of preconditioned conjugate gradients.
  iterate(pass, first, last) {
    const J = this.jobs, late = (name) => J[name] ??= this.lateJobs[name]();
    this.vcycle(pass);
    this.runJob(pass, J.bodyDotZ);
    this.runJob(pass, first ? J.matvecFirst : late('matvec'));
    this.runJob(pass, J.reduce[first ? 0 : 1]);
    this.runJob(pass, last ? J.updateLast : late(first ? 'updateFirst' : 'update'));
  }
  // The two iterations of a step, which are iterate(first) and iterate(last)
  // without the copies of z and t and without storing the last t.
  solveTwo(pass) {
    const J = this.jobs, A = J.alt;
    this.vcycle(pass);
    this.runJob(pass, J.bodyDotZ); this.runJob(pass, J.matvecFirst); this.runJob(pass, J.reduce[0]); this.runJob(pass, J.updateTwo);
    this.vcycle(pass, -1, true);
    this.runJob(pass, A.bodyDotZ); this.runJob(pass, A.matvec); this.runJob(pass, J.reduce[1]); this.runJob(pass, A.updateLast);
  }
  // Everything of a step before the pressure solve, and everything after.
  prepare(pass) {
    const J = this.jobs, o = this.opts;
    this.runJob(pass, J.bodyMove);
    this.runJob(pass, J.advect);
    for (let m = 0; m < this.dispatched; m++) for (const j of J.thinc[m][(this.thincParity + m) & 1]) this.runJob(pass, j);
    this.thincParity ^= 1;
    // The transport read the cut table of the ball before it moved. From here
    // on the table is that of the ball where it is now.
    this.runJob(pass, J.cut);
    if (!this.grid.box) this.runJob(pass, J.bodyHull[this.phiCur]);
    for (const j of J.flood[this.phiCur]) this.runJob(pass, j);
    this.runJob(pass, J.coef[this.phiCur]);
    for (const L of this.levels) this.runJob(pass, L.build);
    for (const L of this.levels) this.runJob(pass, L.diag);
  }
  finish(pass) {
    this.runJob(pass, this.jobs.bodySolve);
    this.runJob(pass, this.jobs.project[this.phiCur]);
    this.runJob(pass, this.jobs.bodySlip[this.phiCur]);
    for (const j of this.jobs.wet) this.runJob(pass, j);
  }

  // Advance n steps of length dt.
  // pass: an optional descriptor for the compute pass, to time it.
  step(encoder, n = 1, passDesc) {
    this.phi0 = null;
    const o = this.opts;
    // Sub-steps to dispatch: enough for twice the fastest velocity of the last
    // frame read back (the reading is one or two frames old), and while the
    // hand holds the body for the fastest motion it can give it. The solver
    // uses as many of them as the velocity field of this step needs.
    const speed = Math.max(2 * this.maxSpeed, this.held ? o.handSpeed : 0);
    const k = o.autoThinc ? Math.min(o.maxThinc, Math.max(1, Math.ceil(speed * o.dt / (o.cfl * this.grid.dx)))) : o.thinc;
    if (k !== this.dispatched) { this.dispatched = k; this.writeParams(); }
    const pass = encoder.beginComputePass(passDesc);
    for (let s = 0; s < n; s++) {
      this.prepare(pass);
      this.residual(pass);
      if (o.cycles === 2) this.solveTwo(pass); else for (let c = 0; c < o.cycles; c++) this.iterate(pass, c === 0, c === o.cycles - 1);
      this.finish(pass);
    }
    this.runJob(pass, this.jobs.field[this.phiCur]);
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
  // Change the time step. It may change every step.
  setDt(dt) {
    if (dt === this.opts.dt) return;
    this.opts.dt = dt;
    this.writeParams();
  }
  // Latest body state and fastest velocity, one or two frames old.
  readBodies() {
    if (this.reading) return;
    this.reading = true;
    Promise.all([this.read(this.bodyBuf), this.read(this.fastBuf, Uint32Array)]).then(([b, f]) => {
      this.bodies.set(b); this.maxSpeed = f[0] / 1000; this.reading = false;
    });
  }
}
