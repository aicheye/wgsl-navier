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
const SIGMA = vec3f(${o.absorption.map(fl).join(', ')});   // absorption of water per metre, for red, green, blue
const N_G = ${fl(o.glassIndex)};                 // refractive index of the glass
const SIGMA_G = vec3f(${o.glassAbsorption.map(fl).join(', ')});   // absorption of the glass per metre
const WALL = ${fl(o.wall)};                      // glass thickness
// The glass: everything between the tank and this box. It stands on the table
// (y = 0) and its top is level with the top of the grid.
const G_LO = vec3f(${fl(-o.wall)}, 0.0, ${fl(-o.wall)});
const G_HI = vec3f(${fl(lx + o.wall)}, ${fl(ly)}, ${fl(lz + o.wall)});
const GLASS_EVENTS = ${o.glassEvents};
const GUIDE_HITS = ${o.guideHits};
const FOLLOW = ${fl(o.follow)};
const LAMP_R = ${fl(o.lampRadius)};
const MAX_STEPS = ${o.maxSteps};
const STEP = ${fl(0.75 * g.dx)};
const PN = vec2i(${o.photons[0]}, ${o.photons[1]});
const MARGIN = ${fl(o.margin)};
const N_BODIES = ${sim.nBodies};
const N_COAT = 1.5;                              // the ball's glossy coat
const BP = vec2i(${o.ballPhotons[0]}, ${o.ballPhotons[1]});
const CHART = 4.1;                               // width of a ball's map: the disc of radius 2 and a margin
const N_MAPS = ${Math.max(sim.nBodies, 1)};      // maps side by side in the balls' texture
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

// Ray marching through the field. The including shader declares volTex (the
// gradient of the field in xyz and the field in w), coarseTex and lin.
const MARCH = /* wgsl */ `
fn safe(d: vec3f) -> vec3f { return select(d, vec3f(1e-6), abs(d) < vec3f(1e-6)); }
fn fieldAt(p: vec3f) -> f32 { return textureSampleLevel(volTex, lin, p * INV_SIZE, 0.0).w; }
// Gradient of the volume fraction: points into the water.
fn gradAt(p: vec3f) -> vec3f { return textureSampleLevel(volTex, lin, p * INV_SIZE, 0.0).xyz; }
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
// Blocks of 4x4x4 cells that hold no interface are crossed in one step, and
// so are the blocks of 16x16x16 cells that hold none: a texel of coarseTex
// has the range of its own block in xy and of the larger block in zw.
fn march(o: vec3f, d: vec3f, tMax: f32, water: ptr<function, bool>) -> f32 {
  let inv = 1.0 / safe(d);
  var t = 0.0; var tPrev = 0.0; var fPrev = 0.5;
  var armed = false; var misses = 0;
  for (var i = 0; i < MAX_STEPS; i++) {
    if (t >= tMax) { break; }
    let p = o + d * t;
    let bc = clamp(vec3i(p * INV_BLOCK), vec3i(0), CDIMS - 1);
    let m4 = textureLoad(coarseTex, bc, 0);
    let big = m4.z > 0.5 || m4.w < 0.5;
    let mm = select(m4.xy, m4.zw, big);
    if (mm.x > 0.5 || mm.y < 0.5) {
      *water = mm.x > 0.5;
      armed = true;
      let nb = select((vec3f(bc) + step(vec3f(0.0), d)) * BLOCK, (vec3f(bc >> vec3u(2u)) + step(vec3f(0.0), d)) * (4.0 * BLOCK), big);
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

// A ray across a pane, in closed form. n is the normal of the face the ray
// came in through, pointing against it.
//   end: 1 into the tank, 2 out into the room, -1 when the ray meets an edge
//        of the pane or is mostly mirrored back by a face of the tank: then
//        it has to be followed face by face.
//   p, d: where it leaves and its direction after that face. water: the medium
//        it enters (end 1). len: path in the glass. w: what the faces let pass.
//   R: reflectance of the face it left through. hits: reflections on the way.
//   lw, lp, ld, llen: when the outer face reflected part of the light and that
//        part was followed, the rest: its share, where it left, its direction
//        and its path in the glass.
struct Walk {
  p: vec3f, len: f32,
  d: vec3f, w: f32,
  lp: vec3f, lw: f32,
  ld: vec3f, llen: f32,
  R: f32, end: i32, hits: i32, water: bool,
};
//
// From the room straight across a pane into the tank. q: where it entered,
// dg: its direction in the glass.
fn crossIn(q: vec3f, dg: vec3f, n: vec3f) -> Walk {
  var W: Walk;
  W.end = -1; W.lw = 0.0; W.hits = 0;
  let cg = -dot(dg, n);
  let lg = WALL / cg;
  let qi = q + dg * lg;
  let t = abs(n);                                   // 1 on the axis across the pane
  if (!all(((qi > vec3f(0.0)) & (qi < SIZE)) | (t > vec3f(0.5)))) { return W; }
  let p = clamp(qi, vec3f(1e-4), SIZE - 1e-4);
  let wet = fieldAt(p - n * (0.5 * DX)) > 0.5;
  let eta = N_G / select(1.0, N_W, wet);
  let R = fresnel(cg, eta);
  if (R > 0.5) { return W; }
  W.p = p; W.d = refract(dg, n, eta); W.len = lg; W.w = 1.0 - R; W.R = R; W.end = 1; W.water = wet;
  return W;
}
// From the tank across a pane: out into the room, or mirrored by the outer
// face and back into the tank.
fn crossOut(q: vec3f, dg: vec3f, n: vec3f) -> Walk {
  var W: Walk;
  W.end = -1; W.lw = 0.0; W.hits = 0;
  let cg = -dot(dg, n);
  let lg = WALL / cg;
  let qo = q + dg * lg;
  let t = abs(n);
  if (!all(((qo > G_LO) & (qo < G_HI)) | (t > vec3f(0.5)))) { return W; }
  let R = fresnel(cg, N_G);
  if (R <= FOLLOW) {
    W.p = qo; W.d = refract(dg, n, N_G); W.len = lg; W.w = 1.0 - R; W.R = R; W.end = 2;
    return W;
  }
  let dr = reflect(dg, n);
  let qr = qo + dr * lg;
  if (!all(((qr > vec3f(0.0)) & (qr < SIZE)) | (t > vec3f(0.5)))) { return W; }
  let p = clamp(qr, vec3f(1e-4), SIZE - 1e-4);
  let wet = fieldAt(p + n * (0.5 * DX)) > 0.5;
  let eta = N_G / select(1.0, N_W, wet);
  let R3 = fresnel(cg, eta);
  if (R3 > 0.5) { return W; }
  if (R < 1.0) { W.lw = 1.0 - R; W.lp = qo; W.ld = refract(dg, n, N_G); W.llen = lg; }
  W.p = p; W.d = refract(dr, -n, eta); W.len = 2.0 * lg; W.w = R * (1.0 - R3); W.R = R3; W.end = 1; W.hits = 1; W.water = wet;
  return W;
}
// A pane met from inside the tank, as a mirror: both faces, with the
// reflections between them summed. x: share of the light sent back in. y: how
// far along the pane the light from the outer face comes back, times its share
// of x. z: its path in the glass, times its share.
fn paneMirror(d: vec3f, n: vec3f, wet: bool) -> vec3f {
  let eta = select(1.0, N_W, wet) / N_G;
  let cosi = -dot(d, n);
  let R1 = fresnel(cosi, eta);
  let sin2 = eta * eta * (1.0 - cosi * cosi);
  let cosg = sqrt(1.0 - sin2);
  let R2 = fresnel(cosg, N_G);
  let far = (1.0 - R1) * (1.0 - R1) * R2 / (1.0 - R1 * R2);
  let share = far / max(R1 + far, 1e-9);
  return vec3f(R1 + far, share * 2.0 * WALL * sqrt(sin2) / cosg, share * 2.0 * WALL / cosg);
}
`;

// ---- the field with its gradient, and its range in each 4x4x4 block ----------
// One pass with one workgroup per block. A thread loads the 27 cells around
// its own once. From them it writes the gradient beside the field value, so
// a ray reads both from the same texels: central differences, averaged with
// (1 2 1)/4 weights across the other two axes, which interpolate to surface
// normals without creases at cell boundaries. The cells the 64 threads of a
// workgroup load are the block and one cell around it, which is every value
// that trilinear sampling inside the block can read, so their smallest and
// largest value is the range the ray march skips blocks by.
export const volumeWgsl = (sim, o) => renderHead(sim, o) + /* wgsl */ `
@group(0) @binding(0) var<storage, read> field: array<f32>;
@group(0) @binding(1) var vol: texture_storage_3d<rgba16float, write>;
@group(0) @binding(2) var coarse: texture_storage_3d<rgba16float, write>;
var<workgroup> lows: array<f32, 64>;
var<workgroup> highs: array<f32, 64>;
fn at(c: vec3i) -> f32 { let q = clamp(c, vec3i(0), IDIMS - 1); return field[q.x + IDIMS.x * (q.y + IDIMS.y * q.z)]; }
@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(local_invocation_index) li: u32, @builtin(workgroup_id) wid: vec3u) {
  let c = vec3i(gid);
  var lo = 1e9; var hi = -1e9; var g = vec3f(0.0); var own = 0.0;
  for (var z = -1; z <= 1; z++) { for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) {
    let o = vec3i(x, y, z);
    let f = at(c + o);
    lo = min(lo, f); hi = max(hi, f);
    if (x == 0 && y == 0 && z == 0) { own = f; }
    // The difference along one axis with the weights 2 - |offset| of the other two.
    let w = vec3f(2 - abs(o));
    g += vec3f(o) * w.yzx * w.zxy * f;
  } } }
  textureStore(vol, c, vec4f(g / 32.0, own));
  lows[li] = lo; highs[li] = hi;
  workgroupBarrier();
  if (li == 0u) {
    for (var k = 1; k < 64; k++) { lo = min(lo, lows[k]); hi = max(hi, highs[k]); }
    textureStore(coarse, vec3i(wid), vec4f(lo, hi, 0.0, 0.0));
  }
}
`;

// ---- light rays from the lamp -----------------------------------------------
// The lamp is a sphere, so it lights every point from a disc of directions.
// The disc is stood for by four points, at (+-a, +-a) across the ray with
// a = LAMP_R / sqrt(8), and a Gaussian of the same width a around each, which
// is applied to the floor afterwards (see the blur). The four points and the
// Gaussian together have the second moments of the disc, and a is the widest
// spacing at which neighbouring copies of a feature still merge into one.
//
// One ray per node of a grid of aim points on the floor plane. The node
// (i, j) belongs to the lamp point (i mod 2, j mod 2), so the rays of one lamp
// point form a grid of twice the spacing. Each ray is followed through the
// glass and the water, and its landing point on the floor is stored as
// (x, z, path length in water, light). Light < 0 marks a ray that did not
// reach the floor. Otherwise its whole part is the share of the light that
// arrives, in 1/1023, and its fraction is half the path length in glass.
// A ray that meets a body, the rim or an edge of the glass carries on with
// no light, which gives the shadow an edge one ray spacing wide. A ray
// mirrored by a pane stores its landing point mirrored back through that pane,
// so that the landing points of neighbouring rays stay next to each other.
// The range of each block of 16x16x16 cells, beside the range of each of its
// 64 blocks of 4x4x4.
export const rangesWgsl = (sim, o) => renderHead(sim, o) + /* wgsl */ `
@group(0) @binding(0) var raw: texture_3d<f32>;
@group(0) @binding(1) var coarse: texture_storage_3d<rgba16float, write>;
@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let c = vec3i(gid);
  if (any(c >= CDIMS)) { return; }
  let base = (c >> vec3u(2u)) << vec3u(2u);
  var lo = 1e9; var hi = -1e9;
  for (var k = 0; k < 64; k++) {
    let m = textureLoad(raw, base + vec3i(k & 3, (k >> 2) & 3, k >> 4), 0).xy;
    lo = min(lo, m.x); hi = max(hi, m.y);
  }
  textureStore(coarse, c, vec4f(textureLoad(raw, c, 0).xy, lo, hi));
}
`;
export const LAMP_POINT = Math.SQRT1_2 / 2;    // a / LAMP_R
// A ball's map: the whole sphere on a disc of radius 2, by Lambert's
// equal-area projection about the direction to the lamp. An area on the map
// times the square of the radius is the area on the ball.
const BALL_CHART = /* wgsl */ `
fn chartOf(n: vec3f, centre: vec3f) -> vec2f {
  let a = normalize(U.lamp - centre);
  let u = normalize(cross(a, select(vec3f(0.0, 0.0, 1.0), vec3f(1.0, 0.0, 0.0), abs(a.z) > 0.9)));
  let v = cross(a, u);
  return sqrt(2.0 / max(1.0 + dot(n, a), 1e-4)) * vec2f(dot(n, u), dot(n, v));
}
// The direction from the ball's centre of the point X of the map.
fn chartNormal(X: vec2f, centre: vec3f) -> vec3f {
  let a = normalize(U.lamp - centre);
  let u = normalize(cross(a, select(vec3f(0.0, 0.0, 1.0), vec3f(1.0, 0.0, 0.0), abs(a.z) > 0.9)));
  let v = cross(a, u);
  let r2 = min(dot(X, X), 4.0);
  return sqrt(1.0 - 0.25 * r2) * (X.x * u + X.y * v) + (1.0 - 0.5 * r2) * a;
}
`;
const FRESNEL = MARCH.match(/fn fresnel[\s\S]*?\n}\n/)[0];
// The light rays. Each starts at one of four points of the lamp and is aimed
// at a node of a grid on the floor plane.
//   floor batch (ball false): followed to the floor of the tank. The nodes
//     whose rays meet ball b are recorded in box[4 b ..]: lowest x, lowest y,
//     highest x, highest y.
//   ball batch (ball true): a finer grid over the nodes recorded for ball
//     gid.z (and two more on each side), followed to that ball. photons: the
//     point of the ball's map it meets, the path in water, the share of the
//     light left (and the path in glass, as for the floor). dirs: its
//     direction there, and its distance from the ball's centre over the
//     radius, negative when it arrives through air. A ray that misses gives
//     the same for the point where it came closest to the ball.
const photonSrc = (sim, o, ball) => renderHead(sim, o) + /* wgsl */ `
@group(0) @binding(0) var<uniform> U: Scene;
@group(0) @binding(1) var volTex: texture_3d<f32>;
@group(0) @binding(2) var coarseTex: texture_3d<f32>;
@group(0) @binding(3) var lin: sampler;
@group(0) @binding(4) var<storage, read> bodies: array<Body, 2>;
@group(0) @binding(5) var<storage, read_write> photons: array<vec4f>;
@group(0) @binding(6) var<storage, ${ball ? 'read' : 'read_write'}> box: array<${ball ? 'u32' : 'atomic<u32>'}, ${4 * Math.max(sim.nBodies, 1)}>;
${ball ? '@group(0) @binding(7) var<storage, read_write> dirs: array<vec4f>;' : ''}
` + MARCH + BALL_CHART + /* wgsl */ `
fn trace(o: vec3f, aim: vec3f, ${ball ? 'bi: i32, at: i32' : 'c: vec2i'}) -> vec4f {
  let dead = vec4f(0.0, 0.0, 0.0, -1.0);
  var d = normalize(aim - o);
  let inv = 1.0 / safe(d);
  // The glass box, and the tank inside it.
  let ta = (G_LO - o) * inv; let tb = (G_HI - o) * inv;
  let tmn = min(ta, tb); let tmx = max(ta, tb);
  let tN = max(tmn.x, max(tmn.y, tmn.z)); let tF = min(tmx.x, min(tmx.y, tmx.z));
  if (tN > tF || tN < 0.0) { return dead; }
  let ta2 = -o * inv; let tb2 = (SIZE - o) * inv;
  let tmn2 = min(ta2, tb2); let tmx2 = max(ta2, tb2);
  let tN2 = max(tmn2.x, max(tmn2.y, tmn2.z)); let tF2 = min(tmx2.x, min(tmx2.y, tmx2.z));
  var axis = 0;
  if (tmn.y >= tmn.x && tmn.y >= tmn.z) { axis = 1; } else if (tmn.z >= tmn.x) { axis = 2; }
  let q0 = o + d * tN;
  var p: vec3f; var water = false;
  var w = 1.0; var len = 0.0; var glen = 0.0;
  var blocked = true;
  if (axis == 1) {
    // From above: through the open top, or onto the rim.
    blocked = any(q0.xz <= vec2f(0.0)) || any(q0.xz >= SIZE.xz);
    p = clamp(q0, vec3f(1e-4), SIZE - 1e-4);
  } else {
    // Through a pane, straight across it.
    let n = -sign(d[axis]) * axisVec(axis);
    let R1 = fresnel(-dot(d, n), 1.0 / N_G);
    let W = crossIn(q0, refract(d, n, 1.0 / N_G), n);
    if (W.end == 1) {
      blocked = false;
      p = W.p; d = W.d; water = W.water;
      w = (1.0 - R1) * W.w / (1.0 - R1 * W.R); glen = W.len;
    }
  }
  if (blocked) {
    if (tN2 > tF2) { return dead; }
    p = clamp(o + d * tN2, vec3f(1e-4), SIZE - 1e-4);
    w = 0.0;
  }
  if (blocked || axis == 1) { water = fieldAt(p + d * STEP) > 0.5; }
  var sgn = vec2f(1.0); var off = vec2f(0.0);
${ball ? `
  let B = bodies[bi];
  dirs[at] = vec4f(d, 1.0);
  // The point of the ray nearest to the ball's centre so far, from the
  // centre, and the ray there.
  var near = vec3f(0.0, 1.0, 0.0); var nd = 1e9; var ndir = d; var nw = 0.0; var nlen = 0.0; var nglen = 0.0; var nwater = false;` : ''}
  for (var ev = 0; ev < 6; ev++) {
    let ex = boxExit(p, d);
    let tMax = ex.x;
${ball ? `
    // To the first ball on this stretch, or to the water surface before it.
    var tb1 = tMax; var hb = -1;
    for (var b = 0; b < N_BODIES; b++) {
      let ts = sphere(p, d, bodies[b].pos, bodies[b].radius);
      if (ts > 0.0 && ts < tb1) { tb1 = ts; hb = b; }
    }
    let th = march(p, d, tb1, &water);
    let lim = select(tb1, th, th >= 0.0);
    let tc = clamp(dot(B.pos - p, d), 0.0, lim);
    let pc = p + d * tc - B.pos;
    if (dot(pc, pc) < nd) { nd = dot(pc, pc); near = pc; ndir = d; nw = w; nlen = len + select(0.0, tc, water); nglen = glen; nwater = water; }
    if (th < 0.0 && hb >= 0) {
      // In the shadow of another ball.
      if (hb != bi) { nw = 0.0; break; }
      if (water) { len += tb1; }
      let n = normalize(p + d * tb1 - B.pos);
      dirs[at] = vec4f(d, select(-1.0, 1.0, water));
      return vec4f(chartOf(n, B.pos), len, floor(w * 1023.0 + 0.5) + min(0.5 * glen, 0.99));
    }` : `
    // The water surface first: a ball beyond it is not on this stretch.
    let th = march(p, d, tMax, &water);
    let lim = select(tMax, th, th >= 0.0);
    for (var b = 0; b < N_BODIES; b++) {
      let ts = sphere(p, d, bodies[b].pos, bodies[b].radius);
      if (ts > 0.0 && ts < lim) {
        w = 0.0;
        atomicMin(&box[4 * b], u32(c.x)); atomicMin(&box[4 * b + 1], u32(c.y));
        atomicMax(&box[4 * b + 2], u32(c.x)); atomicMax(&box[4 * b + 3], u32(c.y));
      }
    }`}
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
${ball ? `      break;` : `      if (d.y < 0.0) { return vec4f(sgn * q.xz + off, len, floor(w * 1023.0 + 0.5) + min(0.5 * glen, 0.99)); }
      return dead;`}
    }
    // A pane: the light it sends back in, when that is more than FOLLOW of
    // what the ray carries.
    let n = -sign(d[a]) * axisVec(a);
    let M = paneMirror(d, n, water);
    if (M.x <= FOLLOW) { ${ball ? 'break' : 'return dead'}; }
    w *= M.x; glen += M.z;
    let h = a / 2;
    off[h] += sgn[h] * 2.0 * q[a]; sgn[h] = -sgn[h];
    let along = d - n * dot(d, n);
    p = clamp(q + along * (M.y / max(length(along), 1e-6)), vec3f(1e-4), SIZE - 1e-4);
    d = reflect(d, n);
  }
${ball ? `  dirs[at] = vec4f(ndir, select(-1.0, 1.0, nwater) * max(sqrt(nd) / B.radius, 1.0));
  return vec4f(chartOf(normalize(near), B.pos), nlen, floor(nw * 1023.0 + 0.5) + min(0.5 * nglen, 0.99));` : `  return dead;`}
}
// The lamp point of the node c.
fn lampPoint(c: vec2i, aim: vec3f) -> vec3f {
  let f = normalize(aim - U.lamp);
  let u = normalize(cross(f, vec3f(0.0, 0.0, 1.0)));
  let v = cross(f, u);
  let s = vec2f(c & vec2i(1)) * 2.0 - 1.0;
  return U.lamp + (${fl(LAMP_POINT)} * LAMP_R) * (s.x * u + s.y * v);
}
${ball ? `
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let c = vec2i(gid.xy); let bi = i32(gid.z);
  if (any(c >= BP)) { return; }
  let at = bi * BP.x * BP.y + c.x + BP.x * c.y;
  if (box[4 * bi] > box[4 * bi + 2]) { photons[at] = vec4f(0.0, 0.0, 0.0, -1.0); return; }
  let aimxz = ballAim(vec2f(c), bi);
  let aim = vec3f(aimxz.x, 0.0, aimxz.y);
  photons[at] = trace(lampPoint(c, aim), aim, bi, at);
}` : `
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let c = vec2i(gid.xy);
  if (any(c >= PN)) { return; }
  let g = vec2f(c) / vec2f(PN - 1);
  let ext = SIZE.xz * (1.0 + 2.0 * MARGIN);
  let aim = vec3f(-MARGIN * SIZE.x + g.x * ext.x, 0.0, -MARGIN * SIZE.z + g.y * ext.y);
  photons[c.x + PN.x * c.y] = trace(lampPoint(c, aim), aim, c);
}`}
`;
// Where on the floor plane the node c of a ball's batch is aimed. Declared
// where box is an array of u32.
const BALL_AIM = /* wgsl */ `
fn ballAim(c: vec2f, bi: i32) -> vec2f {
  let lo = vec2f(f32(box[4 * bi]), f32(box[4 * bi + 1])) - 2.0;
  let hi = vec2f(f32(box[4 * bi + 2]), f32(box[4 * bi + 3])) + 2.0;
  let ext = SIZE.xz * (1.0 + 2.0 * MARGIN) / vec2f(PN - 1);
  return -MARGIN * SIZE.xz + mix(lo, hi, c / vec2f(BP - 1)) * ext;
}
`;
export const photonWgsl = (sim, o) => photonSrc(sim, o, false);
export const ballPhotonWgsl = (sim, o) => photonSrc(sim, o, true) + BALL_AIM;

// ---- the light on a ball --------------------------------------------------------
// The mesh of a ball's batch, drawn on the ball's map. A triangle of rays
// carries the light that the same triangle would shed on the floor plane
// without the tank. Where it arrives, that light is spread over the area of
// the triangle across the rays, taken between the points where the rays meet
// the ball or pass closest to it. A texel of the map takes that irradiance
// times the cosine between its normal and the rays, and times what the coat
// lets in at that angle. A triangle with rays that miss the ball reaches to
// the edge of the lit side, where the cosine is zero. One instance per ball
// and lamp point. The maps of the balls lie side by side.
export const ballCausticWgsl = (sim, o) => renderHead(sim, o) + /* wgsl */ `
@group(0) @binding(0) var<uniform> U: Scene;
@group(0) @binding(1) var<storage, read> photons: array<vec4f>;
@group(0) @binding(2) var<storage, read> box: array<u32, ${4 * Math.max(sim.nBodies, 1)}>;
@group(0) @binding(3) var<storage, read> bodies: array<Body, 2>;
@group(0) @binding(4) var<storage, read> dirs: array<vec4f>;
` + BALL_AIM + BALL_CHART + FRESNEL + /* wgsl */ `
struct VOut {
  @builtin(position) pos: vec4f,
  @location(0) @interpolate(flat) e: vec3f,     // irradiance across the rays
  @location(1) w: f32,                          // share of the light left
  @location(2) X: vec2f,                        // point of the map
  @location(3) d: vec3f,                        // direction of the rays
  @location(4) @interpolate(flat) eta: f32,     // index of the medium over the coat's
  @location(5) @interpolate(flat) bi: u32,
};
const HB = vec2u(${Math.floor(o.ballPhotons[0] / 2)}u, ${Math.floor(o.ballPhotons[1] / 2)}u);   // nodes of one lamp point
const TEXEL = ${fl((4.1 / o.ballMap) ** 2)};                                                    // area of a texel of the map, on a ball of radius 1
@vertex
fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) inst: u32) -> VOut {
  let quad = vi / 6u; let k = vi % 6u;
  let w = HB.x - 1u;
  let bi = inst / 4u; let sub = inst % 4u;
  let base = 2u * vec2u(quad % w, quad / w) + vec2u(sub & 1u, sub >> 1u);
  var ca = base; var cb = base + vec2u(2u, 0u); var cc = base + vec2u(0u, 2u);
  if (k >= 3u) { ca = base + vec2u(2u, 0u); cb = base + vec2u(2u, 2u); }
  let first = bi * u32(BP.x * BP.y);
  let ia = first + ca.x + u32(BP.x) * ca.y; let ib = first + cb.x + u32(BP.x) * cb.y; let ic = first + cc.x + u32(BP.x) * cc.y;
  let pa = photons[ia]; let pb = photons[ib]; let pc = photons[ic];
  let da = dirs[ia]; let db = dirs[ib]; let dc = dirs[ic];
  var out: VOut;
  out.pos = vec4f(2.0, 2.0, 2.0, 1.0); out.e = vec3f(0.0); out.w = 0.0; out.X = vec2f(0.0); out.d = vec3f(0.0, -1.0, 0.0); out.eta = 1.0; out.bi = bi;
  if (pa.w < 0.0 || pb.w < 0.0 || pc.w < 0.0) { return out; }
  // No ray of the three meets the ball.
  if (min(abs(da.w), min(abs(db.w), abs(dc.w))) > 1.0) { return out; }
  let B = bodies[bi];
  // Where the rays meet the ball or pass closest to it, from its centre.
  let qa = abs(da.w) * B.radius * chartNormal(pa.xy, B.pos); let qb = abs(db.w) * B.radius * chartNormal(pb.xy, B.pos); let qc = abs(dc.w) * B.radius * chartNormal(pc.xy, B.pos);
  let dm = normalize(da.xyz + db.xyz + dc.xyz);
  let across = 0.5 * abs(dot(cross(qb - qa, qc - qa), dm));
  let fa = ballAim(vec2f(ca), i32(bi)); let fb = ballAim(vec2f(cb), i32(bi)); let fc = ballAim(vec2f(cc), i32(bi));
  let area0 = 0.5 * abs((fb.x - fa.x) * (fc.y - fa.y) - (fb.y - fa.y) * (fc.x - fa.x));
  let aim = (fa + fb + fc) / 3.0;
  let L = U.lamp - vec3f(aim.x, 0.0, aim.y);
  let r2 = dot(L, L);
  let e0 = 0.25 * U.lampI * max(L.y, 0.0) / (r2 * sqrt(r2));
  let len = (pa.z + pb.z + pc.z) / 3.0;
  let glen = 2.0 * (fract(pa.w) + fract(pb.w) + fract(pc.w)) / 3.0;
  out.e = e0 * area0 / max(across, B.radius * B.radius * TEXEL) * exp(-SIGMA * len - SIGMA_G * glen);
  let me = select(select(pc, pb, k % 3u == 1u), pa, k % 3u == 0u);
  let md = select(select(dc, db, k % 3u == 1u), da, k % 3u == 0u);
  out.w = floor(me.w) / 1023.0;
  out.X = me.xy; out.d = md.xyz;
  out.eta = select(1.0, N_W, da.w + db.w + dc.w > 0.0) / N_COAT;
  out.pos = vec4f((f32(bi) + 0.5 + me.x / CHART) / f32(N_MAPS) * 2.0 - 1.0, -2.0 * me.y / CHART, 0.0, 1.0);
  return out;
}
@fragment
fn fs(v: VOut) -> @location(0) vec4f {
  let n = chartNormal(v.X, bodies[v.bi].pos);
  let c = max(-dot(n, normalize(v.d)), 0.0);
  return vec4f(v.e * (v.w * c * (1.0 - fresnel(c, v.eta))), 1.0);
}
`;

// ---- floor irradiance from the light rays -----------------------------------
// Each triangle of neighbouring rays of one lamp point is drawn where it
// lands. The light it carries is what the same triangle would receive on a
// bare floor from a quarter of the lamp, so its irradiance is that value times
// (aimed area / landed area). A triangle is taken to land on no less than one
// texel of the map, which is what the map can hold. A ray that the walls
// reflect is recorded where it would land if it went on straight, in a mirror
// image of the tank beside the tank. A triangle is drawn once for each image
// its three corners lie in, folded back by that image's reflections and cut
// off at the edge of the map, so each of the four meshes is drawn three times.
// The light rays' landing points as a mesh: the triangles between the nodes
// of one lamp point. A triangle whose nodes landed in different mirror
// images of the tank is drawn once for each image, and the edge of the map
// cuts each copy at the wall. Few triangles are like that, so the pass
// foldsWgsl lists them and the first draw takes every triangle in the image
// of its first node only.
const TRIS = (o) => /* wgsl */ `
const HN = vec2u(${Math.floor(o.photons[0] / 2)}u, ${Math.floor(o.photons[1] / 2)}u);   // nodes of one lamp point
fn node(c: vec2u) -> vec4f { return photons[c.x + u32(PN.x) * c.y]; }
// The nodes of corner 0, 1, 2 of triangle t (0 or 1) of a quad, for lamp point sub.
fn corners(quad: u32, sub: u32, t: u32) -> array<vec2u, 3> {
  let w = HN.x - 1u;
  let base = 2u * vec2u(quad % w, quad / w) + vec2u(sub & 1u, sub >> 1u);
  if (t == 1u) { return array<vec2u, 3>(base + vec2u(2u, 0u), base + vec2u(2u, 2u), base + vec2u(0u, 2u)); }
  return array<vec2u, 3>(base, base + vec2u(2u, 0u), base + vec2u(0u, 2u));
}
`;
export const foldsWgsl = (sim, o) => renderHead(sim, o) + /* wgsl */ `
@group(0) @binding(0) var<storage, read> photons: array<vec4f>;
@group(0) @binding(1) var<storage, read_write> args: array<atomic<u32>, 4>;   // the indirect draw: [0] is its vertex count
@group(0) @binding(2) var<storage, read_write> list: array<u32>;
` + TRIS(o) + /* wgsl */ `
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= HN.x - 1u || gid.y >= HN.y - 1u) { return; }
  let quad = gid.x + (HN.x - 1u) * gid.y;
  for (var t = 0u; t < 2u; t++) {
    let c = corners(quad, gid.z, t);
    let pa = node(c[0]); let pb = node(c[1]); let pc = node(c[2]);
    if (pa.w < 0.0 || pb.w < 0.0 || pc.w < 0.0) { continue; }
    let ia = floor(pa.xy * INV_SIZE.xz); let ib = floor(pb.xy * INV_SIZE.xz); let ic = floor(pc.xy * INV_SIZE.xz);
    let id = quad | (gid.z << 20u) | (t << 22u);
    if (!all(ib == ia)) { list[atomicAdd(&args[0], 3u) / 3u] = id | (1u << 23u); }
    if (!(all(ic == ia) || all(ic == ib))) { list[atomicAdd(&args[0], 3u) / 3u] = id | (2u << 23u); }
  }
}
`;
export const causticWgsl = (sim, o) => renderHead(sim, o) + /* wgsl */ `
@group(0) @binding(0) var<uniform> U: Scene;
@group(0) @binding(1) var<storage, read> photons: array<vec4f>;
@group(0) @binding(2) var<storage, read> list: array<u32>;
struct VOut { @builtin(position) pos: vec4f, @location(0) @interpolate(flat) e: vec3f, @location(1) w: f32 };
const TEXEL = ${fl((sim.size[0] / o.caustic[0]) * (sim.size[2] / o.caustic[1]))};       // area of a texel of the map
fn aimOf(c: vec2u) -> vec2f {
  let g = vec2f(c) / vec2f(PN - 1);
  return -MARGIN * SIZE.xz + g * SIZE.xz * (1.0 + 2.0 * MARGIN);
}
` + TRIS(o) + /* wgsl */ `
// Corner k of a triangle, in the image of its node number which.
fn corner(quad: u32, sub: u32, t: u32, k: u32, which: u32) -> VOut {
  let c = corners(quad, sub, t);
  let ca = c[0]; let cb = c[1]; let cc = c[2];
  let pa = node(ca); let pb = node(cb); let pc = node(cc);
  var out: VOut;
  out.pos = vec4f(2.0, 2.0, 2.0, 1.0); out.e = vec3f(0.0); out.w = 0.0;
  if (pa.w < 0.0 || pb.w < 0.0 || pc.w < 0.0) { return out; }
  // The image of the tank each node landed in, and the one this copy draws.
  let ia = floor(pa.xy * INV_SIZE.xz); let ib = floor(pb.xy * INV_SIZE.xz); let ic = floor(pc.xy * INV_SIZE.xz);
  let image = select(select(ic, ib, which == 1u), ia, which == 0u);
  let area = 0.5 * abs((pb.x - pa.x) * (pc.y - pa.y) - (pb.y - pa.y) * (pc.x - pa.x));
  let cell = 2.0 * SIZE.xz * (1.0 + 2.0 * MARGIN) / vec2f(PN - 1);
  let area0 = 0.5 * cell.x * cell.y;
  let aim = (aimOf(ca) + aimOf(cb) + aimOf(cc)) / 3.0;
  let L = U.lamp - vec3f(aim.x, 0.0, aim.y);
  let r2 = dot(L, L);
  let e0 = 0.25 * U.lampI * max(L.y, 0.0) / (r2 * sqrt(r2));
  let ratio = area0 / max(area, TEXEL);
  let len = (pa.z + pb.z + pc.z) / 3.0;
  let glen = 2.0 * (fract(pa.w) + fract(pb.w) + fract(pc.w)) / 3.0;
  out.e = e0 * ratio * exp(-SIGMA * len - SIGMA_G * glen);
  let me = select(select(pc, pb, k == 1u), pa, k == 0u);
  out.w = floor(me.w) / 1023.0;
  // Folded back into the tank: an odd image is a mirror image.
  let r = me.xy * INV_SIZE.xz - image;
  let uv = select(r, 1.0 - r, fract(0.5 * image) != vec2f(0.0));
  out.pos = vec4f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
  return out;
}
// Every triangle of lamp point inst, in the image of its first node.
@vertex
fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) inst: u32) -> VOut {
  let k = vi % 6u;
  return corner(vi / 6u, inst, k / 3u, k % 3u, 0u);
}
// The listed copies in the other images.
@vertex
fn vsFold(@builtin(vertex_index) vi: u32) -> VOut {
  let id = list[vi / 3u];
  return corner(id & 0xfffffu, (id >> 20u) & 3u, (id >> 22u) & 1u, vi % 3u, id >> 23u);
}
@fragment
fn fs(v: VOut) -> @location(0) vec4f { return vec4f(v.e * v.w, 1.0); }
`;

// ---- blur of the floor irradiance ---------------------------------------------
// The Gaussian around each lamp point (see the light rays), as it falls on the
// floor. D.xy is the step between taps in texture coordinates: half the
// Gaussian's width.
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

// ---- the room ------------------------------------------------------------------
// What stands around the table: a bright room with pale walls and ceiling and
// no visible lights. This is a description of the scene, like the colour of
// the ball. Every ray that leaves the tank sees it, mirrored or not, and the
// light it sheds on the table and on the ball is the integral of the same
// function. panels: standing lights, each { L: radiance, az: centre azimuth,
// hw: half width, e0, e1: elevation range (radians), panes: [across, up] }.
const ROOM = {
  horizon: [1.45, 1.50, 1.56], zenith: [1.70, 1.75, 1.82],
  panels: [],
};
// A cone around each light that holds all of it: its axis and the cosine of its
// half angle.
const dirOf = (az, el) => [Math.cos(el) * Math.cos(az), Math.sin(el), Math.cos(el) * Math.sin(az)];
const coneOf = (dir, corners) => Math.min(...corners.map((c) => { const l = Math.hypot(...c); return (c[0] * dir[0] + c[1] * dir[1] + c[2] * dir[2]) / l; })) - 1e-3;
for (const P of ROOM.panels) {
  P.dir = dirOf(P.az, (P.e0 + P.e1) / 2);
  P.cos = coneOf(P.dir, [[-1, P.e0], [1, P.e0], [-1, P.e1], [1, P.e1], [0, P.e0], [0, P.e1]].map(([a, e]) => dirOf(P.az + a * P.hw, e)));
}
// The table: tiles of 6 cm with 2.2 mm of grout between them.
const TILE = { size: 0.06, grout: 0.0011, colour: [0.30, 0.37, 0.44], groutColour: 0.10 };

const smooth = (a, b, x) => { const t = Math.min(Math.max((x - a) / (b - a), 0), 1); return t * t * (3 - 2 * t); };
// Radiance of the room in the direction d (d[1] >= 0). The same as env() in
// the scene shader.
const roomRadiance = (d) => {
  const k = Math.sqrt(Math.min(Math.max(d[1], 0), 1));
  const c = ROOM.horizon.map((h, i) => h + (ROOM.zenith[i] - h) * k);
  const az = Math.atan2(d[2], d[0]), el = Math.asin(Math.min(Math.max(d[1], -1), 1));
  for (const P of ROOM.panels) {
    if (d[0] * P.dir[0] + d[1] * P.dir[1] + d[2] * P.dir[2] < P.cos) continue;
    let a = az - P.az; a -= 2 * Math.PI * Math.round(a / (2 * Math.PI));
    const u = (a + P.hw) / (2 * P.hw), v = (el - P.e0) / (P.e1 - P.e0);
    if (u < 0 || u > 1 || v < 0 || v > 1) continue;
    const fr = (x) => Math.abs(x - Math.floor(x) - 0.5);
    const bars = 1 - smooth(0.46, 0.5, Math.max(fr(u * P.panes[0]), fr(v * P.panes[1])));
    const edge = smooth(0, 0.02, Math.min(u, 1 - u, v, 1 - v));
    P.L.forEach((l, i) => { c[i] += l * bars * edge; });
  }
  return c;
};
// The room's light on matte surfaces, by integrating roomRadiance:
//   amb: irradiance / pi on the table.
//   far: radiance of the table far from the lamp, which is also what the room
//        looks like below the horizon.
//   A, B: irradiance / pi on a surface with the normal n is A + B n, the first
//        two orders of the expansion in spherical harmonics, with the table as
//        the lower half of the surroundings.
let roomLightCache = null;
const roomLight = () => {
  if (roomLightCache) return roomLightCache;
  const N = 96, M = 192, dO = (1 / N) * (2 * Math.PI / M);
  const E = [0, 0, 0], S0 = [0, 0, 0], S1 = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  for (let i = 0; i < N; i++) {
    const mu = (i + 0.5) / N, st = Math.sqrt(1 - mu * mu);
    for (let j = 0; j < M; j++) {
      const ph = (j + 0.5) / M * 2 * Math.PI, d = [st * Math.cos(ph), mu, st * Math.sin(ph)];
      const L = roomRadiance(d);
      for (let c = 0; c < 3; c++) {
        E[c] += L[c] * mu * dO; S0[c] += L[c] * dO;
        for (let k = 0; k < 3; k++) S1[k][c] += L[c] * d[k] * dO;
      }
    }
  }
  const fill = 1 - (1 - 2 * TILE.grout / TILE.size) ** 2;   // share of the table that is grout
  const tone = 0.925;                                       // mean of the tiles' tone, see floorAlbedo
  const mean = TILE.colour.map((t) => fill * TILE.groutColour + (1 - fill) * t * tone);
  const amb = E.map((e) => e / Math.PI);
  const far = mean.map((m, c) => m * amb[c]);
  for (let c = 0; c < 3; c++) { S0[c] += far[c] * 2 * Math.PI; S1[1][c] -= far[c] * Math.PI; }
  roomLightCache = { amb, far, mean, fill, A: S0.map((s) => s / (4 * Math.PI)), B: S1.map((v) => v.map((s) => s / (2 * Math.PI))) };
  return roomLightCache;
};

// ---- the view ---------------------------------------------------------------
// What the display shows for the radiance c at pixel fc: the tone curve, the
// display's encoding (IEC 61966-2-1) and half a level of noise against bands.
const DISPLAY = /* wgsl */ `
fn aces(x: vec3f) -> vec3f {
  return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), vec3f(0.0), vec3f(1.0));
}
fn display(c: vec3f, fc: vec2f) -> vec4f {
  let t = aces(c);
  let m = select(1.055 * pow(t, vec3f(1.0 / 2.4)) - 0.055, 12.92 * t, t <= vec3f(0.0031308));
  let n = fract(sin(dot(fc, vec2f(12.9898, 78.233))) * 43758.5453) - 0.5;
  return vec4f(m + n / 255.0, 1.0);
}
`;
// direct: the pass writes what the display shows, for a frame drawn at the
// size of the screen, which then needs no image in between.
export const sceneWgsl = (sim, o, direct = false) => {
  const R = roomLight(), v3 = (a) => `vec3f(${a.map(fl).join(', ')})`;
  return renderHead(sim, o) + /* wgsl */ `
@group(0) @binding(0) var<uniform> U: Scene;
@group(0) @binding(1) var volTex: texture_3d<f32>;
@group(0) @binding(2) var coarseTex: texture_3d<f32>;
@group(0) @binding(3) var lin: sampler;
@group(0) @binding(4) var<storage, read> bodies: array<Body, 2>;
@group(0) @binding(5) var causticTex: texture_2d<f32>;
@group(0) @binding(6) var ballTex: texture_2d<f32>;
const MAX_EVENTS = ${o.maxEvents};
${BALL_CHART}
const LAMP_TINT = vec3f(1.0, 0.93, 0.84);
const BALL_COL = array<vec3f, 2>(vec3f(0.95, 0.20, 0.08), vec3f(0.08, 0.35, 0.9));
const PANE_T = ${fl((() => { const r = ((o.glassIndex - 1) / (o.glassIndex + 1)) ** 2; return (1 - r) / (1 + r); })())};   // a pane in air at normal incidence
// The room's light on matte surfaces (see roomLight).
const AMB = ${v3(R.amb)};
const TABLE_FAR = ${v3(R.far)};
const TABLE_MEAN = ${v3(R.mean)};
const AMB_A = ${v3(R.A)};
const AMB_B = mat3x3f(${v3(R.B[0])}, ${v3(R.B[1])}, ${v3(R.B[2])});
` + MARCH + /* wgsl */ `
@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(f32(i32(i & 1u) * 4 - 1), f32(i32(i >> 1u) * 4 - 1), 0.0, 1.0);
}

fn hash2(p: vec2f) -> f32 { return fract(sin(dot(p, vec2f(127.1, 311.7))) * 43758.5453); }
// The tiles. w is the width of a pixel on the table: the pattern is averaged
// over it.
fn floorAlbedo(xz: vec2f, w: f32) -> vec3f {
  let T = ${fl(TILE.size)};
  let q = xz / T; let id = floor(q); let f = fract(q);
  let e = min(min(f.x, 1.0 - f.x), min(f.y, 1.0 - f.y)) * T;
  let ww = max(w, 2e-4);
  var k = smoothstep(${fl(TILE.grout)} - ww, ${fl(TILE.grout)} + ww, e);
  k = mix(k, ${fl(1 - R.fill)}, clamp(ww / (0.2 * T), 0.0, 1.0));
  let fade = clamp(ww / (0.5 * T), 0.0, 1.0);
  let tone = mix(0.90 + 0.10 * hash2(id) - 0.05 * (abs(id.x + id.y) % 2.0), 0.925, fade);
  return mix(vec3f(${fl(TILE.groutColour)}), ${v3(TILE.colour)} * tone, k);
}
// A light panel standing in the room: centre azimuth, half width, and
// elevation range in radians. Dark bars split it into panes.
fn panel(az: f32, el: f32, c: f32, hw: f32, e0: f32, e1: f32, panes: vec2f) -> f32 {
  var a = az - c;
  a -= 6.2831853 * round(a / 6.2831853);
  let u = (a + hw) / (2.0 * hw); let v = (el - e0) / (e1 - e0);
  if (u < 0.0 || u > 1.0 || v < 0.0 || v > 1.0) { return 0.0; }
  let f = abs(fract(vec2f(u, v) * panes) - 0.5);
  let bars = 1.0 - smoothstep(0.46, 0.5, max(f.x, f.y));
  let edge = smoothstep(0.0, 0.02, min(min(u, 1.0 - u), min(v, 1.0 - v)));
  return bars * edge;
}
// Radiance of the room in the direction d. Below the horizon it is the table
// far from the lamp.
fn env(d: vec3f) -> vec3f {
  if (d.y < 0.0) { return TABLE_FAR; }
  var c = mix(${v3(ROOM.horizon)}, ${v3(ROOM.zenith)}, sqrt(min(d.y, 1.0)));
${ROOM.panels.map((P) => `  if (dot(d, ${v3(P.dir)}) > ${fl(P.cos)}) { c += ${v3(P.L)} * panel(atan2(d.z, d.x), asin(min(d.y, 1.0)), ${fl(P.az)}, ${fl(P.hw)}, ${fl(P.e0)}, ${fl(P.e1)}, vec2f(${fl(P.panes[0])}, ${fl(P.panes[1])})); }`).join('\n')}
  return c;
}
// The lamp is a sphere of the radius LAMP_R that shines equally in all
// directions. U.lampI is its intensity over pi, so that a matte surface of
// albedo 1 facing it at the distance r has the radiance U.lampI / r^2, and
// the lamp's own radiance is U.lampI / LAMP_R^2.
fn lampRad() -> vec3f { return LAMP_TINT * (U.lampI / (LAMP_R * LAMP_R)); }
// Share of a ray's footprint that the lamp fills. The footprint is a cone of
// the angular radius c around d: half a pixel for a direct view, more after a
// reflection off a curved surface.
fn lampCover(o: vec3f, d: vec3f, c: f32) -> f32 {
  let L = U.lamp - o;
  if (dot(d, L) <= 0.0) { return 0.0; }
  let l = length(L);
  let a = LAMP_R / l;
  let ang = length(cross(d, L)) / l;
  let m = min(a, c);
  return (m * m / (c * c)) * clamp((a + c - ang) / (2.0 * m), 0.0, 1.0);
}
// The room with the lamp in it.
fn sky(o: vec3f, d: vec3f, c: f32) -> vec3f { return mix(env(d), lampRad(), lampCover(o, d, c)); }
// The light of the lamp on the table beside the tank, along straight lines.
// Light that the water has bent is not on such a line: under a lamp above
// the tank a still surface sends all of it to the floor and to total
// reflection at the walls, so the table is dark as far as the water's shadow
// reaches.
//
// The lamp is a disc of directions. Seen from the table it is taken as a
// Gaussian of the same second moments (sigma = LAMP_R / 2), and ncdf is its
// distribution across a straight edge.
fn ncdf(x: f32) -> f32 {
  let z = x * 0.70710678; let z2 = z * z;
  return 0.5 + 0.5 * sign(z) * sqrt(1.0 - exp(-z2 * (1.2732395 + 0.147 * z2) / (1.0 + 0.147 * z2)));
}
fn span(lo: f32, hi: f32, c: f32, s: f32) -> f32 { return ncdf((hi - c) / s) - ncdf((lo - c) / s); }
// Share of the lamp's light that reaches the table point q along the line to
// the lamp's centre lp: all of it when the line passes the glass box, what
// the panes let through when it crosses the tank through air, and none when
// it meets water, the rim or an edge of the glass. Where the line crosses
// the inner face of a pane the share is the air fraction there, which is the
// waterline averaged over about a cell, as the lamp's size averages it. A
// body hides the part of the lamp's footprint it covers.
fn lampSeen(q: vec3f, lp: vec3f) -> vec3f {
  let L = lp - q; let dl = length(L); let d = L / dl;
  var open = 1.0;
  for (var b = 0; b < N_BODIES; b++) {
    let oc = bodies[b].pos - q; let along = dot(oc, d);
    if (along > 0.0 && along < dl) {
      let off = sqrt(max(dot(oc, oc) - along * along, 0.0));
      open *= ncdf((off - bodies[b].radius) / (0.5 * LAMP_R * along / dl));
    }
  }
  let inv = 1.0 / safe(d);
  let ta = (G_LO - q) * inv; let tb = (G_HI - q) * inv;
  let tmn = min(ta, tb); let tmx = max(ta, tb);
  let tN = max(tmn.x, max(tmn.y, tmn.z)); let tF = min(tmx.x, min(tmx.y, tmx.z));
  if (tN > tF || tF < 0.0 || tN > dl) { return vec3f(open); }
  var axis = 0;
  if (tmn.y >= tmn.x && tmn.y >= tmn.z) { axis = 1; } else if (tmn.z >= tmn.x) { axis = 2; }
  if (axis == 1) { return vec3f(0.0); }
  // Across the pane into the tank.
  let n = -sign(d[axis]) * axisVec(axis);
  let R1 = fresnel(-dot(d, n), 1.0 / N_G);
  let W = crossIn(q + d * tN, refract(d, n, 1.0 / N_G), n);
  if (W.end != 1) { return vec3f(0.0); }
  var w = open * (1.0 - R1) * W.w / (1.0 - R1 * W.R) * (1.0 - clamp(fieldAt(W.p - n * (0.5 * DX)), 0.0, 1.0));
  var glen = W.len;
  if (W.water) { return w * exp(-SIGMA_G * glen); }
  // Through the tank, to the lamp, the open top or the pane opposite.
  let ex = boxExit(W.p, W.d);
  let toLamp = length(lp - W.p);
  var water = false;
  let th = march(W.p, W.d, min(ex.x, toLamp), &water);
  if (th >= 0.0 || water) { return vec3f(0.0); }
  if (toLamp > ex.x && i32(ex.y) != 1) {
    let a = i32(ex.y);
    let n2 = -sign(W.d[a]) * axisVec(a);
    let cosi = -dot(W.d, n2);
    w *= 1.0 - paneMirror(W.d, n2, false).x;
    glen += WALL / sqrt(1.0 - (1.0 - cosi * cosi) / (N_G * N_G));
  }
  return w * exp(-SIGMA_G * glen);
}
// Irradiance of the table beside the tank from the lamp, over the lamp's
// intensity. The lamp's footprint in the plane of the rim is split into the
// part over the opening, the part on the glass and the part outside. The
// part on the glass is dark (the rim's shadow). The line to the lamp's
// centre gives the share for the part it lies in.
fn tableLight(q: vec3f) -> vec3f {
  let L = U.lamp - q; let r2 = dot(L, L); let dl = sqrt(r2);
  if (L.y <= SIZE.y) { return vec3f(0.0); }
  let d = L / dl;
  let tt = SIZE.y / d.y;
  let T = q + d * tt;
  let sg = 0.5 * LAMP_R * tt / dl;
  let sx = sg * sqrt(1.0 + d.x * d.x / (d.y * d.y)); let sz = sg * sqrt(1.0 + d.z * d.z / (d.y * d.y));
  // Distances of T from the glass, in sigmas: outside the box and inside the
  // opening. Beyond four of them the split is all or nothing.
  let sv = vec2f(sx, sz);
  let away = max(G_LO.xz - T.xz, T.xz - G_HI.xz) / sv;
  let deep = min(T.xz, SIZE.xz - T.xz) / sv;
  var wIn = 0.0; var wOut = 1.0;
  if (min(deep.x, deep.y) > 4.0) { wIn = 1.0; wOut = 0.0; }
  else if (max(away.x, away.y) < 4.0) {
    wIn = span(0.0, SIZE.x, T.x, sx) * span(0.0, SIZE.z, T.z, sz);
    wOut = 1.0 - span(G_LO.x, G_HI.x, T.x, sx) * span(G_LO.z, G_HI.z, T.z, sz);
  }
  let inOpening = all(T.xz > vec2f(0.0)) && all(T.xz < SIZE.xz);
  let onGlass = !inOpening && all(T.xz > G_LO.xz) && all(T.xz < G_HI.xz);
  var a = vec3f(1.0); var b = vec3f(PANE_T);
  if (inOpening) { if (wIn > 1e-3) { b = lampSeen(q, U.lamp); } }
  else if (!onGlass) { if (wOut > 1e-3) { a = lampSeen(q, U.lamp); } }
  return (L.y / (r2 * dl)) * (wOut * a + wIn * b);
}
// What a ray sees once it is outside the tank: the lamp, the table, the room.
// The glass box is convex, so a ray that has left it does not meet it again.
fn outside(p: vec3f, d: vec3f, dist: f32) -> vec3f {
  var c: vec3f;
  if (d.y < -1e-5) {
    let t = -p.y / d.y;
    let q = p + d * t;
    let w = (dist + t) * U.pixAngle / max(-d.y, 0.05);
    let e = U.lampI * tableLight(q);
    c = floorAlbedo(q.xz, w) * (LAMP_TINT * e + AMB);
  } else {
    c = env(d);
  }
  return mix(c, lampRad(), lampCover(p, d, 0.5 * U.pixAngle));
}
// The table under a pane, seen through the glass: the tiles carry on there. Its
// light is taken from the floor of the tank beside it.
fn underPane(q: vec3f, d: vec3f, dist: f32) -> vec3f {
  let w = dist * U.pixAngle / max(-d.y, 0.05);
  let texel = 1.5 / vec2f(textureDimensions(causticTex));
  let e = textureSampleLevel(causticTex, lin, clamp(q.xz * INV_SIZE.xz, texel, 1.0 - texel), 0.0).rgb;
  return floorAlbedo(q.xz, w) * (LAMP_TINT * e + AMB);
}
// The ball: a matte body under a smooth clear coat. The coat mirrors the room
// by Fresnel's law for its index against the medium around it, so the gloss
// all but disappears under water. dist: length of the path from the eye. The
// lamp's light is read from the ball's map: what the light rays brought to
// this point of the ball, through the water surface and the glass, and let
// into the coat.
fn shadeBall(q: vec3f, d: vec3f, bi: i32, wet: bool, dist: f32) -> vec3f {
  let B = bodies[bi];
  let n = normalize(q - B.pos);
  let eta = select(1.0, N_W, wet) / N_COAT;
  let cosv = max(-dot(n, d), 0.0);
  let F = fresnel(cosv, eta);
  let X = chartOf(n, B.pos) / CHART;
  let e = textureSampleLevel(ballTex, lin, vec2f((f32(bi) + 0.5 + X.x) / f32(N_MAPS), 0.5 + X.y), 0.0).rgb;
  let amb = max(AMB_A + AMB_B * n, vec3f(0.0));
  // The mirror image of the lamp is smaller than a pixel: the footprint of the
  // pixel on the ball turns the reflected ray by twice the angle between the
  // normals across it.
  let c = (dist / (B.radius * max(cosv, 0.1)) + 0.5) * U.pixAngle;
  return (1.0 - F) * BALL_COL[bi] * (LAMP_TINT * e + amb) + F * sky(q, reflect(d, n), c);
}

fn trace(o0: vec3f, d0: vec3f) -> vec3f {
  var col = vec3f(0.0); var tr = vec3f(1.0);
  // A ray that has left for the room, from pp along pd, carrying pw. What it
  // sees is added at the top of the loop below, the one place where the room
  // is looked at. done: the ray that was followed is that one.
  var pw: vec3f; var pp: vec3f; var pd: vec3f; var pdist = 0.0; var pend = false; var done = false;
  let inv0 = 1.0 / safe(d0);
  // The glass box.
  let ta0 = (G_LO - o0) * inv0; let tb0 = (G_HI - o0) * inv0;
  let tmn0 = min(ta0, tb0); let tmx0 = max(ta0, tb0);
  let tN0 = max(tmn0.x, max(tmn0.y, tmn0.z)); let tF0 = min(tmx0.x, min(tmx0.y, tmx0.z));
  let miss = tN0 > tF0 || tN0 < 0.0;
  if (!miss && dot(U.lamp - o0, d0) < tN0) {
    // The lamp is in front of the tank.
    let k = lampCover(o0, d0, 0.5 * U.pixAngle);
    col = k * lampRad(); tr = vec3f(1.0 - k);
  }
  var oax = 0;
  if (tmn0.y >= tmn0.x && tmn0.y >= tmn0.z) { oax = 1; } else if (tmn0.z >= tmn0.x) { oax = 2; }
  let q0 = o0 + d0 * tN0;
  // The ray is either in the tank (in water or in air) or in the glass.
  var p: vec3f; var d = d0; var water = false; var glass = false; var dist = tN0;
  if (miss) {
    pw = vec3f(1.0); pp = o0; pd = d0; pend = true; done = true;
  } else if (oax == 1 && all(q0.xz > vec2f(0.0)) && all(q0.xz < SIZE.xz)) {
    // Through the open top.
    p = clamp(q0, vec3f(1e-4), SIZE - 1e-4);
    water = fieldAt(p + d0 * STEP) > 0.5;
  } else {
    // Into the glass: a side, or the rim from above. The mirror image in the
    // outer face is exact. The inner face, when the ray crosses the pane
    // straight to it, sends its image back along the same direction.
    let n = -sign(d0[oax]) * axisVec(oax);
    let R1 = fresnel(-dot(d0, n), 1.0 / N_G);
    let dg = refract(d0, n, 1.0 / N_G);
    var W: Walk;
    W.end = -1;
    if (oax != 1) { W = crossIn(q0, dg, n); }
    var back = vec3f(R1);
    pp = q0; pd = reflect(d0, n); pdist = tN0; pend = true;
    if (W.end == 1) {
      let a = exp(-SIGMA_G * W.len);
      back += (1.0 - R1) * (1.0 - R1) * W.R * a * a;
      p = W.p; d = W.d; water = W.water; dist += W.len;
      pw = tr * back;
      tr *= (1.0 - R1) * W.w * a;
    } else {
      pw = tr * back;
      tr *= 1.0 - R1;
      p = q0 - n * 1e-5; d = dg; glass = true;
    }
  }
  var events = 0; var faces = 0;
  for (var it = 0; ; it++) {
    if (pend) { col += pw * outside(pp, pd, pdist); pend = false; }
    if (done || it >= MAX_EVENTS + GLASS_EVENTS) { break; }
    if (glass) {
      // One face of the glass. At an outer face the reflected ray is followed
      // when it carries more than FOLLOW of the light, and what the other one
      // sees in the room is added. At a face of the tank the ray that carries
      // more is followed.
      faces++;
      if (faces > GLASS_EVENTS) { return col; }
      let inv = 1.0 / safe(d);
      let tx = (select(G_LO, G_HI, d > vec3f(0.0)) - p) * inv;
      var ao = 0; var tO = tx.x;
      if (tx.y < tO) { tO = tx.y; ao = 1; }
      if (tx.z < tO) { tO = tx.z; ao = 2; }
      tO = max(tO, 0.0);
      let ta = -p * inv; let tb = (SIZE - p) * inv;
      let tmn = min(ta, tb); let tmx = max(ta, tb);
      let tN = max(tmn.x, max(tmn.y, tmn.z)); let tF = min(tmx.x, min(tmx.y, tmx.z));
      if (tN <= tF && tN > 0.0 && tN < tO) {
        // A face of the tank.
        var ai = 0;
        if (tmn.y >= tmn.x && tmn.y >= tmn.z) { ai = 1; } else if (tmn.z >= tmn.x) { ai = 2; }
        let q = p + d * tN;
        tr *= exp(-SIGMA_G * tN); dist += tN;
        let n = -sign(d[ai]) * axisVec(ai);
        let qi = clamp(q, vec3f(1e-4), SIZE - 1e-4);
        let wet = fieldAt(qi - n * (0.5 * DX)) > 0.5;
        let eta = N_G / select(1.0, N_W, wet);
        let R = fresnel(-dot(d, n), eta);
        if (R <= 0.5) { tr *= 1.0 - R; p = qi; d = refract(d, n, eta); water = wet; glass = false; }
        else { tr *= R; d = reflect(d, n); p = q + n * 1e-5; }
      } else {
        let q = p + d * tO;
        tr *= exp(-SIGMA_G * tO); dist += tO;
        if (ao == 1 && d.y < 0.0) { return col + tr * underPane(q, d, dist); }
        let n = -sign(d[ao]) * axisVec(ao);
        let R = fresnel(-dot(d, n), N_G);
        if (R < 1.0) { pw = tr * (1.0 - R); pp = q; pd = refract(d, n, N_G); pdist = dist; pend = true; }
        if (R <= FOLLOW) { done = true; continue; }
        tr *= R; d = reflect(d, n); p = q + n * 1e-5;
        if (R >= 1.0 && ao != 1) {
          // Mirrored whole by the outer face of a pane. The face of the tank
          // mirrors it whole too wherever it is dry, because the angle is the
          // same, so the ray runs along the pane between the two. Each pair of
          // reflections moves it by the same step, and only the faces of the
          // tank need looking at: h is where it meets them.
          let cn = dot(d, n);
          let half = WALL / cn;
          let along = (d - n * cn) * (2.0 * half);
          let across = abs(n) > vec3f(0.5);
          let Rw = fresnel(cn, N_G / N_W);
          var h = q + d * half;
          var k = 0; var leaves = false;
          if (Rw >= 1.0) {
            // Mirrored whole by water too: the number of reflections up to
            // the end of the face follows from the step.
            if (all(((h > vec3f(0.0)) & (h < SIZE)) | across)) {
              let to = select((select(vec3f(0.0), SIZE, along > vec3f(0.0)) - h) / safe(along), vec3f(1e9), across);
              k = i32(ceil(min(to.x, min(to.y, to.z))));
              h += along * f32(k);
            }
          } else {
            for (; k < GUIDE_HITS; k++) {
              if (!all(((h > vec3f(0.0)) & (h < SIZE)) | across)) { break; }
              if (fieldAt(clamp(h, vec3f(1e-4), SIZE - 1e-4) + n * (0.5 * DX)) > 0.5) {
                if (Rw <= 0.5) { leaves = true; break; }
                tr *= Rw;
              }
              h += along;
            }
            if (k == GUIDE_HITS) { return col; }
          }
          if (leaves) {
            // Into the water.
            let s = (2.0 * f32(k) + 1.0) * half;
            tr *= exp(-SIGMA_G * s) * (1.0 - Rw); dist += s;
            p = clamp(h, vec3f(1e-4), SIZE - 1e-4); d = refract(d, -n, N_G / N_W); water = true; glass = false;
          } else if (k > 0) {
            // Past the end of the pane: face by face again, from the last
            // reflection off the tank's face.
            let s = (2.0 * f32(k) - 1.0) * half;
            tr *= exp(-SIGMA_G * s); dist += s;
            p = h - along - n * 1e-5; d -= 2.0 * cn * n;
          }
        }
      }
      continue;
    }
    events++;
    if (events > MAX_EVENTS) { break; }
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
        col += tr * R * sky(q, reflect(d, n), 0.5 * U.pixAngle);
        tr *= 1.0 - R; d = rd; water = true;
      } else if (R > FOLLOW) {
        // Water to air, mostly or wholly reflected: what gets out sees the room.
        if (R < 1.0) { col += tr * (1.0 - R) * sky(q, rd, 0.5 * U.pixAngle); }
        tr *= R; d = reflect(d, n);
      } else {
        tr *= 1.0 - R; d = rd; water = false;
      }
      p = q;
      continue;
    }
    if (water) { tr *= exp(-SIGMA * tMax); }
    dist += tMax;
    let q = p + d * tMax;
    if (ball >= 0) { return col + tr * shadeBall(q, d, ball, water, dist); }
    let a = i32(ex.y);
    if (a == 1) {
      if (d.y < 0.0) {
        let w = dist * U.pixAngle / max(-d.y, 0.05);
        let texel = 1.5 / vec2f(textureDimensions(causticTex));
        let e = textureSampleLevel(causticTex, lin, clamp(q.xz * INV_SIZE.xz, texel, 1.0 - texel), 0.0).rgb;
        return col + tr * floorAlbedo(q.xz, w) * (LAMP_TINT * e + AMB);
      }
      pw = tr; pp = q; pd = d; pdist = dist; pend = true; done = true;
      continue;
    }
    // A pane, from inside.
    let n = -sign(d[a]) * axisVec(a);
    let eta = select(1.0, N_W, water) / N_G;
    tr *= 1.0 - fresnel(-dot(d, n), eta);
    let dg = refract(d, n, eta);
    let W = crossOut(q, dg, n);
    if (W.end < 0) { p = q - n * 1e-5; d = dg; glass = true; continue; }
    if (W.lw > 0.0) { pw = tr * W.lw * exp(-SIGMA_G * W.llen); pp = W.lp; pd = W.ld; pdist = dist + W.llen; pend = true; }
    tr *= W.w * exp(-SIGMA_G * W.len);
    dist += W.len;
    if (W.end == 2) { pw = tr; pp = W.p; pd = W.d; pdist = dist; pend = true; done = true; continue; }
    p = W.p; d = W.d; water = W.water;
  }
  if (done) { return col; }
  // Out of events, which happens to rays caught between the surface and a
  // wall. They get the mean radiance of the lit floor.
  let Lc = U.lamp - vec3f(0.5 * SIZE.x, 0.0, 0.5 * SIZE.z); let rc = dot(Lc, Lc);
  return col + tr * TABLE_MEAN * (LAMP_TINT * (U.lampI * Lc.y / (rc * sqrt(rc))) + AMB);
}

@fragment
fn fs(@builtin(position) fc: vec4f) -> @location(0) vec4f {
  let uv = fc.xy / U.res * 2.0 - 1.0;
  let d = normalize(U.fwd + U.right * (uv.x * U.tanX) - U.up * (uv.y * U.tanY));
  let c = trace(U.camPos, d) * U.exposure;
  return ${direct ? 'display(c, fc.xy)' : 'vec4f(c, 1.0)'};
}
` + (direct ? DISPLAY : '');
};

// ---- tone mapping to the screen ---------------------------------------------
export const POST_WGSL = /* wgsl */ `
@group(0) @binding(0) var hdr: texture_2d<f32>;
@group(0) @binding(1) var lin: sampler;
@group(0) @binding(2) var<uniform> R: vec4f;   // size of the output in pixels
@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(f32(i32(i & 1u) * 4 - 1), f32(i32(i >> 1u) * 4 - 1), 0.0, 1.0);
}
@fragment
fn fs(@builtin(position) fc: vec4f) -> @location(0) vec4f {
  return display(textureSampleLevel(hdr, lin, fc.xy / R.xy, 0.0).rgb, fc.xy);
}
` + DISPLAY;

// ---- a cut through the solver's fields ---------------------------------------
// One plane of cells, drawn over the picture: the cells along the camera ray's
// meeting with the plane, each in one colour, so the grid is what is seen.
//   mode 1: speed, from the mean of a cell's opposite faces
//   mode 2: pressure less the weight of the still water above the cell
//   mode 3: the component of the vorticity normal to the plane, at the cell's
//           lower edge, which is where the faces' differences lie
//   mode 4: how the pressure solve treats the cell
// Open air is held at atmospheric pressure and is not drawn. Colours are the
// display's own values; nothing here is lit. The scale of modes 1 to 3 is
// measured from the cut's own cells (sliceScaleWgsl).
export const SLICE_STOPS = { low: [0.23, 0.30, 0.75], mid: [0.87, 0.87, 0.87], high: [0.71, 0.02, 0.15] };
export const SLICE_KINDS = { water: [0.17, 0.42, 0.69], mixed: [0.22, 0.70, 0.67], air: [0.93, 0.54, 0.21], ball: [0.62, 0.66, 0.72] };
// Viridis as a polynomial (coefficients for red, green, blue from the constant up).
export const VIRIDIS = [
  [0.2777273272234177, 0.005407344544966578, 0.3340998053353061],
  [0.1050930431085774, 1.404613529898575, 1.384590162594685],
  [-0.3308618287255563, 0.214847559468213, 0.09509516302823659],
  [-4.634230498983486, -5.799100973351585, -19.33244095627987],
  [6.228269936347081, 14.17993336680509, 56.69055260068105],
  [4.776384997670288, -13.74514537774601, -65.35303263337234],
  [-5.435455855934631, 4.645852612178535, 26.3124352495832],
];
// The lowest value of the scale's histogram for each mode (m/s, Pa, 1/s), and
// its bins per factor of two.
export const SLICE_FLOOR = [0, 1e-3, 1, 1e-2];
export const SLICE_BINS = 64, SLICE_PER_OCTAVE = 4;
const sliceHead = (sim) => {
  const g = sim.grid, o = sim.opts, [lx, ly, lz] = sim.size, v3 = (a) => `vec3f(${a.map(fl).join(', ')})`;
  return /* wgsl */ `
const SIZE = ${v3([lx, ly, lz])};
const DX = ${fl(g.dx)};
const IDIMS = vec3i(${g.nx}, ${g.ny}, ${g.nz});
const HX = ${g.nx / 2};
const HALF = ${(g.nx * g.ny * g.nz) / 2};
const DEPTH = ${fl(o.depth)};
const RHO = ${fl(o.rhoW)};
const GRAVITY = ${fl(o.g)};
const TO_PA = ${fl(g.dx * 120)};   // the solver's unknown is pressure times (1/120 s) / dx
struct View {
  camPos: vec3f, mode: f32,
  right: vec3f, tanX: f32,
  up: vec3f, tanY: f32,
  fwd: vec3f, axis: f32,
  res: vec2f, plane: f32, range: f32,   // range: the value at the end of the scale, in the mode's unit
};
@group(0) @binding(0) var<uniform> U: View;
@group(0) @binding(1) var<storage, read> phi: array<f32>;
@group(0) @binding(2) var<storage, read> velX: array<f32>;
@group(0) @binding(3) var<storage, read> velY: array<f32>;
@group(0) @binding(4) var<storage, read> velZ: array<f32>;
@group(0) @binding(5) var<storage, read> p: array<f32>;
@group(0) @binding(6) var<storage, read> kind: array<u32>;
fn inside(c: vec3i) -> bool { return all(c >= vec3i(0)) && all(c < IDIMS); }
fn idx(c: vec3i) -> i32 { return c.x + ${g.nx} * (c.y + ${g.ny} * c.z); }
fn sidx(c: vec3i) -> i32 { return ((c.x + c.y + c.z) & 1) * HALF + (c.x >> 1u) + HX * (c.y + ${g.ny} * c.z); }
fn unit(d: i32) -> vec3i { var e = vec3i(0); e[d] = 1; return e; }
fn kindOf(c: vec3i) -> u32 { return (kind[(c.x >> 3u) + ${g.nx / 8} * (c.y + ${g.ny} * c.z)] >> (4u * u32(c.x & 7))) & 3u; }
// The velocity through the lower face of cell c along d. Beyond the grid:
// other.
fn face(d: i32, c: vec3i, other: f32) -> f32 {
  if (!inside(c)) { return other; }
  let i = idx(c);
  if (d == 0) { return velX[i]; }
  if (d == 1) { return velY[i]; }
  return velZ[i];
}
// What modes 1 to 3 show in cell c, in m/s, Pa and 1/s, for a plane normal
// to the axis a.
fn value(c: vec3i, mode: i32, a: i32) -> f32 {
  if (mode == 1) {
    var u = vec3f(0.0);
    for (var k = 0; k < 3; k++) { u[k] = 0.5 * (face(k, c, 0.0) + face(k, c + unit(k), 0.0)); }
    return length(u);
  }
  if (mode == 2) {
    let y = (f32(c.y) + 0.5) * DX;
    return p[sidx(c)] * TO_PA - RHO * GRAVITY * max(DEPTH - y, 0.0);
  }
  // At a wall the velocity along it does not change across it.
  let b = (a + 1) % 3; let e = (a + 2) % 3;
  let ue = face(e, c, 0.0); let ub = face(b, c, 0.0);
  return ((ue - face(e, c - unit(b), ue)) - (ub - face(b, c - unit(e), ub))) / DX;
}
`;
};
// The scale of a cut: how many of its cells of water hold each size of the
// value shown, in bins of a quarter of a factor of two from SLICE_FLOOR up.
// The page ends the scale where 98 in 100 of them lie below.
export const sliceScaleWgsl = (sim) => sliceHead(sim) + /* wgsl */ `
@group(0) @binding(7) var<storage, read_write> hist: array<atomic<u32>, ${SLICE_BINS}>;
const FLOOR = array<f32, 4>(${SLICE_FLOOR.map(fl).join(', ')});
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let a = i32(U.axis); let b = (a + 1) % 3; let e = (a + 2) % 3; let mode = i32(U.mode);
  var c = vec3i(0);
  c[b] = i32(gid.x); c[e] = i32(gid.y);
  c[a] = clamp(i32(floor(U.plane / DX)), 0, IDIMS[a] - 1);
  if (!inside(c) || mode < 1 || mode > 3) { return; }
  let kd = kindOf(c);
  if (kd == 0u || kd == 3u || phi[idx(c)] < 0.5) { return; }
  let v = abs(value(c, mode, a)) / FLOOR[mode];
  let bin = clamp(i32(floor(${fl(SLICE_PER_OCTAVE)} * log2(max(v, 1.0)))), 0, ${SLICE_BINS - 1});
  atomicAdd(&hist[bin], 1u);
}
`;
export const sliceWgsl = (sim) => {
  const v3 = (a) => `vec3f(${a.map(fl).join(', ')})`;
  return sliceHead(sim) + /* wgsl */ `
fn viridis(t: f32) -> vec3f {
  return ${VIRIDIS.slice(0, -1).map((c) => `${v3(c)} + t * (`).join('')}${v3(VIRIDIS.at(-1))}${')'.repeat(VIRIDIS.length - 1)};
}
// t from -1 to 1.
fn twoSided(t: f32) -> vec3f {
  let s = clamp(t, -1.0, 1.0);
  return mix(${v3(SLICE_STOPS.mid)}, select(${v3(SLICE_STOPS.low)}, ${v3(SLICE_STOPS.high)}, s > 0.0), abs(s));
}
@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(f32(i32(i & 1u) * 4 - 1), f32(i32(i >> 1u) * 4 - 1), 0.0, 1.0);
}
@fragment
fn fs(@builtin(position) fc: vec4f) -> @location(0) vec4f {
  let uv = fc.xy / U.res * 2.0 - 1.0;
  let d = normalize(U.fwd + U.right * (uv.x * U.tanX) - U.up * (uv.y * U.tanY));
  let a = i32(U.axis); let b = (a + 1) % 3; let e = (a + 2) % 3;
  if (abs(d[a]) < 1e-5) { discard; }
  let t = (U.plane - U.camPos[a]) / d[a];
  if (!(t > 0.0)) { discard; }
  let x = U.camPos + t * d;
  // The width of a pixel on the plane, in metres.
  let px = t * 2.0 * U.tanY / U.res.y;
  let edge = min(min(x[b], SIZE[b] - x[b]), min(x[e], SIZE[e] - x[e]));
  if (edge < -px) { discard; }
  // The outline of the plane.
  if (edge < px) { return vec4f(1.0, 1.0, 1.0, 0.55); }
  var c = vec3i(floor(x / DX));
  c[a] = clamp(i32(floor(U.plane / DX)), 0, IDIMS[a] - 1);
  c = clamp(c, vec3i(0), IDIMS - 1);
  let kd = kindOf(c);
  let mode = i32(U.mode);
  var col = ${v3(SLICE_KINDS.ball)};
  if (kd == 0u) { discard; }
  if (kd != 3u) {
    if (mode == 4) {
      col = select(select(${v3(SLICE_KINDS.air)}, ${v3(SLICE_KINDS.mixed)}, phi[idx(c)] >= 0.5), ${v3(SLICE_KINDS.water)}, kd == 1u);
    } else {
      let v = value(c, mode, a) / U.range;
      if (mode == 1) { col = viridis(clamp(v, 0.0, 1.0)); } else { col = twoSided(v); }
    }
  }
  // The lines of the grid, where a cell is wide enough on the screen to show them.
  let q = vec2f(x[b], x[e]) / DX; let r = min(fract(q), 1.0 - fract(q));
  let cell = DX / px;
  let line = (1.0 - smoothstep(0.5, 1.5, min(r.x, r.y) * cell)) * smoothstep(7.0, 14.0, cell);
  return vec4f(col * (1.0 - 0.22 * line), 0.94);
}
`;
};
