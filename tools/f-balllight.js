// The lamp's light on a ball under still water, read from the ball's map,
// against the closed form for a flat surface. With the lamp straight above:
// a ray that leaves the lamp at the angle A from the vertical crosses the
// surface at a tan A, is refracted to the angle W (sin A = n sin W) and meets
// the ball where its normal is at the angle T from the vertical. The light
// in the cone up to A, 2 pi I (1 - cos A), falls on the cap up to T,
// 2 pi R^2 (1 - cos T): the irradiance is I sin A dA / (R^2 sin T dT), times
// what the surface and the coat let pass and what the water absorbs.
// usage: node tools/fprobe.mjs tools/f-balllight.js [--Q=high --Y=0.16 --H=1.1]
const { Fluid, QUALITY_GRIDS, device, run, stats, print, flags } = ctx;
const { Renderer, RENDER_PRESETS } = await import('/src/render.js');
const q = flags.Q || 'high', R = 0.065, yb = +(flags.Y || 0.16), H = +(flags.H || 1.1), I = 4.5, nW = 1.333, nC = 1.5;
const sim = new Fluid(device, { ...QUALITY_GRIDS[q], nBodies: 1, maxRadius: R });
const [LX, , LZ] = sim.size, cx = LX / 2, cz = LZ / 2;
sim.setBody(0, { pos: [cx, yb, cz], radius: R, density: 1000 }); sim.setControl(0, { target: [cx, yb, cz], grab: 1 });
await run(sim, 8, 2);
const st = await stats(sim), level = st.colMax;
const r = new Renderer(device, 'bgra8unorm', sim, { ...RENDER_PRESETS[q] }), o = r.opts;
r.resize(64, 64);
const screen = device.createTexture({ size: [64, 64], format: 'bgra8unorm', usage: GPUTextureUsage.RENDER_ATTACHMENT });
const N = o.ballMap, buf = device.createBuffer({ size: N * N * 8, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
const enc = device.createCommandEncoder();
r.draw(enc, { camPos: [cx, 0.5, 2], right: [1, 0, 0], up: [0, 1, 0], fwd: [0, 0, -1], fovY: 0.8, aspect: 1 }, { pos: [cx, H, cz], intensity: I }, screen.createView(), 64, 64);
enc.copyTextureToBuffer({ texture: r.ballTex }, { buffer: buf, bytesPerRow: N * 8 }, [N, N]);
device.queue.submit([enc.finish()]);
await buf.mapAsync(GPUMapMode.READ);
const h = new Uint16Array(buf.getMappedRange());
const half = (v) => { const e = (v >> 10) & 31, m = v & 1023, s = v >> 15 ? -1 : 1; return s * (e === 0 ? m * 2 ** -24 : e === 31 ? Infinity : (1 + m / 1024) * 2 ** (e - 15)); };
const at = (x, y) => [0, 1, 2].map((c) => half(h[4 * (Math.round(x) + N * Math.round(y)) + c]));
const a = H - level;
const fres = (ci, eta) => { const s2 = eta * eta * (1 - ci * ci); if (s2 >= 1) return 1; const ct = Math.sqrt(1 - s2); const rs = (eta * ci - ct) / (eta * ci + ct), rp = (ci - eta * ct) / (ci + eta * ct); return 0.5 * (rs * rs + rp * rp); };
// The point of the ball met by the ray that left the lamp at the angle A.
const meet = (A) => {
  const W = Math.asin(Math.sin(A) / nW), ox = a * Math.tan(A), oy = level - yb, dx = Math.sin(W), dy = -Math.cos(W);
  const b = ox * dx + oy * dy, disc = b * b - (ox * ox + oy * oy - R * R);
  if (disc < 0) return null;
  const t = -b - Math.sqrt(disc), px = ox + dx * t, py = oy + dy * t;
  return { T: Math.atan2(px, py), len: t, cosIn: -(dx * px + dy * py) / R };
};
const exact = (T) => {
  // The ray that meets the ball at T, by bisection, and dT/dA by a difference.
  let lo = 0, hi = 0.3;
  for (let k = 0; k < 60; k++) { const mid = (lo + hi) / 2, m = meet(mid); if (!m || m.T > T) hi = mid; else lo = mid; }
  const A = (lo + hi) / 2, m = meet(A), e = 1e-5, A0 = Math.max(A - e, 0), dTdA = (meet(A + e).T - meet(A0).T) / (A + e - A0);
  const geo = T < 1e-5 ? 1 / (R * R * dTdA * dTdA) : Math.sin(A) / (R * R * Math.sin(T) * dTdA);
  const pass = (1 - fres(Math.cos(A), 1 / nW)) * (1 - fres(m.cosIn, nW / nC));
  return o.absorption.map((s) => I * geo * pass * Math.exp(-s * m.len));
};
print(q, 'water level', level.toFixed(4), 'ball centre', yb, 'lamp', H);
// The map is centred on the direction to the lamp, here straight up: the
// point at the angle T from it is at the radius 2 sin(T / 2) of the disc.
for (const deg of [0, 10, 20, 30, 40, 50, 60, 70, 80]) {
  const T = deg * Math.PI / 180, want = exact(T), rad = 2 * Math.sin(T / 2) / 4.1 * N;
  // The mean over a ring of sixteen directions around the pole.
  const got = [0, 0, 0];
  for (let k = 0; k < 16; k++) { const v = at(N / 2 + rad * Math.cos(k * Math.PI / 8), N / 2 + rad * Math.sin(k * Math.PI / 8)); for (let c = 0; c < 3; c++) got[c] += v[c] / 16; }
  print(`${String(deg).padStart(2)} deg: map ${got.map((v) => v.toFixed(3)).join(' ')}  closed form ${want.map((v) => v.toFixed(3)).join(' ')}  ratio ${got.map((v, c) => (v / want[c]).toFixed(3)).join(' ')}`);
}
