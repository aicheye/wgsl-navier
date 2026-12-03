// SPHERIC benchmark test 2 (Kleefsman et al., J. Comput. Phys. 206 (2005)
// 363; https://www.spheric-sph.org/tests/test-02): a dam break in the MARIN
// tank, 3.22 m long, 1 m wide and 1 m tall, with a box of 0.161 x 0.403 x
// 0.161 m on the floor. Water 0.55 m deep fills the last 1.228 m of the tank
// over its whole width and is released at t = 0.
//
// Here x runs from the wall behind the water (x = 3.22 m minus the x of the
// test's document), y is up and z is across. The grid is 128 K x 40 K x 40 K
// cells (--K, default 2), which makes the tank 1.00625 m wide and tall; the
// box and the probes keep their distances from the centre plane.
//
// Prints, 1/--RATE s apart (default 100):
//   H1 to H4: water depth at the four probes (x = 1.732, 2.228, 2.724 and
//             0.582 m on the centre plane), as the sum of the fraction over
//             the column of cells, interpolated between columns. The names
//             are those of the columns of the experiment's spreadsheet,
//             where H4 is in the reservoir and the water reaches H1 first,
//             then H2 and H3. The figure of the test's document numbers the
//             three probes in the tank the other way round.
//   P1 to P8: gauge pressure in Pa at the eight sensors, from the layer of
//             cells that touches the box's face there, interpolated in the
//             face's two directions. P1 to P4 are on the face towards the
//             water, 21, 61, 101 and 141 mm above the floor; P5 to P8 on
//             top, the same distances behind the edge of that face.
//   node tools/fprobe.mjs tools/f-spheric2.js --K=2 --DT=480 --T=6
const { Fluid, device, run, print, flags } = ctx;
const K = +(flags.K || 2), G = 9.81, RHO = +(flags.RHO || 998);
const nx = 128 * K, ny = 40 * K, nz = 40 * K;
const BOX = [0.0805, 0.0805, 0.2015];
const sim = new Fluid(device, { nx, ny, nz, lx: 3.22, depth: 0, g: G, rhoW: RHO, dt: 1 / +(flags.DT || 480), box: BOX, autoThinc: true, ...(flags.OPTS ? JSON.parse(flags.OPTS) : {}) });
const g = sim.grid, dx = g.dx, [, , LZ] = sim.size;
// z of the test's document, measured from one side wall of a tank 1 m wide.
const zOf = (zDoc) => zDoc - 0.5 + LZ / 2;
const centre = [2.476, 0.0805, zOf(0.4965)];
const cover = (edge, c) => Math.min(1, Math.max(0, (edge - (c - 0.5 * dx)) / dx));
sim.reset((x, y) => cover(1.228, x) * cover(0.55, y));
sim.setBox(centre);
sim.setControl(0, {});
const dt = sim.opts.dt, per = Math.max(1, Math.round((1 / +(flags.RATE || 100)) / dt)), T = +(flags.T || 6);
const PA = dx * 120;
const XH = [1.732, 2.228, 2.724, 0.582];
// Sensors: position, and the axis of the face's normal (0: the face towards
// the water at x = 2.3955, 1: the top at y = 0.161).
const front = centre[0] - BOX[0], top = 2 * BOX[1];
const sensors = [
  ...[0.021, 0.061, 0.101, 0.141].map((h) => ({ at: [front, h, zOf(0.471)], n: 0 })),
  ...[0.021, 0.061, 0.101, 0.141].map((s) => ({ at: [front + s, top, zOf(0.522)], n: 1 })),
];
const cl = (v, hi) => Math.min(hi, Math.max(0, v));
const depthAt = (phi, x, z) => {
  const col = (i, k) => { let s = 0; for (let j = 0; j < ny; j++) s += phi[i + nx * (j + ny * k)]; return s * dx; };
  const qi = cl(x / dx - 0.5, nx - 1), qk = cl(z / dx - 0.5, nz - 1), i0 = Math.min(nx - 2, Math.floor(qi)), k0 = Math.min(nz - 2, Math.floor(qk));
  const a = col(i0, k0) + (col(i0 + 1, k0) - col(i0, k0)) * (qi - i0), b = col(i0, k0 + 1) + (col(i0 + 1, k0 + 1) - col(i0, k0 + 1)) * (qi - i0);
  return a + (b - a) * (qk - k0);
};
const pressureAt = (p, s) => {
  const dims = [nx, ny, nz], d = s.n, a = (d + 1) % 3, b = (d + 2) % 3;
  // The cell the sensor touches from outside the box: the face's normal
  // points to smaller x on the front and to larger y on top.
  const layer = d === 0 ? Math.ceil(s.at[0] / dx) - 1 : Math.floor(s.at[1] / dx);
  const qa = cl(s.at[a] / dx - 0.5, dims[a] - 1), qb = cl(s.at[b] / dx - 0.5, dims[b] - 1);
  const a0 = Math.min(dims[a] - 2, Math.floor(qa)), b0 = Math.min(dims[b] - 2, Math.floor(qb));
  const at = (ia, ib) => { const c = [0, 0, 0]; c[d] = layer; c[a] = ia; c[b] = ib; return p[sim.sidx(c[0], c[1], c[2])]; };
  const lo = at(a0, b0) + (at(a0 + 1, b0) - at(a0, b0)) * (qa - a0), hi = at(a0, b0 + 1) + (at(a0 + 1, b0 + 1) - at(a0, b0 + 1)) * (qa - a0);
  return (lo + (hi - lo) * (qb - b0)) * PA;
};
print(`grid ${nx}x${ny}x${nz} dx ${(dx * 1000).toFixed(3)} mm, ${nx * ny * nz} cells, dt 1/${Math.round(1 / dt)} s`);
print('COLUMNS t[s] H1 H2 H3 H4 P1 P2 P3 P4 P5 P6 P7 P8');
const lines = [];
let steps = 0;
const t0 = performance.now();
for (let n = 0; n * per * dt <= T; n++) {
  const [phi, p] = await Promise.all([sim.read(sim.phiBuf), sim.read(sim.p)]);
  lines.push(`${(n * per * dt).toFixed(5)} ${XH.map((x) => depthAt(phi, x, LZ / 2).toFixed(5)).join(' ')} ${sensors.map((s) => pressureAt(p, s).toFixed(1)).join(' ')}`);
  await run(sim, per, per); steps += per;
}
const wall = (performance.now() - t0) / 1000;
const body = await sim.read(sim.bodyBuf);
print(`wall ${wall.toFixed(1)} s for ${steps} steps (${(1000 * wall / steps).toFixed(2)} ms a step with a read-back every ${per})`);
print(`box centre at the end ${[body[0], body[1], body[2]].map((v) => v.toFixed(5)).join(' ')} (placed at ${centre.map((v) => v.toFixed(5)).join(' ')})`);
print('SERIES\n' + lines.join('\n'));
