// Dam break: a column of water at rest against the wall x = 0 collapses on a
// dry floor. The tank is --L long; the column is --A long and --H tall and
// spans the width. Prints, at 1/--RATE s intervals (default 240):
//   front: position of the water's leading edge on the floor, from the
//          lowest row of cells (the 0.5 level of the fraction, averaged
//          across the width)
//   top:   water depth in the column of cells at the wall x = 0
//   h@x:   water depth at each position of --XH (comma separated, metres)
//   p@y:   gauge pressure in Pa on the wall x = L at each height of --YP,
//          at the centre of the width, from the centres of the cells at the wall
//   pe, ke (with --ENERGY=1): potential and kinetic energy of the water over
//          its potential energy at the start. Without viscosity their sum
//          stays 1 until water meets water or a wall at speed.
//   node tools/fprobe.mjs tools/f-dambreak.js --L=1.61 --A=0.6 --H=0.3 --NX=320 --NY=128 --NZ=32 --DT=480 --T=1.6
const { Fluid, device, run, print, flags } = ctx;
const L = +(flags.L || 1.61), A = +(flags.A || 0.6), H = +(flags.H || 0.3), G = +(flags.G || 9.81), RHO = +(flags.RHO || 998);
const nx = +(flags.NX || 320), ny = +(flags.NY || 128), nz = +(flags.NZ || 32);
const list = (s) => (s ? String(s).split(',').map(Number) : []);
const XH = list(flags.XH), YP = list(flags.YP);
const sim = new Fluid(device, {
  nx, ny, nz, lx: L, depth: 0, g: G, rhoW: RHO, dt: 1 / +(flags.DT || 480), nBodies: 0, autoThinc: true,
  ...(flags.CYCLES ? { cycles: +flags.CYCLES } : {}), ...(flags.OPTS ? JSON.parse(flags.OPTS) : {}),
});
const g = sim.grid, dx = g.dx, [LX, LY, LZ] = sim.size;
// A cell the column's edge crosses holds the part of it that the column covers.
const cover = (edge, centre) => Math.min(1, Math.max(0, (edge - (centre - 0.5 * dx)) / dx));
sim.reset((x, y) => cover(A, x) * cover(H, y));
const dt = sim.opts.dt, per = Math.max(1, Math.round((1 / +(flags.RATE || 240)) / dt)), T = +(flags.T || 1.6);
// The solver's unknown is pressure times (1/120 s) / dx.
const PA = dx * 120;
const kc = Math.floor(nz / 2);
print(`grid ${nx}x${ny}x${nz} dx ${(dx * 1000).toFixed(3)} mm, tank ${LX.toFixed(3)}x${LY.toFixed(3)}x${LZ.toFixed(3)} m, column ${A}x${H} m, dt 1/${Math.round(1 / dt)} s`);
print(`COLUMNS t[s] front[m] top[m]${XH.map((x) => ` h@${x}`).join('')}${YP.map((y) => ` p@${y}`).join('')}${flags.ENERGY ? ' pe ke' : ''}`);
const depthAt = (phi, x) => {
  // Depth averaged across the width, interpolated between cell columns.
  const col = (i) => { let s = 0; for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) s += phi[i + nx * (j + ny * k)]; return s * dx / nz; };
  const q = Math.min(nx - 1, Math.max(0, x / dx - 0.5)), i0 = Math.min(nx - 2, Math.floor(q));
  return col(i0) + (col(i0 + 1) - col(i0)) * (q - i0);
};
// Energy of the water in units of G dx^4 times the density. Potential: the
// height of the water in each cell. Kinetic: on each face, the water in the half
// of each of its two cells next to it, taken to lie against the neighbour
// that holds more water along the face's axis.
const energy = (phi, v) => {
  let pe = 0, ke = 0;
  const dims = [nx, ny, nz], str = [1, nx, nx * ny];
  const at = (c, d, q) => (q < 0 || q >= dims[d] ? 0 : phi[c]);
  // Water fraction of the half of cell c towards +d (plus) or -d.
  const half = (c, d, q, plus) => {
    const f = Math.min(1, Math.max(0, phi[c]));
    const lo = q > 0 ? phi[c - str[d]] : 2 * f - (q < dims[d] - 1 ? phi[c + str[d]] : f), hi = q < dims[d] - 1 ? phi[c + str[d]] : 2 * f - (q > 0 ? phi[c - str[d]] : f);
    if (hi === lo) return f;
    return (hi > lo) === plus ? Math.min(1, 2 * f) : Math.max(0, 2 * f - 1);
  };
  for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    const c = i + nx * (j + ny * k), f = phi[c], q = [i, j, k];
    // The water of a cell lies against the neighbour below or above that
    // holds more (the floor counts as below), so a film has the height of
    // half its thickness.
    if (f > 0) {
      const fc = Math.min(1, f), up = j < ny - 1 ? phi[c + nx] : 0, down = j > 0 ? phi[c - nx] : 2 * fc - up;
      pe += f * (j + (down >= up ? 0.5 * fc : 1 - 0.5 * fc)) * dx * G;
    }
    for (let d = 0; d < 3; d++) {
      if (q[d] === 0) continue;
      const m = 0.5 * (half(c, d, q[d], false) + half(c - str[d], d, q[d] - 1, true));
      if (m > 0) ke += 0.5 * m * v[d][c] ** 2;
    }
  }
  return [pe, ke];
};
let pe0 = 0;
const lines = [];
const t0 = performance.now();
let steps = 0;
for (let n = 0; n * per * dt <= T; n++) {
  const phi = await sim.read(sim.phiBuf);
  const row = (i) => { let s = 0; for (let k = 0; k < nz; k++) s += phi[i + nx * ny * k]; return s / nz; };
  let front = 0;
  for (let i = nx - 1; i >= 0; i--) {
    const f = row(i);
    if (f >= 0.5) { const fn = i < nx - 1 ? row(i + 1) : 0; front = (i + 0.5 + (f - 0.5) / Math.max(f - fn, 1e-9)) * dx; break; }
  }
  let out = `${(n * per * dt).toFixed(5)} ${Math.min(front, LX).toFixed(5)} ${depthAt(phi, 0).toFixed(5)}`;
  for (const x of XH) out += ` ${depthAt(phi, x).toFixed(5)}`;
  if (YP.length) {
    const p = await sim.read(sim.p);
    for (const y of YP) {
      const q = Math.min(ny - 1, Math.max(0, y / dx - 0.5)), j0 = Math.min(ny - 2, Math.floor(q));
      const a = p[sim.sidx(nx - 1, j0, kc)], b = p[sim.sidx(nx - 1, j0 + 1, kc)];
      out += ` ${((a + (b - a) * (q - j0)) * PA).toFixed(2)}`;
    }
  }
  if (flags.ENERGY) {
    const [pe, ke] = energy(phi, await Promise.all(sim.vel.map((v) => sim.read(v))));
    if (n === 0) pe0 = pe;
    out += ` ${(pe / pe0).toFixed(4)} ${(ke / pe0).toFixed(4)}`;
  }
  lines.push(out);
  await run(sim, per, per); steps += per;
}
const wall = (performance.now() - t0) / 1000;
print(`wall ${wall.toFixed(1)} s for ${steps} steps of ${nx * ny * nz} cells (${(1000 * wall / steps).toFixed(2)} ms a step with a read-back every ${per})`);
print('SERIES\n' + lines.join('\n'));
