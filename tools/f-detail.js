// Where the velocity field has content that a grid of twice the spacing
// would lose, during the fast hand drag of f-long.js at steps of 1/120 s.
// For each cell of water the error of reading a face velocity from its two
// neighbours two cells apart, |u - (u- + u+) / 2|, the largest over the
// three components and the three directions. The cells are binned by their
// distance in cells (steps along the axes) from the nearest cell that holds
// a mixture or lies in the ball.
//   node tools/fprobe.mjs tools/f-detail.js --Q=high [--T=3 --SPEED=2]
const { Fluid, QUALITY_GRIDS, device, run, print, flags } = ctx;
const DT = 120, T = +(flags.T || 3), SPEED = +(flags.SPEED || 2);
const sim = new Fluid(device, { ...QUALITY_GRIDS[flags.Q || 'high'], lx: 1.2, depth: 0.36, autoThinc: true, nBodies: 1, maxRadius: 0.065, dt: 1 / DT });
const [LX, , LZ] = sim.size, g = sim.grid, n = g.nx * g.ny * g.nz;
sim.setBody(0, { pos: [LX / 2, 0.5, LZ / 2], radius: 0.065, density: 500 }); sim.setControl(0, {});
await run(sim, DT, 2);
const dims = [g.nx, g.ny, g.nz], str = [1, g.nx, g.nx * g.ny];
const BINS = [[0, 1], [2, 3], [4, 7], [8, 15], [16, 1e9]];
const report = async (t) => {
  const phi = await sim.read(sim.phiBuf), b = await sim.read(sim.bodyBuf);
  const vel = [await sim.read(sim.vel[0]), await sim.read(sim.vel[1]), await sim.read(sim.vel[2])];
  // Distance from the interface and the ball, breadth first.
  const dist = new Int32Array(n).fill(-1), queue = new Int32Array(n);
  let head = 0, tail = 0;
  for (let k = 0; k < g.nz; k++) for (let j = 0; j < g.ny; j++) for (let i = 0; i < g.nx; i++) {
    const c = i + g.nx * (j + g.ny * k), f = phi[c];
    const r = Math.hypot((i + 0.5) * g.dx - b[0], (j + 0.5) * g.dx - b[1], (k + 0.5) * g.dx - b[2]);
    if ((f > 0.05 && f < 0.95) || r < b[3] + g.dx) { dist[c] = 0; queue[tail++] = c; }
  }
  const sources = tail;
  while (head < tail) {
    const c = queue[head++], q = [c % g.nx, Math.floor(c / g.nx) % g.ny, Math.floor(c / str[2])];
    for (let d = 0; d < 3; d++) for (const s of [-1, 1]) {
      if (q[d] + s < 0 || q[d] + s >= dims[d]) continue;
      const m = c + s * str[d];
      if (dist[m] < 0) { dist[m] = dist[c] + 1; queue[tail++] = m; }
    }
  }
  // curl[a]: the circulation around the cell edge along axis a at the cell's
  // lower corner, over dx (a velocity difference, m/s).
  const curl = (c, a) => {
    const b = (a + 1) % 3, d = (a + 2) % 3;
    return (vel[d][c] - vel[d][c - str[b]]) - (vel[b][c] - vel[b][c - str[d]]);
  };
  const bins = BINS.map(() => ({ cells: 0, all: 0, sum: 0, speed: 0, errs: [], curl: 0, curls: [] }));
  let water = 0;
  for (let k = 2; k < g.nz - 2; k++) for (let j = 2; j < g.ny - 2; j++) for (let i = 2; i < g.nx - 2; i++) {
    const c = i + g.nx * (j + g.ny * k), bin = bins[BINS.findIndex((v) => dist[c] <= v[1])];
    bin.all++;
    if (!(phi[c] >= 0.95) || dist[c] === 0) continue;
    water++;
    let e = 0, ok = true;
    for (let d = 0; d < 3 && ok; d++) if (!(phi[c - str[d]] >= 0.95 && phi[c + str[d]] >= 0.95)) ok = false;
    if (!ok) continue;
    for (let a = 0; a < 3; a++) for (let d = 0; d < 3; d++) e = Math.max(e, Math.abs(vel[a][c] - 0.5 * (vel[a][c - str[d]] + vel[a][c + str[d]])));
    // The edges at the lower corner have all four cells around them in the
    // water when the three lower neighbours and their neighbours are.
    let w = 0, wet = true;
    for (let a = 0; a < 3 && wet; a++) { const b = (a + 1) % 3, d = (a + 2) % 3; if (!(phi[c - str[b] - str[d]] >= 0.95)) wet = false; }
    if (wet) for (let a = 0; a < 3; a++) w = Math.max(w, Math.abs(curl(c, a)));
    bin.curl += w * w; bin.curls.push(w);
    bin.cells++; bin.sum += e * e; bin.errs.push(e);
    bin.speed += vel[0][c] ** 2 + vel[1][c] ** 2 + vel[2][c] ** 2;
  }
  const total = bins.reduce((a, v) => a + v.sum, 0);
  print(`t ${t.toFixed(2)} s: ${sources} cells of mixture or ball, ${water} cells of water, ball at ${Math.hypot(b[4], b[5], b[6]).toFixed(2)} m/s`);
  BINS.forEach(([lo, hi], m) => {
    const v = bins[m]; if (!v.cells) return;
    v.errs.sort((x, y) => x - y); v.curls.sort((x, y) => x - y);
    print(`     circulation around a cell edge over dx: rms ${(1000 * Math.sqrt(v.curl / v.cells)).toFixed(1)} mm/s, 99 in 100 below ${(1000 * v.curls[Math.floor(0.99 * (v.curls.length - 1))]).toFixed(1)}, largest ${(1000 * v.curls[v.curls.length - 1]).toFixed(1)}`);
    print(`  ${String(lo).padStart(2)} to ${hi > 99 ? 'more' : String(hi).padStart(2)} cells away: ${String(v.all).padStart(6)} cells in all, ${String(v.cells).padStart(6)} of water; error of a 2x grid rms ${(1000 * Math.sqrt(v.sum / v.cells)).toFixed(1)} mm/s, 99 in 100 below ${(1000 * v.errs[Math.floor(0.99 * (v.errs.length - 1))]).toFixed(1)}, largest ${(1000 * v.errs[v.errs.length - 1]).toFixed(1)}; rms speed ${(1000 * Math.sqrt(v.speed / v.cells)).toFixed(0)} mm/s; ${(100 * v.sum / total).toFixed(1)}% of the squared error`);
  });
};
let t = 0, next = 1;
while (t < T) {
  sim.setControl(0, { target: [LX / 2 + 0.4 * Math.sin(SPEED * 4.4 * t), 0.30 + 0.2 * Math.sin(SPEED * 6.2 * t), LZ / 2 + 0.13 * Math.sin(SPEED * 8.8 * t)], grab: 1 });
  await run(sim, 1, 2); t += 1 / DT;
  if (t >= next - 1e-9) { await report(t); next += 1; }
}
sim.setControl(0, {});
while (t < T + 2) { await run(sim, 1, 2); t += 1 / DT; if (t >= next - 1e-9) { await report(t); next += 1; } }
