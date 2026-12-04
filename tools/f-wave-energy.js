// Energy of a standing wave (--MODE, default 8; --AMP in metres, default 0.01).
// Without viscosity the energy above that of the flat surface stays what it
// was at the start. Prints, per period, the mean over the period of that
// energy (potential + kinetic) as a share of its starting value, and the
// kinetic part.
//   potential: per column of cells, g h^2 / 2 with h the column's water depth
//   kinetic:   per face, the mean water mass of its two cells times u^2 / 2
//   node tools/fprobe.mjs tools/f-wave-energy.js --MODE=8 --PERIODS=12
const { Fluid, device, run, print, flags } = ctx;
const amp = +(flags.AMP || 0.01), mode = +(flags.MODE || 8);
const sim = new Fluid(device, { nBodies: 0, ...(flags.Q ? ctx.QUALITY_GRIDS[flags.Q] : {}), ...(flags.DT ? { dt: 1 / +flags.DT, autoThinc: true } : {}), ...(flags.OPTS ? JSON.parse(flags.OPTS) : {}) });
const g = sim.grid, { nx, ny, nz, dx } = g, L = sim.size[0], h = sim.opts.depth, G = sim.opts.g;
sim.reset((x, y) => Math.min(1, Math.max(0, (h + amp * Math.cos(mode * Math.PI * x / L) - (y - 0.5 * dx)) / dx)));
const k = mode * Math.PI / L, T = 2 * Math.PI / Math.sqrt(G * k * Math.tanh(k * h));
const str = [1, nx, nx * ny];
const energy = async () => {
  const phi = await sim.read(sim.phiBuf), v = await Promise.all(sim.vel.map((b) => sim.read(b)));
  let pe = 0, ke = 0;
  for (let kk = 0; kk < nz; kk++) for (let i = 0; i < nx; i++) {
    let s = 0;
    for (let j = 0; j < ny; j++) s += phi[i + nx * (j + ny * kk)];
    pe += 0.5 * G * (s * dx) ** 2 * dx * dx;
  }
  for (let kk = 0; kk < nz; kk++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    const c = i + nx * (j + ny * kk), q = [i, j, kk];
    for (let d = 0; d < 3; d++) if (q[d] > 0) ke += 0.25 * (phi[c] + phi[c - str[d]]) * v[d][c] ** 2 * dx ** 3;
  }
  return [pe, ke];
};
const flat = 0.5 * G * h * h * L * sim.size[2];
const per = Math.max(1, Math.round(T / 16 / sim.opts.dt)), periods = +(flags.PERIODS || 12);
const [pe0] = await energy(), e0 = pe0 - flat;
print(`mode ${mode}, amplitude ${amp} m, period ${T.toFixed(4)} s, grid ${nx}x${ny}x${nz}, dt 1/${Math.round(1 / sim.opts.dt)} s, ${Math.round(L / mode * 2 / dx)} cells per wavelength`);
const out = [];
for (let p = 0; p < periods; p++) {
  let se = 0, sk = 0;
  for (let n = 0; n < 16; n++) { await run(sim, per, per); const [pe, ke] = await energy(); se += (pe - flat + ke) / e0 / 16; sk += ke / e0 / 16; }
  out.push(`${se.toFixed(3)}(${sk.toFixed(3)})`);
}
print('energy(kinetic) per period: ' + out.join(' '));
