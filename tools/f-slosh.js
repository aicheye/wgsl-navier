// A sloshing mode (--MODE, default the first): period against the linear
// dispersion relation, and how much amplitude each half period keeps.
const { Fluid, device, run, stats, brief, print, flags } = ctx;
const amp = +(flags.AMP || 0.01), mode = +(flags.MODE || 1);
const sim = new Fluid(device, { nBodies: 0, cycles: +(flags.CYCLES || 2), ...(flags.Q ? ctx.QUALITY_GRIDS[flags.Q] : {}), ...(flags.DT ? { dt: 1 / +flags.DT, autoThinc: true } : {}) });
const g = sim.grid, L = sim.size[0], h = sim.opts.depth;
sim.reset((x, y, z, f) => Math.min(1, Math.max(0, (h + amp * Math.cos(mode * Math.PI * x / L) - (y - 0.5 * g.dx)) / g.dx)));
const k = mode * Math.PI / L, T = 2 * Math.PI / Math.sqrt(9.81 * k * Math.tanh(k * h));
const col = (phi, i) => { let s = 0; for (let kk = 0; kk < g.nz; kk++) for (let j = 0; j < g.ny; j++) s += phi[i + g.nx * (j + g.ny * kk)]; return s * g.dx / g.nz - h; };
const series = [];
const N = Math.round(+(flags.PERIODS || 3.2) * T / sim.opts.dt), every = +(flags.EVERY || 2);
for (let s = 0; s <= N; s += every) {
  const phi = await sim.read(sim.phiBuf);
  // amplitude of the cos(pi x / L) mode
  let a = 0; for (let i = 0; i < g.nx; i++) a += col(phi, i) * Math.cos(mode * Math.PI * (i + 0.5) / g.nx); a *= 2 / g.nx;
  series.push(a);
  await run(sim, every);
}
// zero crossings
const zc = [];
for (let i = 1; i < series.length; i++) if ((series[i - 1] > 0) !== (series[i] > 0)) zc.push((i - 1 + series[i - 1] / (series[i - 1] - series[i])) * every * sim.opts.dt);
const per = []; for (let i = 2; i < zc.length; i++) per.push(zc[i] - zc[i - 2]);
const peaks = []; for (let i = 1; i < series.length - 1; i++) if (Math.abs(series[i]) > Math.abs(series[i - 1]) && Math.abs(series[i]) >= Math.abs(series[i + 1])) peaks.push(+(Math.abs(series[i]) / amp).toFixed(3));
print('analytic period', +T.toFixed(4), 'measured', per.map((v) => +v.toFixed(4)).join(' '));
print('peak amplitude / initial:', peaks.join(' '));
print(brief(await stats(sim)));
