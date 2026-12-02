// Moving the state from one grid to another: water volume, the speeds the
// change itself creates, and a sloshing wave and a dragged ball carried
// across changes of grid.
const { Fluid, QUALITY_GRIDS, device, run, stats, print, flags } = ctx;
const make = async (q, still) => Fluid.create(device, { ...QUALITY_GRIDS[q], nBodies: flags.BALL ? 1 : 0, maxRadius: 0.065, autoThinc: true }, still);
const litres = (sim, st) => st.vol.toFixed(4);
const move = async (from, q) => {
  const to = await make(q, false);
  await to.prepareAdopt(from);
  const enc = device.createCommandEncoder(); to.adopt(enc, from); device.queue.submit([enc.finish()]);
  return to;
};
const path = (flags.PATH || 'low,medium,high,ultra,high,medium,low').split(',');
const amp = +(flags.AMP || 0);
let sim = await make(path[0], true);
const g0 = sim.grid, L = sim.size[0], h = sim.opts.depth;
if (amp) sim.reset((x, y, z, f) => Math.min(1, Math.max(0, (h + amp * Math.cos(Math.PI * x / L) - (y - 0.5 * g0.dx)) / g0.dx)));
if (flags.BALL) { sim.setBody(0, { pos: [L / 2, 0.46, sim.size[2] / 2], radius: 0.065, density: 500 }); sim.setControl(0, {}); }
// Height of the water at the left wall minus the right wall, in metres.
const tilt = async (s) => {
  const g = s.grid, phi = await s.read(s.phiBuf);
  let a = 0, b = 0;
  for (let k = 0; k < g.nz; k++) for (let j = 0; j < g.ny; j++) { a += phi[g.nx * (j + g.ny * k)]; b += phi[g.nx - 1 + g.nx * (j + g.ny * k)]; }
  return (a - b) / g.nz * g.dx;
};
const per = +(flags.STEPS || 120);
let t = 0, zeros = [], last = null;
const advance = async (n) => {
  for (let s = 0; s < n; s++) {
    if (flags.BALL) {
      const tt = t;
      sim.setControl(0, { target: [L / 2 + 0.4 * Math.sin(3.3 * tt), 0.30 + 0.2 * Math.sin(4.65 * tt), sim.size[2] / 2 + 0.13 * Math.sin(6.6 * tt)], grab: 1 });
    }
    await run(sim, 1, 1); t += sim.opts.dt;
    if (amp) { const v = await tilt(sim); if (last !== null && last < 0 && v >= 0) zeros.push(t - sim.opts.dt * v / (v - last)); last = v; }
  }
};
await advance(per);
let st = await stats(sim);
print(path[0], 'water', litres(sim, st), 'l  vmaxW', st.vmaxW, 'div', st.div);
for (const q of path.slice(1)) {
  sim = await move(sim, q);
  const s0 = await stats(sim);
  await advance(1); const s1 = await stats(sim);
  await advance(per - 1); const s2 = await stats(sim);
  const b = flags.BALL ? ' ball ' + Array.from((await sim.read(sim.bodyBuf)).slice(0, 3)).map((v) => v.toFixed(3)).join(',') : '';
  print('->', q, 'water', litres(sim, s0), 'l  vmaxW at once', s0.vmaxW, 'after 1 step', s1.vmaxW, `after ${per}`, s2.vmaxW, 'div', s1.div, s2.div, 'water', litres(sim, s2), 'over', s2.over, 'nan', s2.nan, b);
}
if (amp) {
  const T = zeros.slice(1).map((z, i) => (z - zeros[i]).toFixed(4));
  const k = Math.PI / L, Ta = 2 * Math.PI / Math.sqrt(9.81 * k * Math.tanh(k * h));
  print('sloshing period, analytic', Ta.toFixed(4), 'measured', T.join(' '));
}
