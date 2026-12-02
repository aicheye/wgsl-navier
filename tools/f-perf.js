// GPU time per simulation step, measured over many steps.
const { Fluid, QUALITY_GRIDS, device, run, print, flags } = ctx;
for (const q of (flags.Q || 'low,medium,high,ultra').split(',')) for (const cycles of [2]) {
  const sim = new Fluid(device, { ...QUALITY_GRIDS[q], nBodies: 1, cycles: +(flags.CYCLES || 2), ...(flags.SM ? { pre: +flags.SM, post: +flags.SM } : {}), ...(flags.PRE ? { pre: +flags.PRE } : {}), ...(flags.POST ? { post: +flags.POST } : {}), ...(flags.THINC ? { thinc: +flags.THINC } : {}) });
  sim.setBody(0, { pos: [0.6, 0.3, 0.3], radius: 0.065, density: 500 }); sim.setControl(0, {});
  await run(sim, 16, 2);
  const N = 60; const t0 = performance.now();
  await run(sim, N, 2);
  const ms = (performance.now() - t0) / N;
  const g = sim.grid;
  print(q, `${g.nx}x${g.ny}x${g.nz}`, 'cycles', cycles, 'thinc', sim.opts.thinc, 'ms/step', ms.toFixed(2), 'ms/frame(2 steps)', (2 * ms).toFixed(2));
}
