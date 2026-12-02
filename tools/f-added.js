// Added mass of a submerged sphere, from Newton's law: a known force on the
// ball in still water without gravity, and the acceleration the coupled solve
// gives it. Potential flow gives (2/3) pi rho R^3 in unbounded water.
//   converged: one step with 40 solver iterations
//   running:   steps 6 to 12 of a constant push with the default iterations
const { Fluid, QUALITY_GRIDS, device, run, print, flags } = ctx;
const R = +(flags.R || 0.065), F = 1, dens = 998;
const exact = (2 / 3) * Math.PI * 998 * R ** 3, M = dens * (4 / 3) * Math.PI * R ** 3;
for (const q of (flags.Q || 'low,medium,high').split(',')) {
  const make = (extra) => {
    const sim = new Fluid(device, { ...QUALITY_GRIDS[q], nBodies: 1, maxRadius: R, depth: 0.54, g: 0, ...extra });
    const [LX, , LZ] = sim.size;
    sim.setBody(0, { pos: [LX / 2, 0.27, LZ / 2], radius: R, density: dens });
    // A spring far out of reach: the hand force is its limit, F newtons upward.
    sim.setControl(0, { target: [LX / 2, 100, LZ / 2], grab: 1, kSpring: 1000, cSpring: 0, maxForce: F });
    return sim;
  };
  let sim = make({ cycles: 40 });
  await run(sim, 1, 1);
  let b = await sim.read(sim.bodyBuf);
  const converged = F * sim.opts.dt / b[5] - M;
  sim = make({});
  await run(sim, 6, 6); const v6 = (await sim.read(sim.bodyBuf))[5];
  await run(sim, 6, 6); const v12 = (await sim.read(sim.bodyBuf))[5];
  const running = F * 6 * sim.opts.dt / (v12 - v6) - M;
  print(q, `R = ${(R / sim.grid.dx).toFixed(1)} cells`, 'potential flow', exact.toFixed(4), 'kg; converged', converged.toFixed(4), 'ratio', (converged / exact).toFixed(3), '; running', running.toFixed(4), 'ratio', (running / exact).toFixed(3));
}
