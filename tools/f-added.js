// Added mass of a submerged sphere, as returned by the coupled pressure solve.
// Potential flow gives (2/3) pi rho R^3 in unbounded water.
const { Fluid, QUALITY_GRIDS, device, run, print, flags } = ctx;
for (const q of (flags.Q || 'low,medium,high').split(',')) {
  const R = +(flags.R || 0.065);
  const sim = new Fluid(device, { ...QUALITY_GRIDS[q], nBodies: 1, maxRadius: R, depth: 0.54 });
  const [LX, , LZ] = sim.size;
  sim.setBody(0, { pos: [LX / 2, 0.27, LZ / 2], radius: R, density: 998 });
  sim.setControl(0, {});
  await run(sim, 60);
  const b = await sim.read(sim.bodyBuf);
  const exact = (2 / 3) * Math.PI * 998 * R ** 3;
  print(q, `R = ${(R / sim.grid.dx).toFixed(1)} cells`, 'added mass', b[11].toFixed(4), 'kg, potential flow', exact.toFixed(4), 'ratio', (b[11] / exact).toFixed(3), 'y', b[1].toFixed(4), 'vy', b[5].toFixed(4));
}
