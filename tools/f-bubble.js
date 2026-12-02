// An air bubble released at the bottom: closed air volume and height over time.
const { Fluid, device, run, stats, brief, slice, print, flags } = ctx;
const R = +(flags.R || 0.035);
const sim = new Fluid(device, { nBodies: 0, cycles: +(flags.CYCLES || 2), ...(flags.CG ? { cgIters: +flags.CG } : {}), ...(flags.BOT ? { bottomCells: +flags.BOT } : {}), ...(flags.SM ? { pre: +flags.SM, post: +flags.SM } : {}), ...(flags.PRE ? { pre: +flags.PRE } : {}), ...(flags.POST ? { post: +flags.POST } : {}), ...(flags.DT ? { dt: 1 / +flags.DT } : {}), ...(flags.Q ? ctx.QUALITY_GRIDS[flags.Q] : {}) });
const g = sim.grid, [LX, LY, LZ] = sim.size;
const cx = LX / 2, cy = +(flags.Y || 0.07), cz = LZ / 2;
sim.reset((x, y, z, f) => {
  // supersampled sphere
  let inside = 0; const q = 4;
  for (let a = 0; a < q; a++) for (let b = 0; b < q; b++) for (let c = 0; c < q; c++) {
    const X = x + ((a + 0.5) / q - 0.5) * g.dx, Y = y + ((b + 0.5) / q - 0.5) * g.dx, Z = z + ((c + 0.5) / q - 0.5) * g.dx;
    if (Math.hypot(X - cx, Y - cy, Z - cz) < R) inside++;
  }
  return f * (1 - inside / q ** 3);
});
const closed = async () => {
  const [phi, open] = await Promise.all([sim.read(sim.phiBuf), sim.read(sim.open, Uint32Array)]);
  let v = 0, my = 0;
  for (let k = 0; k < g.nz; k++) for (let j = 0; j < g.ny; j++) for (let i = 0; i < g.nx; i++) {
    const c = i + g.nx * (j + g.ny * k); if (((open[(i >> 5) + (g.nx / 32) * (j + g.ny * k)] >>> (i & 31)) & 1) || (j + 3.5) * g.dx > sim.opts.depth) continue;
    const a = 1 - phi[c]; if (a <= 0) continue; v += a; my += a * (j + 0.5);
  }
  return [+(v * g.dx ** 3 * 1e6).toFixed(2), +(v > 0 ? my / v * g.dx : 0).toFixed(4)];
};
print('bubble volume cm3 expected', +(4 / 3 * Math.PI * R ** 3 * 1e6).toFixed(2));
const every = +(flags.EVERY || 6);
for (let s = 0; s <= +(flags.STEPS || 96); s += every) {
  const [v, y] = await closed();
  const st = await stats(sim);
  print('t', (s * sim.opts.dt).toFixed(3), 'closed air cm3', v, 'height', y, 'vmaxW', st.vmaxW, 'div', st.div, 'vol', st.vol);
  if (flags.PIC && s % +flags.PIC === 0) print(await slice(sim, g.nz >> 1, (g.nx >> 1) - 16, (g.nx >> 1) + 16));
  await run(sim, every);
}
