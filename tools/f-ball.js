// A ball thrown down into the water. Prints the ball state and cross-sections.
const { Fluid, device, run, stats, brief, slice, print, flags } = ctx;
const R = +(flags.R || 0.055), dens = +(flags.DENS || 450);
const sim = new Fluid(device, { ...(flags.Q ? ctx.QUALITY_GRIDS[flags.Q] : {}), nBodies: 1, maxRadius: R, cycles: +(flags.CYCLES || 2), ...(flags.CG ? { cgIters: +flags.CG } : {}), ...(flags.BOT ? { bottomCells: +flags.BOT } : {}), ...(flags.SM ? { pre: +flags.SM, post: +flags.SM } : {}), ...(flags.PRE ? { pre: +flags.PRE } : {}), ...(flags.POST ? { post: +flags.POST } : {}), ...(flags.DT ? { dt: 1 / +flags.DT } : {}), ...(flags.THINC ? { thinc: +flags.THINC } : {}), clampPhi: flags.NOCLAMP ? false : true, });
const g = sim.grid, [LX, LY, LZ] = sim.size;
sim.setBody(0, { pos: [LX / 2, +(flags.Y0 || 0.40), LZ / 2], radius: R, density: dens, vel: [0, -(+(flags.V0 || 0)), 0] });
sim.setControl(0, {});
const every = +(flags.EVERY || 4), pic = +(flags.PIC || 0);
const hw = Math.round(+(flags.HW || 20));
for (let s = 0; s <= +(flags.STEPS || 120); s += every) {
  const b = await sim.read(sim.bodyBuf);
  const st = await stats(sim);
  print('t', (s * sim.opts.dt).toFixed(3), 'y', b[1].toFixed(4), 'vy', b[5].toFixed(3), 'Fy', b[9].toFixed(2), 'wet', b[11].toFixed(2), 'vmaxW', st.vmaxW, 'div', st.div, 'vol', st.vol, 'over', st.over);
  if (pic && s % pic === 0) print(await slice(sim, Math.floor(b[2] / g.dx), (g.nx >> 1) - hw, (g.nx >> 1) + hw, [b[0], b[1], b[2], R]));
  await run(sim, every);
}
