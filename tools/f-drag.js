// Drag the ball with the mouse spring along a fast path through the water.
const { Fluid, QUALITY_GRIDS, device, run, stats, brief, print, flags } = ctx;
const R = 0.065;
const sim = new Fluid(device, { ...QUALITY_GRIDS[flags.Q || 'low'], nBodies: 1, maxRadius: R, cycles: +(flags.CYCLES || 2), ...(flags.SM ? { pre: +flags.SM, post: +flags.SM } : {}), ...(flags.PRE ? { pre: +flags.PRE } : {}), ...(flags.POST ? { post: +flags.POST } : {}), ...(flags.AUTO ? { autoThinc: true } : {}), ...(flags.DT ? { dt: 1 / +flags.DT, thinc: +(flags.THINC || 4) } : {}) });
const [LX, LY, LZ] = sim.size;
sim.setBody(0, { pos: [LX / 2, 0.46, LZ / 2], radius: R, density: 500 });
sim.setControl(0, {});
await run(sim, 60);
const speed = +(flags.SPEED || 1.5);
let t = 0;
for (let f = 0; f < +(flags.FRAMES || 360); f++) {
  t += 1 / 60;
  // figure of eight through the water, dipping and lifting
  const target = [LX / 2 + 0.4 * Math.sin(speed * 2.2 * t), 0.30 + 0.2 * Math.sin(speed * 3.1 * t), LZ / 2 + 0.13 * Math.sin(speed * 4.4 * t)];
  sim.setControl(0, { target, grab: f < 300 ? 1 : 0 });
  await run(sim, flags.DT ? Math.round(+flags.DT / 60) : 2, 2);
  if (f % 30 === 29) {
    const st = await stats(sim); const b = await sim.read(sim.bodyBuf);
    print('t', t.toFixed(2), 'ball', [b[0], b[1], b[2]].map((v) => v.toFixed(3)).join(','), 'target', target.map((v) => v.toFixed(2)).join(','), 'v', Math.hypot(b[4], b[5], b[6]).toFixed(2), 'F', Math.hypot(b[8], b[9], b[10]).toFixed(1), 'vol', st.vol.toFixed(3), 'vmaxW', st.vmaxW.toFixed(2), 'vmaxA', st.vmaxA.toFixed(2), 'div', st.div.toExponential(1), 'nan', st.nan);
  }
}
