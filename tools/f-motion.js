// Time of a step while the ball is dragged through the water, with the
// number of transport sub-steps the solver chose. --Q=grid --DT=steps per
// second --FIXED=1 for two sub-steps always --STILL=1 to leave the ball alone.
const { Fluid, QUALITY_GRIDS, device, run, print, flags } = ctx;
const q = flags.Q || 'high';
const sim = new Fluid(device, { ...QUALITY_GRIDS[q], nBodies: 1, maxRadius: 0.065, autoThinc: !flags.FIXED, ...(flags.CYCLES ? { cycles: +flags.CYCLES } : {}), ...(flags.NOCLAMP ? { clampPhi: false } : {}), ...(flags.CFL ? { cfl: +flags.CFL } : {}), ...(flags.MAXT ? { maxThinc: +flags.MAXT } : {}), ...(flags.GAIN !== undefined ? { volGain: +flags.GAIN } : {}), dt: 1 / +(flags.DT || 120) });
const per = Math.round(1 / 60 / sim.opts.dt);
const [LX, , LZ] = sim.size;
sim.setBody(0, { pos: [LX / 2, 0.46, LZ / 2], radius: 0.065, density: 500 }); sim.setControl(0, {});
const time = async (n) => { const t0 = performance.now(); const enc = device.createCommandEncoder(); sim.step(enc, n); device.queue.submit([enc.finish()]); await device.queue.onSubmittedWorkDone(); return performance.now() - t0; };
const out = [];
let t = 0;
for (let f = 0; f < 360; f++) {
  t += 1 / 60;
  if (!flags.STILL) sim.setControl(0, { target: [LX / 2 + 0.4 * Math.sin(4.4 * t), 0.30 + 0.2 * Math.sin(6.2 * t), LZ / 2 + 0.13 * Math.sin(8.8 * t)], grab: 1 });
  await run(sim, per, 2);
  if (f % 60 === 59) { await time(2); const subs = (await sim.read(sim.subBuf))[1]; out.push(`${t.toFixed(0)} s: ${(((await time(22)) - (await time(2))) / 20).toFixed(2)} (${subs})`); }
}
const st = await ctx.stats(sim);
print(q, 'dt 1/' + Math.round(1 / sim.opts.dt), 'ms per step (sub-steps) after', out.join(', '), '| water', st.vol.toFixed(4), 'l, nan', st.nan);
