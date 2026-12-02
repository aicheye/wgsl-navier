// Time of a step while the ball is dragged through the water (--Q=grid).
const { Fluid, QUALITY_GRIDS, device, run, print, flags } = ctx;
const q = flags.Q || 'high';
const sim = new Fluid(device, { ...QUALITY_GRIDS[q], nBodies: 1, maxRadius: 0.065 });
const [LX, , LZ] = sim.size;
sim.setBody(0, { pos: [LX / 2, 0.46, LZ / 2], radius: 0.065, density: 500 }); sim.setControl(0, {});
const time = async (n) => { const t0 = performance.now(); const enc = device.createCommandEncoder(); sim.step(enc, n); device.queue.submit([enc.finish()]); await device.queue.onSubmittedWorkDone(); return performance.now() - t0; };
const out = [];
let t = 0;
for (let f = 0; f < 360; f++) {
  t += 1 / 60;
  sim.setControl(0, { target: [LX / 2 + 0.4 * Math.sin(4.4 * t), 0.30 + 0.2 * Math.sin(6.2 * t), LZ / 2 + 0.13 * Math.sin(8.8 * t)], grab: 1 });
  await run(sim, 2, 2);
  if (f % 60 === 59) { await time(2); out.push(`${t.toFixed(0)} s: ${(((await time(22)) - (await time(2))) / 20).toFixed(2)}`); }
}
print(q, 'ms per step after dragging for', out.join(', '));
