// GPU time of whole steps at --HZ steps per second (default 60): still
// water, then through a 3 s drag with the sub-steps the solver chooses.
// usage: node tools/fprobe.mjs tools/f-step.js [--Q=high] [--HZ=120]
const { Fluid, QUALITY_GRIDS, device, run, print, flags } = ctx;
const HZ = +(flags.HZ || 60);
const sim = new Fluid(device, { ...QUALITY_GRIDS[flags.Q || 'high'], nBodies: 1, maxRadius: 0.065, autoThinc: true, dt: 1 / HZ });
const [LX, , LZ] = sim.size;
sim.setBody(0, { pos: [LX / 2, 0.30, LZ / 2], radius: 0.065, density: 500 }); sim.setControl(0, {});
await run(sim, HZ, 4);
const time = async (n) => {   // n steps in one submit
  const enc = device.createCommandEncoder(); sim.step(enc, n); device.queue.submit([enc.finish()]);
  const t0 = performance.now(); await device.queue.onSubmittedWorkDone(); return performance.now() - t0;
};
await time(20);
const still = []; for (let k = 0; k < 8; k++) still.push((await time(40)) / 40);
let t = 0; const drag = [];
for (let f = 0; f < 3 * HZ; f += 4) {
  t += 4 / HZ;
  sim.setControl(0, { target: [LX / 2 + 0.4 * Math.sin(4.4 * t), 0.30 + 0.2 * Math.sin(6.2 * t), LZ / 2 + 0.13 * Math.sin(8.8 * t)], grab: 1 });
  drag.push((await time(4)) / 4);
}
const med = (a) => a.slice().sort((x, y) => x - y)[a.length >> 1], min = (a) => Math.min(...a);
print(flags.Q || 'high', `1/${HZ} s`, 'still: min', min(still).toFixed(2), 'median', med(still).toFixed(2), ' drag: min', min(drag).toFixed(2), 'median', med(drag).toFixed(2), 'max', Math.max(...drag).toFixed(2), 'ms per step');
