// The flood fill and the band of solved air (floodBandWgsl) after --DRAG
// seconds of a fast drag: GPU time of each pass in ms, how many runs of 8
// cells have each radius after the x pass and after the xy pass, and the
// cells of open air the band adds to the pressure system.
//   node tools/fprobe.mjs tools/f-band.js --Q=high --DRAG=1.6
const { Fluid, QUALITY_GRIDS, device, run, print, flags } = ctx;
const q = flags.Q || 'high';
const sim = new Fluid(device, { ...QUALITY_GRIDS[q], nBodies: 1, ...(flags.DT ? { dt: 1 / +flags.DT } : {}) });
sim.setBody(0, { pos: [0.6, 0.3, 0.3], radius: 0.065, density: 500 }); sim.setControl(0, {});
await run(sim, 16, 2);
sim.opts.autoThinc = true;
const [LX, , LZ] = sim.size; let t = 0;
for (let f = 0; f < 60 * +(flags.DRAG || 1); f++) {
  t += 1 / 60;
  sim.setControl(0, { target: [LX / 2 + 0.4 * Math.sin(4.4 * t), 0.30 + 0.2 * Math.sin(6.2 * t), LZ / 2 + 0.13 * Math.sin(8.8 * t)], grab: 1 });
  await run(sim, Math.round(1 / 60 / sim.opts.dt), 2);
}
const time = async (jobs, reps) => {
  const t0 = performance.now();
  const enc = device.createCommandEncoder(); const pass = enc.beginComputePass();
  for (let r = 0; r < reps; r++) for (const j of jobs) sim.runJob(pass, j);
  pass.end(); device.queue.submit([enc.finish()]); await device.queue.onSubmittedWorkDone();
  return performance.now() - t0;
};
const sub = await sim.read(sim.subBuf);
const out = [`sub-steps ${sub[1]} cells the fastest face crosses ${sub[2].toFixed(2)}`];
const F = sim.jobs.flood[sim.phiCur];
const names = ['pack', 'init', 'x', 'z', 'y', 'x', 'z', 'radius-x', 'band-xy', 'band-z'];
for (let k = 0; k < F.length; k++) { await time([F[k]], 5); const a = await time([F[k]], 20), b = await time([F[k]], 100); out.push(`${names[k]} ${((b - a) / 80).toFixed(3)}`); }
if (sim.radius) {
  const r = await sim.read(sim.radius[0], Uint32Array), rad = await sim.read(sim.radius[1], Uint32Array), open = await sim.read(sim.open, Uint32Array), band = await sim.read(sim.band, Uint32Array);
  const hist = (a) => { const h = new Array(8).fill(0); for (const v of a) for (let b = 0; b < 4; b++) h[Math.min(7, (v >>> (8 * b)) & 255)]++; return h.join(' '); };
  const pop = (v) => { let n = 0; while (v) { v &= v - 1; n++; } return n; };
  let n = 0; for (let i = 0; i < open.length; i++) n += pop((open[i] & ~band[i]) >>> 0);
  out.push(`runs by radius (x) 0..7+: ${hist(r)}`, `runs by radius (xy) 0..7+: ${hist(rad)}`, `air cells the band adds to the system: ${n}`);
}
print(out.join('\n'));
