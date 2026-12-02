// Share of cells of each kind on the fine grid and on the coarse levels.
const { Fluid, QUALITY_GRIDS, device, run, print, flags } = ctx;
const q = flags.Q || 'high';
const sim = new Fluid(device, { ...QUALITY_GRIDS[q], nBodies: 1, maxRadius: 0.065, autoThinc: true, dt: 1 / 60, ...(flags.NEAR ? { near: +flags.NEAR } : {}) });
const [LX, , LZ] = sim.size;
sim.setBody(0, { pos: [LX / 2, 0.46, LZ / 2], radius: 0.065, density: 500 }); sim.setControl(0, {});
const show = async (label) => {
  const k = await sim.read(sim.kind, Uint32Array);
  const h = [0, 0, 0, 0], hp = [0, 0, 0, 0];
  for (const w of k) for (let b = 0; b < 8; b++) { h[(w >>> (4 * b)) & 3]++; hp[(w >>> (4 * b + 2)) & 3]++; }
  const out = [`${label}: fine air ${(100 * h[0] / sim.n).toFixed(1)}% plain ${(100 * h[1] / sim.n).toFixed(1)}% other ${(100 * h[2] / sim.n).toFixed(1)}% body ${(100 * h[3] / sim.n).toFixed(1)}%, plain for the preconditioner ${(100 * hp[1] / sim.n).toFixed(1)}%`];
  for (const [i, L] of sim.levels.entries()) {
    const K = await sim.read(L.K, Uint32Array); const c = [0, 0, 0];
    for (const v of K) c[v]++;
    out.push(`level ${i + 1} none ${(100 * c[0] / K.length).toFixed(1)}% plain ${(100 * c[1] / K.length).toFixed(1)}% other ${(100 * c[2] / K.length).toFixed(1)}%`);
  }
  // Time of a step in this state.
  const time = async (n) => { const t0 = performance.now(); const enc = device.createCommandEncoder(); sim.step(enc, n); device.queue.submit([enc.finish()]); await device.queue.onSubmittedWorkDone(); return performance.now() - t0; };
  await time(2); const ms = ((await time(22)) - (await time(2))) / 20;
  out.push(`step ${ms.toFixed(2)} ms`);
  print(out.join(' | '));
};
await run(sim, 16, 2); await show('still, 16 steps');
let t = 0;
for (let f = 0; f < +(flags.FRAMES || 120); f++) {
  t += 1 / 60;
  sim.setControl(0, { target: [LX / 2 + 0.4 * Math.sin(4.4 * t), 0.30 + 0.2 * Math.sin(6.2 * t), LZ / 2 + 0.13 * Math.sin(8.8 * t)], grab: 1 });
  await run(sim, 1, 2);
  if (f % +(flags.EVERY || 40) === +(flags.EVERY || 40) - 1) await show(`drag ${t.toFixed(2)} s`);
}

sim.setControl(0, {});
for (let k = 1; k <= 3; k++) { await run(sim, 120, 2); const sb = await sim.read(sim.subBuf); await show('rest ' + 2 * k + ' s, sub-steps ' + sb[1]); }
const b = await sim.read(sim.bodyBuf); print('ball', [b[0], b[1], b[2]].map((v) => v.toFixed(4)).join(' '));
