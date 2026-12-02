// Residual reduction per multigrid cycle and its cost, for several schedules,
// all starting from the same state in the middle of a fast drag.
const { Fluid, QUALITY_GRIDS, device, run, print, flags } = ctx;
const q = flags.Q || 'medium';
const sim = new Fluid(device, { ...QUALITY_GRIDS[q], nBodies: 1, maxRadius: 0.065, dt: 1 / +(flags.DT || 120), ...(flags.OMEGA ? { omega: +flags.OMEGA } : {}) });
const [LX, , LZ] = sim.size, g = sim.grid, n = sim.n;
sim.setBody(0, { pos: [LX / 2, 0.46, LZ / 2], radius: 0.065, density: 500 }); sim.setControl(0, {});
await run(sim, 60);
let t = 0;
for (let f = 0; f < +(flags.FRAMES || 100); f++) {
  t += 1 / 60;
  sim.setControl(0, { target: [LX / 2 + 0.4 * Math.sin(4.4 * t), 0.30 + 0.2 * Math.sin(6.2 * t), LZ / 2 + 0.13 * Math.sin(8.8 * t)], grab: 1 });
  await run(sim, Math.round(1 / 60 / sim.opts.dt), 2);
}
const submit = async (fn) => { const enc = device.createCommandEncoder(); const pass = enc.beginComputePass(); fn(pass); pass.end(); device.queue.submit([enc.finish()]); await device.queue.onSubmittedWorkDone(); };
await submit((pass) => sim.prepare(pass));
const [coef, rhs, p0] = await Promise.all([sim.read(sim.coef), sim.read(sim.rhs), sim.read(sim.p)]);
const sx = 1, sy = g.nx, sz = g.nx * g.ny;
// L2 norm of rhs - A p over the solved cells, for component k.
const resid = (p, k) => {
  let s = 0;
  for (let z = 0; z < g.nz; z++) for (let y = 0; y < g.ny; y++) for (let x = 0; x < g.nx; x++) {
    const i = x + sy * y + sz * z;
    if (coef[4 * i + 3] > 2.5) continue;
    let a = 0, dg = 0;
    if (x > 0) { const c = coef[4 * i]; a += c * p[4 * (i - sx) + k]; dg += c; }
    if (y > 0) { const c = coef[4 * i + 1]; a += c * p[4 * (i - sy) + k]; dg += c; }
    if (z > 0) { const c = coef[4 * i + 2]; a += c * p[4 * (i - sz) + k]; dg += c; }
    if (x < g.nx - 1) { const c = coef[4 * (i + sx)]; a += c * p[4 * (i + sx) + k]; dg += c; }
    if (y < g.ny - 1) { const c = coef[4 * (i + sy) + 1]; a += c * p[4 * (i + sy) + k]; dg += c; }
    if (z < g.nz - 1) { const c = coef[4 * (i + sz) + 2]; a += c * p[4 * (i + sz) + k]; dg += c; }
    const r = rhs[4 * i + k] - (dg * p[4 * i + k] - a);
    s += r * r;
  }
  return Math.sqrt(s);
};
const r0 = [resid(p0, 0), resid(p0, 2)];
print(q, `${g.nx}x${g.ny}x${g.nz}`, 'dt 1/' + Math.round(1 / sim.opts.dt), 'start residual p0', r0[0].toExponential(2), 'q_y', r0[1].toExponential(2));
const variants = (flags.V || '2:2,1:1,2:1,1:2,3:3,1:0,0:1').split(',').map((v) => v.split(':').map(Number));
for (const [pre, post, gamma = 1] of variants) {
  sim.opts.pre = pre; sim.opts.post = post; sim.opts.gamma = gamma;
  device.queue.writeBuffer(sim.p, 0, p0);
  const hist = [[1, 1]];
  for (let c = 0; c < 4; c++) {
    await submit((pass) => sim.vcycle(pass));
    const p = await sim.read(sim.p);
    hist.push([resid(p, 0) / r0[0], resid(p, 2) / r0[1]]);
  }
  // cost of a cycle
  const time = async (reps) => { const t0 = performance.now(); await submit((pass) => { for (let r = 0; r < reps; r++) sim.vcycle(pass); }); return performance.now() - t0; };
  await time(4); const ms = ((await time(44)) - (await time(4))) / 40;
  const rate = Math.pow(hist[4][0] / hist[1][0], 1 / 3);
  print(`V(${pre},${post}) gamma ${gamma}`, 'p0:', hist.slice(1).map((h) => h[0].toExponential(1)).join(' '), ' q_y:', hist.slice(1).map((h) => h[1].toExponential(1)).join(' '), ` ${ms.toFixed(2)} ms/cycle`, 'factor/cycle', rate.toFixed(3), 'digits/ms', (-Math.log10(rate) / ms).toFixed(3), 'after 1 cycle digits/ms', (-Math.log10(hist[1][0]) / ms).toFixed(3));
}
