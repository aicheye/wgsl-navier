// Residual of the pressure system after each conjugate gradient iteration, and
// the cost of an iteration, for several multigrid schedules. All start from
// the same state in the middle of a fast drag.
// --V=pre:post,... --K=iterations --Q=grid --DT=steps per second
const { Fluid, QUALITY_GRIDS, device, run, print, flags } = ctx;
const q = flags.Q || 'medium';
const sim = new Fluid(device, { ...QUALITY_GRIDS[q], nBodies: 1, maxRadius: 0.065, dt: 1 / +(flags.DT || 120), ...(flags.CG ? { cgIters: +flags.CG } : {}), ...(flags.BOT ? { bottomCells: +flags.BOT } : {}) });
const [LX, , LZ] = sim.size, g = sim.grid;
sim.setBody(0, { pos: [LX / 2, 0.46, LZ / 2], radius: 0.065, density: +(flags.DENS || 500) }); sim.setControl(0, {});
await run(sim, 60);
let t = 0;
for (let f = 0; f < +(flags.FRAMES || 100); f++) {
  t += 1 / 60;
  sim.setControl(0, { target: [LX / 2 + 0.4 * Math.sin(4.4 * t), 0.30 + 0.2 * Math.sin(6.2 * t), LZ / 2 + 0.13 * Math.sin(8.8 * t)], grab: 1 });
  await run(sim, Math.round(1 / 60 / sim.opts.dt), 2);
}
const submit = async (fn) => { const enc = device.createCommandEncoder(); const pass = enc.beginComputePass(); fn(pass); pass.end(); device.queue.submit([enc.finish()]); await device.queue.onSubmittedWorkDone(); };
await submit((pass) => sim.prepare(pass));
const p0 = await sim.read(sim.p);
const body = await sim.read(sim.bodyBuf);
// L2 norm of the residual, its largest entry, and the L2 norm within two
// radii of the body.
const norms = (r) => {
  let s = 0, m = 0, nb = 0;
  for (let z = 0; z < g.nz; z++) for (let y = 0; y < g.ny; y++) for (let x = 0; x < g.nx; x++) {
    const v = r[sim.sidx(x, y, z)]; s += v * v; m = Math.max(m, Math.abs(v));
    if (Math.hypot((x + 0.5) * g.dx - body[0], (y + 0.5) * g.dx - body[1], (z + 0.5) * g.dx - body[2]) < 2 * body[3]) nb += v * v;
  }
  return [Math.sqrt(s), m, Math.sqrt(nb)];
};
const K = +(flags.K || 4);
print(q, `${g.nx}x${g.ny}x${g.nz}`, 'dt 1/' + Math.round(1 / sim.opts.dt), 'levels', sim.levels.length);
for (const [pre, post] of (flags.V || '2:2,1:1,2:1,1:2').split(',').map((v) => v.split(':').map(Number))) {
  sim.opts.pre = pre; sim.opts.post = post;
  device.queue.writeBuffer(sim.p, 0, p0);
  await submit((pass) => sim.residual(pass));
  const n0 = norms(await sim.read(sim.r));
  const hist = [];
  for (let k = 0; k < K; k++) {
    await submit((pass) => sim.iterate(pass, k === 0, false));
    hist.push(norms(await sim.read(sim.r)));
  }
  // The recurrence for r against b - S x computed afresh.
  await submit((pass) => sim.residual(pass));
  const fresh = norms(await sim.read(sim.r));
  const time = async (reps) => { const t0 = performance.now(); await submit((pass) => { for (let r = 0; r < reps; r++) sim.iterate(pass, r === 0, false); }); return performance.now() - t0; };
  await time(4); const ms = ((await time(44)) - (await time(4))) / 40;
  const f = (h, j) => (h[j] / n0[j]).toExponential(1);
  print(`V(${pre},${post})`, 'L2:', hist.map((h) => f(h, 0)).join(' '), ' max:', hist.map((h) => f(h, 1)).join(' '), ' near body:', hist.map((h) => f(h, 2)).join(' '),
    ` fresh/recurrence ${(fresh[0] / hist[K - 1][0]).toFixed(3)}`, ` ${ms.toFixed(2)} ms/iteration`, 'digits/ms after 2:', (-Math.log10(hist[1][0] / n0[0]) / (2 * ms)).toFixed(3), 'after 3:', (-Math.log10(hist[2][0] / n0[0]) / (3 * ms)).toFixed(3));
}
