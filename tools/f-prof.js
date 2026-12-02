// GPU time of each group of passes, by repeating the group inside one pass.
const { Fluid, QUALITY_GRIDS, device, run, print, flags } = ctx;
const q = flags.Q || 'medium';
const sim = new Fluid(device, { ...QUALITY_GRIDS[q], nBodies: 1, ...(flags.CG ? { cgIters: +flags.CG } : {}), ...(flags.T ? { cgThreads: +flags.T } : {}) });
sim.setBody(0, { pos: [0.6, 0.3, 0.3], radius: 0.065, density: 500 }); sim.setControl(0, {});
await run(sim, 16, 2);
const J = sim.jobs, lv = sim.levels, o = sim.opts;
const groups = {
  advect: [J.advect], thinc3: J.thinc[sim.phiCur][0], flood: J.flood[sim.phiCur], coef: [J.coef[sim.phiCur]], resid: [J.bodyDotX, J.resid],
  build: [...lv.map((L) => L.build), ...lv.map((L) => L.diag)], smoothFirst: J.smoothFirst, smooth0x2: J.smooth0, restrict0: [lv[0].restrict], prolong0: [lv[0].prolong],
  ...(lv[0].smooth ? { smooth1x2: lv[0].smooth } : {}), ...(lv[1] ? { restrict1: [lv[1].restrict], prolong1: [lv[1].prolong] } : {}),
  ...(lv[1]?.smooth ? { smooth2x2: lv[1].smooth } : {}),
  cg: [lv.at(-1).cg], matvec: [J.bodyDotZ, J.matvec], reduce: [J.reduce[1]], update: [J.update], updateLast: [J.updateLast],
  bodyMove: [J.bodyMove], bodySolve: [J.bodySolve], project: [J.project[sim.phiCur]], field: [J.field[sim.phiCur]],
};
const time = async (jobs, reps) => {
  const t0 = performance.now();
  const enc = device.createCommandEncoder(); const pass = enc.beginComputePass();
  for (let r = 0; r < reps; r++) for (const j of jobs) sim.runJob(pass, j);
  pass.end(); device.queue.submit([enc.finish()]); await device.queue.onSubmittedWorkDone();
  return performance.now() - t0;
};
const g = sim.grid; print(q, `${g.nx}x${g.ny}x${g.nz}`, 'levels', lv.map((L) => `${L.nx}x${L.ny}x${L.nz}`).join(' '), 'pre/post', o.pre, o.post, 'cycles', o.cycles);
for (const [name, jobs] of Object.entries(groups)) {
  await time(jobs, 5);
  const a = await time(jobs, 20), b = await time(jobs, 100);
  print(name.padEnd(10), ((b - a) / 80).toFixed(3), 'ms');
}
