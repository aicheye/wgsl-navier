// GPU time of each group of passes, by repeating the group inside one pass.
const { Fluid, QUALITY_GRIDS, device, run, print, flags } = ctx;
const q = flags.Q || 'medium';
const sim = new Fluid(device, { ...QUALITY_GRIDS[q], nBodies: 1, ...(flags.DT ? { dt: 1 / +flags.DT } : {}), ...(flags.CG ? { cgIters: +flags.CG } : {}), ...(flags.T ? { cgThreads: +flags.T } : {}) });
sim.setBody(0, { pos: [0.6, 0.3, 0.3], radius: 0.065, density: 500 }); sim.setControl(0, {});
await run(sim, 16, 2);
// --DRAG=seconds: the state after that long a fast drag, with the thinc passes it needs.
if (flags.DRAG) {
  sim.opts.autoThinc = true;
  const [LX, , LZ] = sim.size; let t = 0;
  for (let f = 0; f < 60 * +flags.DRAG; f++) {
    t += 1 / 60;
    sim.setControl(0, { target: [LX / 2 + 0.4 * Math.sin(4.4 * t), 0.30 + 0.2 * Math.sin(6.2 * t), LZ / 2 + 0.13 * Math.sin(8.8 * t)], grab: 1 });
    await run(sim, Math.round(1 / 60 / sim.opts.dt), 2);
  }
}
const J = sim.jobs, lv = sim.levels, o = sim.opts;
const groups = {
  thinc3: J.thinc[0][0], flood: J.flood[sim.phiCur], coef: [J.coef[sim.phiCur]], resid: [J.bodyDotX, J.resid],
  build: [...lv.map((L) => L.build), ...lv.map((L) => L.diag)], smoothFirst: J.smoothFirst.slice(0, 2), smooth0x2: J.smooth0.slice(0, 2), restrict0: [lv[0].restrict], prolong0: [lv[0].prolong],
  ...(lv[0].smooth ? { smooth1x2: lv[0].smooth.slice(0, 2) } : {}), ...(lv[1] ? { restrict1: [lv[1].restrict], prolong1: [lv[1].prolong] } : {}),
  ...(lv[1]?.smooth ? { smooth2x2: lv[1].smooth.slice(0, 2) } : {}),
  thincIdle: J.thinc.at(-1)[0], thincX: [J.thinc[0][0][0]], thincY: [J.thinc[0][0][3]], thincZ: [J.thinc[0][0][6]], thincBall: [1, 4, 7].map((k) => J.thinc[0][0][k]), momBall: [2, 5, 8].map((k) => J.thinc[0][0][k]),
  cg: [lv.at(-1).cg], matvecFirst: [J.bodyDotZ, J.matvecFirst], matvecLast: [J.alt.bodyDotZ, J.alt.matvec], reduce: [J.reduce[1]], updateTwo: [J.updateTwo], updateLast: [J.alt.updateLast],
  bodyMove: [J.bodyMove], bodySolve: [J.bodySolve], cut: [J.cut], bodyHull: [J.bodyHull[sim.phiCur]], project: [J.project[sim.phiCur]], bodySlip: [J.bodySlip[sim.phiCur]], wet: J.wet, field: [J.field[sim.phiCur]],
};
const time = async (jobs, reps) => {
  const t0 = performance.now();
  const enc = device.createCommandEncoder(); const pass = enc.beginComputePass();
  for (let r = 0; r < reps; r++) for (const j of jobs) sim.runJob(pass, j);
  pass.end(); device.queue.submit([enc.finish()]); await device.queue.onSubmittedWorkDone();
  return performance.now() - t0;
};
const g = sim.grid; print(q, `${g.nx}x${g.ny}x${g.nz}`, 'levels', lv.map((L) => `${L.nx}x${L.ny}x${L.nz}`).join(' '), 'pre/post', o.pre, o.post, 'cycles', o.cycles);
// A whole step as the page runs it: the sum of its passes, each counted as often as it runs.
const per = {};
// --ONLY=coef,flood: time these groups alone.
const only = flags.ONLY ? String(flags.ONLY).split(',') : null;
for (const [name, jobs] of Object.entries(groups)) {
  if (only && !only.includes(name)) continue;
  await time(jobs, 5);
  const a = await time(jobs, 20), b = await time(jobs, 100);
  per[name] = (b - a) / 80;
  print(name.padEnd(10), per[name].toFixed(3), 'ms');
}
if (only) return;
const K = sim.dispatched, c = o.cycles;
const vc = per.smoothFirst + (o.pre - 1 + o.post) * per.smooth0x2 + per.restrict0 + per.prolong0 + (o.pre + o.post) * (per.smooth1x2 || 0) + (per.restrict1 || 0) + (per.prolong1 || 0) + (o.pre + o.post) * (per.smooth2x2 || 0) + per.cg;
const parts = { transport: K * per.thinc3 + per.flood + per.coef, build: per.build, pressure: per.resid + 2 * (vc + per.reduce) + per.matvecFirst + per.matvecLast + per.updateTwo + per.updateLast, project: per.project + per.bodySolve + per.bodySlip + per.wet, field: per.field };
print('thinc sub-steps', K, ' V cycle', vc.toFixed(3), ' ', Object.entries(parts).map(([k, v]) => `${k} ${v.toFixed(2)}`).join('  '), ' step', Object.values(parts).reduce((a, b) => a + b, 0).toFixed(2), 'ms');
