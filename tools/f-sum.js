// Sums of the volume fraction, velocity and pressure (and of their squares)
// at four moments of a fixed drag. Two versions of the solver that do the same
// arithmetic print the same digits, which is how a change of memory layout or
// of pass structure is checked. --GEN=1 runs the general iteration instead of
// the two-iteration solve.
// --AUTO=1 lets the solver choose the transport's sub-steps (two otherwise).
// usage: node tools/fprobe.mjs tools/f-sum.js [--Q=high --FRAMES=90 --GEN=1 --AUTO=1]
const { Fluid, QUALITY_GRIDS, device, run, print, flags } = ctx;
const sim = new Fluid(device, { ...QUALITY_GRIDS[flags.Q || 'high'], nBodies: 1, maxRadius: 0.065, autoThinc: !!flags.AUTO, thinc: 2 });
const [LX, , LZ] = sim.size;
sim.setBody(0, { pos: [LX / 2, 0.46, LZ / 2], radius: 0.065, density: 500 }); sim.setControl(0, {});
if (flags.GEN) sim.solveTwo = function (pass) { this.iterate(pass, true, false); this.iterate(pass, false, true); };
await run(sim, 30);
let t = 0;
const sum = async (tag) => {
  const out = [];
  for (const [n, b] of [['phi', sim.phi[sim.phiCur]], ['vx', sim.vel[0]], ['vy', sim.vel[1]], ['vz', sim.vel[2]], ['p', sim.p]]) {
    const a = new Float32Array(await sim.read(b)); let s = 0, q = 0;
    for (let i = 0; i < a.length; i++) { s += a[i]; q += a[i] * a[i]; }
    out.push(`${n} ${s.toPrecision(9)} ${q.toPrecision(9)}`);
  }
  print(tag, out.join(' | '));
};
await sum('rest');
for (let f = 0; f < +(flags.FRAMES || 90); f++) {
  t += 1 / 60;
  sim.setControl(0, { target: [LX / 2 + 0.4 * Math.sin(4.4 * t), 0.30 + 0.2 * Math.sin(6.2 * t), LZ / 2 + 0.13 * Math.sin(8.8 * t)], grab: 1 });
  await run(sim, 2, 2);
  if (f === 4 || f === 29) await sum('frame ' + (f + 1));
}
await sum('end');
