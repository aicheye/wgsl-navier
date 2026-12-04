// How often the limit on the carried velocity acts (momCore in src/fluid.js:
// the velocity of a face after a pass of the transport is kept between the
// velocities it is a mean of). Counted per face component that fluid crossed
// in a pass, away from the ball and in the cells near it, together with the
// components one of whose two cells the pass drew more from than it held
// (that cell is left out of the mean).
//   --CASE=dam    a column of water 0.6 x 0.3 m collapses in a tank 1.61 m long (128x40x40)
//   --CASE=mm     the column of Martin and Moyce, 20 cells long and 40 tall (320x64x16)
//   --CASE=wave   standing wave of 16 cells, amplitude 0.01 m (64x32x32)
//   --CASE=ball   a ball of density 500 dropped from 0.14 m above the water (128x64x64)
//   --CASE=drag   the ball dragged at up to 2.2 m/s (128x64x64)
//   node tools/fprobe.mjs tools/f-limit.js --CASE=dam --DT=240 --T=2
const { Fluid, QUALITY_GRIDS, device, run, print, flags } = ctx;
const kind = flags.CASE || 'dam', dt = 1 / +(flags.DT || (kind === 'dam' || kind === 'mm' ? 240 : 60)), T = +(flags.T || 2);
let sim, drive = () => {};
if (kind === 'dam') {
  sim = new Fluid(device, { nx: 128, ny: 40, nz: 40, lx: 1.61, depth: 0, dt, nBodies: 0, autoThinc: true, countLimit: true });
  const dx = sim.grid.dx, cover = (edge, centre) => Math.min(1, Math.max(0, (edge - (centre - 0.5 * dx)) / dx));
  sim.reset((x, y) => cover(0.6, x) * cover(0.3, y));
} else if (kind === 'mm') {
  sim = new Fluid(device, { nx: 320, ny: 64, nz: 16, lx: 0.9144, depth: 0, dt, nBodies: 0, autoThinc: true, countLimit: true, ...(flags.OPTS ? JSON.parse(flags.OPTS) : {}) });
  const dx = sim.grid.dx, cover = (edge, centre) => Math.min(1, Math.max(0, (edge - (centre - 0.5 * dx)) / dx));
  sim.reset((x, y) => cover(0.05715, x) * cover(0.1143, y));
} else if (kind === 'wave') {
  sim = new Fluid(device, { nBodies: 0, dt, autoThinc: true, countLimit: true });
  const dx = sim.grid.dx, L = sim.size[0], h = sim.opts.depth;
  sim.reset((x, y) => Math.min(1, Math.max(0, (h + 0.01 * Math.cos(8 * Math.PI * x / L) - (y - 0.5 * dx)) / dx)));
} else {
  sim = new Fluid(device, { ...QUALITY_GRIDS.high, nBodies: 1, dt, autoThinc: true, countLimit: true });
  const [LX, , LZ] = sim.size;
  sim.setBody(0, { pos: [LX / 2, kind === 'ball' ? 0.5 : 0.3, LZ / 2], radius: 0.065, density: 500 }); sim.setControl(0, {});
  if (kind === 'drag') drive = (t) => sim.setControl(0, { target: [LX / 2 + 0.4 * Math.sin(4.4 * t), 0.30 + 0.2 * Math.sin(6.2 * t), LZ / 2 + 0.13 * Math.sin(8.8 * t)], grab: 1 });
}
const zero = new Uint32Array(8);
const g = sim.grid; print(`${kind}: grid ${g.nx}x${g.ny}x${g.nz}, dt 1/${Math.round(1 / dt)} s`);
print('t[s]  away from the ball: crossed, limited, share, mean change [m/s], with a cell left out, share   near the ball: the same');
const per = Math.max(1, Math.round(1 / 60 / dt)), every = +(flags.EVERY || 0.25);
let t = 0, tot = new Float64Array(8);
const line = (c) => [0, 4].map((o) => `${c[o]} ${c[o + 1]} ${(c[o + 1] / Math.max(1, c[o])).toExponential(2)} ${(c[o + 2] * 1e-5 / Math.max(1, c[o + 1])).toExponential(2)} ${c[o + 3]} ${(c[o + 3] / Math.max(1, c[o])).toExponential(2)}`).join('   ');
while (t < T - 1e-9) {
  device.queue.writeBuffer(sim.cnt, 0, zero);
  for (let f = 0; f < Math.round(every * 60); f++) { t += per * dt; drive(t); await run(sim, per, per); }
  const c = await sim.read(sim.cnt, Uint32Array);
  for (let k = 0; k < 8; k++) tot[k] += c[k];
  print(t.toFixed(2), line(c));
}
print('all ', line(tot));
