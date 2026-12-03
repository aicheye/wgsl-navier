// A ball half as dense as water, released at rest with its centre 0.30 m
// above the floor, bobs on the surface. Prints the fastest speed of the
// water (cells at least half full) every --EVERY steps (default 20) for --N
// steps (default 300). The ball's own speed stays below 1 m/s, so water
// faster than a few m/s is a jet the discretisation made. --DX and --DY move
// the start by that many metres: the result depends on where the ball's
// surface cuts the grid.
//   node tools/fprobe.mjs tools/f-jets.js --DX=0.0003
const { Fluid, QUALITY_GRIDS, device, run, stats, print, flags } = ctx;
const sim = new Fluid(device, { ...QUALITY_GRIDS[flags.Q || 'high'], nBodies: 1, maxRadius: 0.065, autoThinc: true, dt: 1 / +(flags.DT || 60) });
const [LX, , LZ] = sim.size;
sim.setBody(0, { pos: [LX / 2 + +(flags.DX || 0), 0.30 + +(flags.DY || 0), LZ / 2], radius: 0.065, density: 500 });
sim.setControl(0, {});
const N = +(flags.N || 300), every = +(flags.EVERY || 20);
const out = [];
for (let k = 0; k < N; k += every) {
  await run(sim, every, 4);
  out.push((await stats(sim)).vmaxW.toFixed(2));
}
print(`fastest water, m/s, every ${every} steps of 1/${Math.round(1 / sim.opts.dt)} s: ${out.join(' ')}`);
