// Heave decay of a floating sphere: the public benchmark of Kramer et al.,
// Energies 14 (2021) 269. A sphere of 300 mm and 7.05572 kg, half submerged at
// rest, is released from rest H0 above its rest position in water 0.9 m deep
// (density 998.21 kg/m3, g = 9.82 m/s2). Prints the heave x3(t) in metres.
//   node tools/fprobe.mjs tools/f-heave.js --H=0.5 --NX=128 --NY=64 --NZ=128 --LX=2.56 --DT=240 --T=6.2
// --H: drop height over the diameter. The sphere is in the middle of the
// tank, whose walls reflect.
const { Fluid, device, run, print, flags } = ctx;
const D = 0.3, R = D / 2, MASS = 7.05572, DEPTH = +(flags.DEPTH || 0.9), H0 = +(flags.H || 0.5) * D;
const nx = +(flags.NX || 128), ny = +(flags.NY || 64), nz = +(flags.NZ || 128), lx = +(flags.LX || 2.56);
const sim = new Fluid(device, {
  nx, ny, nz, lx, depth: DEPTH, g: 9.82, rhoW: 998.21, dt: 1 / +(flags.DT || 240), nBodies: 1, maxRadius: R, autoThinc: true,
  ...(flags.CYCLES ? { cycles: +flags.CYCLES } : {}), ...(flags.OPTS ? JSON.parse(flags.OPTS) : {}), ...(flags.CG ? { cgIters: +flags.CG } : {}),
});
const g = sim.grid, [LX, LY, LZ] = sim.size, c0 = [LX / 2, DEPTH + H0, LZ / 2];
sim.reset();
sim.setBody(0, { pos: c0, radius: R, density: MASS / ((4 / 3) * Math.PI * R ** 3) });
sim.setControl(0, {});
// A step moves the ball with the velocity of the last solve and then solves
// again, so positions and velocities are half a step apart: the position
// after k steps belongs to the time (k - 1/2) dt.
const dt = sim.opts.dt, per = Math.max(1, Math.round((1 / 240) / dt)), T = +(flags.T || 6.2);
print(`grid ${nx}x${ny}x${nz} dx ${(g.dx * 1000).toFixed(2)} mm, radius ${(R / g.dx).toFixed(2)} cells, tank ${LX.toFixed(2)}x${LY.toFixed(2)}x${LZ.toFixed(2)} m, dt 1/${Math.round(1 / dt)} s, H0 ${H0} m`);
const t0 = performance.now();
let lines = [], steps = 0;
for (let k = 0; k * per * dt <= T; k++) {
  const b = await sim.read(sim.bodyBuf);
  let extra = '';
  if (flags.VOL && k % +flags.VOL === 0) { const v = new Uint32Array((await sim.read(sim.volBuf)).buffer); extra = ` vol ${(v[0] / 64 + v[1] / 4194304 - sim.volTarget).toFixed(2)} cells of ${sim.volTarget.toFixed(0)}, force ${b[9].toFixed(2)} N`; }
  lines.push(`${(Math.max(0, k * per - 0.5) * dt).toFixed(5)} ${(b[1] - DEPTH).toFixed(6)} ${(b[0] - c0[0]).toExponential(2)} ${(b[2] - c0[2]).toExponential(2)}${extra}`);
  await run(sim, per, per); steps += per;
}
const wall = (performance.now() - t0) / 1000;
print(`wall ${wall.toFixed(1)} s for ${steps} steps (${(1000 * wall / steps).toFixed(1)} ms a step with a read-back every ${per})`);
print('SERIES t[s] x3[m] dx[m] dz[m]\n' + lines.join('\n'));
