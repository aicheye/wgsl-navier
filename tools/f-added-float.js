// Added mass of a floating sphere pushed down from rest, without gravity: a
// known force on a half-submerged ball and the acceleration the coupled solve
// gives it in one step. The air above is held at atmospheric pressure, so the
// potential is zero on the flat surface, which is the high-frequency limit of
// a heaving hemisphere: half the displaced mass, (1/3) pi rho R^3 (Havelock
// 1955). --OFF: height of the still surface above a cell boundary, in cells.
// --F: the force in newtons. With 1 N the result is 2% lower than with
// 100 N: a force of about 6 mN that does not depend on F acts on the ball in
// the first step. Its cause was not found.
//   node tools/fprobe.mjs tools/f-added-float.js --N=128 --R=0.15 --LX=2.56
const { Fluid, device, run, print, flags } = ctx;
const R = +(flags.R || 0.15), F = +(flags.F || 100), rho = 998, n = +(flags.N || 128), lx = +(flags.LX || 2.56);
const exact = (1 / 3) * Math.PI * rho * R ** 3, M = +(flags.MASS || 7.05572);
const out = [];
for (const off of (flags.OFF || '0,0.3,0.5,0.7').split(',').map(Number)) {
  const dx = lx / n, depth = (Math.round(0.9 / dx) + off) * dx;
  const sim = new Fluid(device, { nx: n, ny: n / 2, nz: n, lx, depth, g: 0, rhoW: rho, dt: 1 / 240, nBodies: 1, maxRadius: R, cycles: +(flags.CYCLES || 40) });
  const [LX, , LZ] = sim.size;
  sim.reset();
  sim.setBody(0, { pos: [LX / 2, depth + +(flags.UP || 0) * dx, LZ / 2], radius: R, density: M / ((4 / 3) * Math.PI * R ** 3) });
  // A spring far out of reach: the hand force is its limit, F newtons downward.
  sim.setControl(0, { target: [LX / 2, -100, LZ / 2], grab: 1, kSpring: 1e6, cSpring: 0, maxForce: F });
  await run(sim, 1, 1);
  const b = await sim.read(sim.bodyBuf);
  const added = -F * sim.opts.dt / b[5] - M;
  out.push(`${off}: ${added.toFixed(4)} kg, ratio ${(added / exact).toFixed(4)}`);
}
print(`R = ${(R / (lx / n)).toFixed(2)} cells, tank ${lx} m, exact ${exact.toFixed(4)} kg | surface offset: added mass | ${out.join(' | ')}`);
