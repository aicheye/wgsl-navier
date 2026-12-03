// A neutrally buoyant sphere deep under water on a spring, released from rest
// off centre. Water without viscosity takes no energy from it (the free
// surface is far away), so the turning points must keep their size and the
// period must be 2 pi sqrt((M + rho V / 2) / k).
//   node tools/fprobe.mjs tools/f-spring.js --N=96 --A=0.1 --PERIODS=4
const { Fluid, device, run, print, flags } = ctx;
const R = +(flags.R || 0.15), N = +(flags.N || 96), LX = +(flags.LX || 1.92), A = +(flags.A || 0.1), axis = +(flags.AXIS || 1);
const sim = new Fluid(device, { nx: N, ny: N, nz: N, lx: LX, depth: LX * 0.92, dt: 1 / +(flags.DT || 240), nBodies: 1, maxRadius: R, autoThinc: true, ...(flags.OPTS ? JSON.parse(flags.OPTS) : {}) });
const o = sim.opts, vol = (4 / 3) * Math.PI * R ** 3, M = o.rhoW * vol, k = +(flags.K || 1500);
const T0 = 2 * Math.PI * Math.sqrt(1.5 * M / k);
const mid = [LX / 2, LX * 0.46, LX / 2], start = mid.slice(); start[axis] += A;
sim.reset((x, y, z, f) => f);
sim.setBody(0, { pos: start, radius: R, density: o.rhoW });
sim.setControl(0, { target: mid, grab: 1, kSpring: k, cSpring: 0, maxForce: 1e9, maxSpeed: 1e3 });
const dt = o.dt, steps = Math.round(+(flags.PERIODS || 4) * T0 / dt);
let prev = A, prevV = 0, out = [], lastT = 0;
for (let n = 1; n <= steps; n++) {
  await run(sim, 1, 1);
  const b = await sim.read(sim.bodyBuf), x = b[axis] - mid[axis], v = b[4 + axis];
  if (prevV * v < 0 || (prevV !== 0 && v === 0)) { out.push(`${(n * dt / T0).toFixed(3)}:${(x / A).toFixed(4)}`); lastT = n * dt; }
  prevV = v; prev = x;
}
print(`radius ${(R / sim.grid.dx).toFixed(2)} cells, amplitude ${(A / sim.grid.dx).toFixed(2)} cells (KC ${(Math.PI * A / R).toFixed(2)}), dt 1/${Math.round(1 / dt)}, analytic period ${T0.toFixed(4)} s`);
print('turning points t/T0 : x/A  ' + out.join('  '));
