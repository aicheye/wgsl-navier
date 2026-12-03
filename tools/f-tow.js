// A sphere moved at constant speed deep under water. Water without viscosity
// puts no drag on it in steady motion (d'Alembert), so the force the solve
// reports must fall to zero once the flow is set up.
//   node tools/fprobe.mjs tools/f-tow.js --N=96 --V=1 --AXIS=1
// Prints the drag coefficient F / (rho V^2 pi R^2 / 2) over the tow.
const { Fluid, device, run, print, flags } = ctx;
const R = +(flags.R || 0.15), N = +(flags.N || 96), LX = +(flags.LX || 1.92), V = +(flags.V || 1), axis = +(flags.AXIS || 1);
const sim = new Fluid(device, { nx: N, ny: N, nz: N, lx: LX, depth: LX * 0.92, g: 0, dt: 1 / +(flags.DT || 240), nBodies: 1, maxRadius: R, autoThinc: true, ...(flags.OPTS ? JSON.parse(flags.OPTS) : {}) });
const o = sim.opts, dx = sim.grid.dx;
const dir = flags.DIAG ? [0.6, 0.64, 0.48] : [0, 1, 2].map((d) => +(d === axis));
const len = +(flags.LEN || 0.6), start = [LX / 2, LX * 0.46, LX / 2].map((c, d) => c - 0.5 * len * dir[d]);
sim.reset((x, y, z, f) => f);
// A mass so large that the water does not change the sphere's velocity.
sim.setBody(0, { pos: start, radius: R, density: 1e9, vel: dir.map((c) => c * V) });
sim.setControl(0, { maxSpeed: 1e3 });
const steps = Math.round(len / (V * o.dt)), ref = 0.5 * o.rhoW * V * V * Math.PI * R * R;
let out = [], acc = 0, cnt = 0, late = 0, nl = 0;
for (let n = 1; n <= steps; n++) {
  await run(sim, 1, 1);
  const b = await sim.read(sim.bodyBuf);
  const cd = -(b[8] * dir[0] + b[9] * dir[1] + b[10] * dir[2]) / ref;
  acc += cd; cnt++;
  if (n > steps / 2) { late += cd; nl++; }
  if (cnt === Math.max(1, Math.round(steps / 12))) { out.push((acc / cnt).toFixed(3)); acc = 0; cnt = 0; }
}
print(`radius ${(R / dx).toFixed(2)} cells, ${(V * o.dt / dx).toFixed(3)} cells a step, ${(len / R).toFixed(1)} radii travelled: Cd in 12 parts ${out.join(' ')} | second half mean ${(late / nl).toFixed(4)}`);
