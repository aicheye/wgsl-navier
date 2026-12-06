// The column of Martin and Moyce, read every --EVERY seconds (0.05): energy
// over the potential energy at the start, kinetic energy, the sum of the
// fraction, the cells above their volume and the water above it (in cell
// volumes), the fastest face with more than a quarter of a cell of water and
// with less, and the cells the fastest of them crosses in a step.
//   node tools/fprobe.mjs tools/f-over.js --NX=320 --NY=64 --NZ=16 --DT=240 [--OPTS='{"airBand":false}']
const { Fluid, device, run, print, flags } = ctx;
const L = 0.9144, A = 0.05715, H = 0.1143, G = 9.81;
const nx = +(flags.NX || 160), ny = +(flags.NY || 32), nz = +(flags.NZ || 8);
const sim = new Fluid(device, { nx, ny, nz, lx: L, depth: 0, g: G, rhoW: 998, dt: 1 / +(flags.DT || 240), nBodies: 0, autoThinc: true, ...(flags.OPTS ? JSON.parse(flags.OPTS) : {}) });
const g = sim.grid, dx = g.dx;
const cover = (edge, centre) => Math.min(1, Math.max(0, (edge - (centre - 0.5 * dx)) / dx));
sim.reset((x, y) => cover(A, x) * cover(H, y));
const dt = sim.opts.dt, per = Math.max(1, Math.round(+(flags.EVERY || 0.05) / dt)), T = +(flags.T || 0.5);
const str = [1, nx, nx * ny];
let pe0 = 0; const out = [];
for (let n = 0; n * per * dt <= T + 1e-9; n++) {
  const phi = await sim.read(sim.phiBuf), v = await Promise.all(sim.vel.map((b) => sim.read(b)));
  let pe = 0, ke = 0, ex = 0, nex = 0, vw = 0, va = 0, vol = 0, neg = 0;
  for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    const c = i + nx * (j + ny * k), f = phi[c], q = [i, j, k];
    vol += f; if (f > 1 + 1e-6) { ex += f - 1; nex++; } if (f < 0) neg++;
    if (f > 0) { const fc = Math.min(1, f), up = j < ny - 1 ? phi[c + nx] : 0, down = j > 0 ? phi[c - nx] : 2 * fc - up; pe += f * (j + (down >= up ? 0.5 * fc : 1 - 0.5 * fc)) * dx * G; }
    for (let d = 0; d < 3; d++) {
      if (q[d] === 0) continue;
      const m = 0.5 * (Math.max(0, f) + Math.max(0, phi[c - str[d]])), a = Math.abs(v[d][c]);
      if (m > 0) ke += 0.5 * m * a * a;
      if (m > 0.25) vw = Math.max(vw, a); else va = Math.max(va, a);
    }
  }
  if (n === 0) pe0 = pe;
  const fast = await sim.read(sim.fastBuf, Float32Array, 4);
  out.push(`${(n * per * dt).toFixed(3)} e ${((pe + ke) / pe0).toFixed(4)} ke ${(ke / pe0).toFixed(4)} vol ${vol.toFixed(3)} over ${nex} cells ${ex.toFixed(3)} vmaxW ${vw.toFixed(2)} vmaxA ${va.toFixed(2)} cells/step ${(Math.max(vw, va) * dt / dx).toFixed(2)}`);
  await run(sim, per, per);
}
print(out.join('\n'));
