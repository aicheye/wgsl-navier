// A ball of water thrown into a pool at rest (land.mjs in 3D). Until the
// motion reaches the side walls nothing pushes the water sideways, so the
// horizontal momentum of all the water stays that of the ball. A ball under
// two cells across is free water that lands on the surface; a larger one is
// a body with a potential that merges with the pool.
//   node v2/lab/land3d.mjs [--R=0.8,1.5,3 --U=1 --V=-1 --T=0.1 --DT=240 --SET={...}]
import { Links3D } from './links3d.mjs';
const flags = Object.fromEntries(process.argv.slice(2).map((a) => a.replace(/^--/, '').split('=')));
const NX = 56, NY = 28, NZ = 40, dx = 0.01, POOL = 10, U = +(flags.U ?? 1), V = +(flags.V ?? -1), T = +(flags.T || 0.1), DT = +(flags.DT || 240);
for (const R of (flags.R || '0.8,1.5,3').split(',').map(Number)) {
  const sim = new Links3D({ nx: NX, ny: NY, nz: NZ, dx, ...(flags.SET ? JSON.parse(flags.SET) : {}) });
  const x0 = 22.3, y0 = POOL + R + 3.2, z0 = 20.4, S = 6, at = (i, j, k) => i + NX * (j + NY * k);
  for (let k = 0; k < NZ; k++) for (let j = 0; j < NY; j++) for (let i = 0; i < NX; i++) {
    let fill = j < POOL ? 1 : 0;
    if (!fill && Math.hypot(i + 0.5 - x0, j + 0.5 - y0, k + 0.5 - z0) < R + 1) { for (let c = 0; c < S; c++) for (let b = 0; b < S; b++) for (let a = 0; a < S; a++) if ((i + (a + 0.5) / S - x0) ** 2 + (j + (b + 0.5) / S - y0) ** 2 + (k + (c + 0.5) / S - z0) ** 2 < R * R) fill++; fill /= S ** 3; }
    sim.f[at(i, j, k)] = fill;
  }
  // momentum of the water along x, by cell, and the energy
  const px = () => { let s = 0; for (let c = 0; c < sim.n; c++) s += sim.f[c] * sim.u[0][c]; return s; };
  sim.launch(U, V, 0, POOL + 1.5);
  const e0 = sim.energy(), p0 = px(), mom = [], kin = [], t0 = performance.now();
  let fastest = 0;
  for (let s = 1; s <= Math.round(T * DT); s++) {
    sim.step(1 / DT);
    fastest = Math.max(fastest, sim.fastest() * dx);
    if (s % Math.round(0.02 * DT) === 0) { const e = sim.energy(); mom.push(`${(s / DT).toFixed(2)} s ${(px() / p0).toFixed(3)}`); kin.push(`${(s / DT).toFixed(2)} s ${(e.ke2 / e0.ke2).toFixed(3)}`); if (!Number.isFinite(e.ke2)) break; }
  }
  const e = sim.energy();
  console.log(`radius ${R} cells: horizontal momentum / first ${mom.join(', ')}; kinetic energy / first ${kin.join(', ')}; energy ${((e.ke2 + e.pe) / (e0.ke2 + e0.pe)).toFixed(4)}, volume ${(e.vol / e0.vol - 1).toExponential(1)}, clipped ${(sim.clipped * dx ** 3 / e0.vol).toExponential(1)}, fastest face ${fastest.toFixed(2)} m/s, ${sim.steps} parts, new crossings ${sim.orphans}, bodies made from free water ${sim.made || 0}, landed ${sim.landed.toFixed(2)} cells, pairs of bodies matched ${sim.matched}, ${((performance.now() - t0) / 1000).toFixed(0)} s`);
}
