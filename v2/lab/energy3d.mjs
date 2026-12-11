// Energy of water released from rest in the corner of a closed box, as the
// share of the energy that is free to move: (kinetic + potential -
// potential at rest) / (the same at the start). Without viscosity it stays
// 1 until water meets water at speed. Cases: a round hump on a layer, and a
// square column on a dry floor, both against the corner x = z = 0, so the
// flow spreads along x and z at once.
// Each time also has the ripple two cells long on the surface, in cells.
//   node v2/lab/energy3d.mjs [--CASE=hump,column --PER=10 --T=0.15 --EVERY=0.03 --SET={...}]
import { Links3D } from './links3d.mjs';
const flags = Object.fromEntries(process.argv.slice(2).map((a) => a.replace(/^--/, '').split('=')));
const PER = +(flags.PER || 10), a = 0.05715, dx = a / PER, G = 9.81, T = +(flags.T || 0.15), EVERY = +(flags.EVERY || 0.03), DT = +(flags.DT || 240);
for (const name of (flags.CASE || 'hump,column').split(',')) {
  const NX = 4 * PER, NZ = NX, NY = Math.round(3.2 * PER);
  const sim = new Links3D({ nx: NX, ny: NY, nz: NZ, dx, ...(flags.SET ? JSON.parse(flags.SET) : {}) });
  for (let k = 0; k < NZ; k++) for (let j = 0; j < NY; j++) for (let i = 0; i < NX; i++) {
    // The hump: the share of the cell under the surface, from 8 x 8 heights
    // across it. One height for the whole column gives flat-topped columns,
    // a surface of stairs, which shows later as a ripple of the grid's size.
    let fill = 0;
    if (name === 'hump') { for (let b = 0; b < 8; b++) for (let a2 = 0; a2 < 8; a2++) fill += Math.min(1, Math.max(0, 0.4 * PER + 1.6 * PER * Math.exp(-(((i + (a2 + 0.5) / 8) / PER) ** 2) - ((k + (b + 0.5) / 8) / PER) ** 2) - j)) / 64; }
    else fill = i < PER && k < PER && j < 2 * PER ? 1 : 0;
    sim.f[i + NX * (j + NY * k)] = fill;
  }
  const e0 = sim.energy(), rest = 0.5 * G * e0.vol * e0.vol / (NX * NZ * dx * dx), free = e0.pe - rest, out = [], t0 = performance.now();
  // the ripple two cells long on the surface: rms, over the columns within
  // 1.5 a of the corner, of the fourth difference along x of their heights, over 16
  const col = (i, k) => { let h = 0; for (let j = 0; j < NY; j++) h += sim.f[i + NX * (j + NY * k)]; return h; };
  const saw = () => { let s2 = 0, m = 0; const M = Math.round(1.5 * PER); for (let k = 0; k < M; k++) for (let i = 2; i < M; i++) { const d = (col(i - 2, k) - 4 * col(i - 1, k) + 6 * col(i, k) - 4 * col(i + 1, k) + col(i + 2, k)) / 16; s2 += d * d; m++; } return Math.sqrt(s2 / m); };
  let next = EVERY, fastest = 0;
  for (let s = 1; s <= Math.round(T * DT); s++) {
    sim.step(1 / DT);
    for (let ax = 0; ax < 3; ax++) for (let c = 0; c < sim.n; c++) if (sim.K[ax][c]) fastest = Math.max(fastest, Math.abs(sim.W[ax][c]) * dx);
    if (s / DT >= next - 1e-9) { const e = sim.energy(); out.push(`${(s / DT).toFixed(2)} s ${((e.ke2 + e.pe - rest) / free).toFixed(4)} (kinetic ${(e.ke2 / free).toFixed(3)}, sawtooth ${saw().toFixed(4)})`); next += EVERY; if (!Number.isFinite(e.ke2)) break; }
  }
  const e1 = sim.energy();
  console.log(`${name}, ${NX}x${NY}x${NZ}: ${out.join(', ')}; volume ${(e1.vol / e0.vol - 1).toExponential(1)}, clipped ${(sim.clipped * dx ** 3 / e0.vol).toExponential(1)}, fastest face ${fastest.toFixed(2)} m/s, ${sim.steps} parts, ${(sim.iters / sim.steps).toFixed(0)} iterations a part, orphans ${sim.orphans}, ${((performance.now() - t0) / 1000).toFixed(0)} s`);
}
