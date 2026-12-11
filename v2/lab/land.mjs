// A disc of water thrown into a pool at rest.
// 1. Momentum: until the motion reaches the side walls nothing pushes the
//    water sideways, so the horizontal momentum of all the water stays
//    that of the disc.
// 2. Grid: the same disc on finer grids (--PER cells per 10 mm). On the
//    coarse grid it is free water that lands on the surface, on the fine
//    grids it is a body with a potential that merges with the pool. The
//    kinetic energy left in the water is printed against the disc's.
//   node v2/lab/land.mjs [--R=0.8,1.2,3 --PER=1 --U=1 --V=-1 --T=0.12 --DT=240 --SET={...}]
// R is in units of 10 mm.
import { Links2D } from './links2d.mjs';
const flags = Object.fromEntries(process.argv.slice(2).map((a) => a.replace(/^--/, '').split('=')));
const U = +(flags.U ?? 1), V = +(flags.V ?? -1), T = +(flags.T || 0.12), DT = +(flags.DT || 240);
for (const PER of (flags.PER || '1').split(',').map(Number)) for (const R0 of (flags.R || '0.8,1.2,3').split(',').map(Number)) {
  const NX = 128 * PER, NY = 40 * PER, dx = 0.01 / PER, POOL = 12 * PER, R = R0 * PER;
  const sim = new Links2D({ nx: NX, ny: NY, dx, ...(flags.SET ? JSON.parse(flags.SET) : {}) });
  const x0 = 52.3 * PER, y0 = POOL + R + 3.2 * PER, S = 8;
  for (let j = 0; j < NY; j++) for (let i = 0; i < NX; i++) {
    let in_ = 0;
    for (let b = 0; b < S; b++) for (let a = 0; a < S; a++) if ((i + (a + 0.5) / S - x0) ** 2 + (j + (b + 0.5) / S - y0) ** 2 < R * R) in_++;
    sim.f[i + NX * j] = j < POOL ? 1 : in_ / (S * S);
  }
  sim.launch(U, V, POOL + 1.5 * PER);
  const e0 = sim.energy(), mom = [], kin = [];
  for (let s = 1; s <= Math.round(T * DT); s++) {
    sim.step(1 / DT);
    if (s % Math.round(0.02 * DT) === 0) { const e = sim.energy(); mom.push(`${(s / DT).toFixed(2)} s ${(e.px / e0.px).toFixed(3)}`); kin.push(`${(s / DT).toFixed(2)} s ${(e.ke2 / e0.ke2).toFixed(3)}`); if (!Number.isFinite(e.ke2)) break; }
  }
  const e = sim.energy();
  console.log(`radius ${(R0 * 10).toFixed(0)} mm, ${R} cells:${U ? ` horizontal momentum / first ${mom.join(', ')};` : ''} kinetic energy / first ${kin.join(', ')}; energy ${((e.ke2 + e.pe) / (e0.ke2 + e0.pe)).toFixed(4)}, volume ${(e.vol / e0.vol - 1).toExponential(1)}, clipped ${((sim.clipped || 0) * dx * dx / e0.vol).toExponential(1)}, ${sim.steps} parts, orphans ${sim.orphans || 0}, landed ${(sim.landed || 0).toFixed(2)} cells, pairs of bodies matched ${sim.matched || 0}`);
}
