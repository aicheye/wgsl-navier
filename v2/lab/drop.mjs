// A disc of water thrown through the air: its centre of mass against the
// parabola, and its volume, for discs from under a cell to several cells.
//   node v2/lab/drop.mjs [--R=0.4,0.8,1.5,3,6 --U=1 --V=1.5 --T=0.25 --DT=240 --SET={...}]
import { Links2D } from './links2d.mjs';
const flags = Object.fromEntries(process.argv.slice(2).map((a) => a.replace(/^--/, '').split('=')));
const NX = 96, NY = 64, dx = 0.01, G = 9.81, U = +(flags.U ?? 1), V = +(flags.V ?? 1.5), T = +(flags.T || 0.25), DT = +(flags.DT || 240);
for (const R of (flags.R || '0.4,0.8,1.5,3,6').split(',').map(Number)) {
  const sim = new Links2D({ nx: NX, ny: NY, dx, ...(flags.SET ? JSON.parse(flags.SET) : {}) });
  const x0 = 20.3, y0 = 20.7, S = 8;
  for (let j = 0; j < NY; j++) for (let i = 0; i < NX; i++) {
    let in_ = 0;
    for (let b = 0; b < S; b++) for (let a = 0; a < S; a++) if ((i + (a + 0.5) / S - x0) ** 2 + (j + (b + 0.5) / S - y0) ** 2 < R * R) in_++;
    sim.f[i + NX * j] = in_ / (S * S);
  }
  const centre = () => { let m = 0, sx = 0, sy = 0; for (let j = 0; j < NY; j++) for (let i = 0; i < NX; i++) { const v = sim.f[i + NX * j]; m += v; sx += v * (i + 0.5); sy += v * (j + 0.5); } return [sx / m, sy / m, m]; };
  const [cx, cy, m0] = centre();
  sim.launch(U, V);
  const e0 = sim.energy();
  let worst = 0;
  for (let s = 1; s <= Math.round(T * DT); s++) {
    sim.step(1 / DT);
    const t = s / DT, [x, y] = centre();
    worst = Math.max(worst, Math.hypot(x - (cx + U * t / dx), y - (cy + (V * t - 0.5 * G * t * t) / dx)));
    if (!Number.isFinite(x)) break;
  }
  const [x, y, m] = centre(), e = sim.energy();
  let cells = 0, top = 0; for (let c = 0; c < sim.n; c++) if (sim.f[c] > 0) { cells++; top = Math.max(top, sim.f[c]); }
  console.log(`radius ${R} cells: centre off the parabola by at most ${worst.toFixed(3)} cells over ${(Math.hypot(x - cx, y - cy)).toFixed(1)} cells of flight; volume ${(m / m0 - 1).toExponential(1)}; energy ${((e.ke + e.pe) / (e0.ke + e0.pe)).toFixed(4)}; ${cells} cells hold water (fullest ${top.toFixed(2)}), free share ${(e.free / e.vol).toFixed(2)}, clipped ${((sim.clipped || 0) / m0).toExponential(1)}, ${sim.steps} parts, orphans ${sim.orphans || 0}, landed ${(sim.landed || 0).toFixed(2)} cells`);
}
