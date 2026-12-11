// A ball of water thrown through the air: its centre of mass against the
// parabola, the mean velocity of its water against free flight, and its
// volume, for balls from under a cell to several cells.
//   node v2/lab/drop3d.mjs [--R=0.8,1.5,3,5 --U=1 --V=1.5 --W=0.5 --T=0.2 --DT=240 --SET={...}]
import { Links3D } from './links3d.mjs';
const flags = Object.fromEntries(process.argv.slice(2).map((a) => a.replace(/^--/, '').split('=')));
const NX = 56, NY = 44, NZ = 36, dx = 0.01, G = 9.81, U = +(flags.U ?? 1), V = +(flags.V ?? 1.5), W = +(flags.W ?? 0.5), T = +(flags.T || 0.2), DT = +(flags.DT || 240);
for (const R of (flags.R || '0.8,1.5,3,5').split(',').map(Number)) {
  const sim = new Links3D({ nx: NX, ny: NY, nz: NZ, dx, ...(flags.SET ? JSON.parse(flags.SET) : {}) });
  const x0 = 14.3, y0 = 14.7, z0 = 12.4, S = 6, at = (i, j, k) => i + NX * (j + NY * k);
  for (let k = 0; k < NZ; k++) for (let j = 0; j < NY; j++) for (let i = 0; i < NX; i++) {
    if (Math.hypot(i + 0.5 - x0, j + 0.5 - y0, k + 0.5 - z0) > R + 1) continue;
    let in_ = 0;
    for (let c = 0; c < S; c++) for (let b = 0; b < S; b++) for (let a = 0; a < S; a++) if ((i + (a + 0.5) / S - x0) ** 2 + (j + (b + 0.5) / S - y0) ** 2 + (k + (c + 0.5) / S - z0) ** 2 < R * R) in_++;
    sim.f[at(i, j, k)] = in_ / S ** 3;
  }
  const centre = () => { let m = 0, sx = 0, sy = 0, sz = 0; for (let k = 0; k < NZ; k++) for (let j = 0; j < NY; j++) for (let i = 0; i < NX; i++) { const v = sim.f[at(i, j, k)]; if (!v) continue; m += v; sx += v * (i + 0.5); sy += v * (j + 0.5); sz += v * (k + 0.5); } return [sx / m, sy / m, sz / m, m]; };
  const [cx, cy, cz, m0] = centre();
  sim.launch(U, V, W);
  const e0 = sim.energy(), t0 = performance.now();
  let worst = 0;
  for (let s = 1; s <= Math.round(T * DT); s++) {
    sim.step(1 / DT);
    const t = s / DT, [x, y, z] = centre();
    worst = Math.max(worst, Math.hypot(x - (cx + U * t / dx), y - (cy + (V * t - 0.5 * G * t * t) / dx), z - (cz + W * t / dx)));
    if (!Number.isFinite(x)) break;
  }
  const [x, y, z, m] = centre(), e = sim.energy();
  let mu = 0, mv = 0, mw = 0; for (let c = 0; c < sim.n; c++) { const v = sim.f[c]; mu += v * sim.u[0][c]; mv += v * sim.u[1][c]; mw += v * sim.u[2][c]; }
  const off = Math.hypot(mu / m * dx - U, mv / m * dx - (V - G * T), mw / m * dx - W) / Math.hypot(U, V, W);
  let cells = 0, top = 0; for (let c = 0; c < sim.n; c++) if (sim.f[c] > 0) { cells++; top = Math.max(top, sim.f[c]); }
  console.log(`radius ${R} cells: centre off the parabola by at most ${worst.toFixed(3)} cells over ${Math.hypot(x - cx, y - cy, z - cz).toFixed(1)} cells of flight; volume ${(m / m0 - 1).toExponential(1)}; mean velocity off free flight by ${off.toExponential(1)} of the launch speed; ${cells} cells hold water (fullest ${top.toFixed(2)}), free share ${(e.free / e.vol).toFixed(2)}, ${sim.steps} parts, orphans ${sim.orphans}, bodies ${sim.bodies}, ${((performance.now() - t0) / 1000).toFixed(0)} s`);
}
