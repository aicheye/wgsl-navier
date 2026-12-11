// Water at rest in a box at an angle to gravity. The surface is the plane
// across gravity, which crosses the grid as a staircase, and nothing moves.
// Prints the largest face velocity of the solve over sqrt(g dx), and the
// sawtooth on the surface: the rms of the fourth difference of the column
// heights over 16, in cells.
//   node v2/lab/tilt.mjs [--SLOPE=0,0.25,0.5,1 --N=64 --T=0.5 --DT=240 --SEED=0 --SET={...}]
// --SEED adds a sawtooth of that many cells to the heights at the start.
import { Links2D } from './links2d.mjs';
import { Links3D } from './links3d.mjs';
const flags = Object.fromEntries(process.argv.slice(2).map((a) => a.replace(/^--/, '').split('=')));
const N = +(flags.N || 64), NX = N, NY = N, dx = 0.6 / N, G = 9.81, T = +(flags.T || 0.5), DT = +(flags.DT || 240), SEED = +(flags.SEED || 0);
for (const slope of (flags.SLOPE || '0,0.25,0.5,1').split(',').map(Number)) {
  // the surface y = h0 - slope x is level under gravity (-g slope, -g) / hypot
  const l = Math.hypot(1, slope), sim = new Links2D({ nx: NX, ny: NY, dx, g: G / l, gx: G * slope / l, free: false, ...(flags.SET ? JSON.parse(flags.SET) : {}) });
  const h0 = 0.5 * NY + 0.5 * slope * NX + 0.137;
  // the exact share of each cell under the line slope x + y = h0, plus the seed
  for (let j = 0; j < NY; j++) for (let i = 0; i < NX; i++) sim.f[i + NX * j] = Math.min(1, Math.max(0, Links3D.vol(slope, 1, 0, h0 - slope * i - j) + (SEED && sim.f[i + NX * j] === 0 ? 0 : 0)));
  if (SEED) for (let i = 0; i < NX; i++) { let top = 0; for (let j = 0; j < NY; j++) if (sim.f[i + NX * j] > 0) top = j; const c = i + NX * top; sim.f[c] = Math.min(1, Math.max(0, sim.f[c] + SEED * (i & 1 ? 1 : -1))); }
  const h = (i) => { let col = 0; for (let j = 0; j < NY; j++) col += sim.f[i + NX * j]; return col; };
  const read = () => {
    let s = 0, m = 0, top = 0;
    for (let i = 4; i < NX - 4; i++) { const d = (h(i - 2) - 4 * h(i - 1) + 6 * h(i) - 4 * h(i + 1) + h(i + 2)) / 16; s += d * d; m++; }
    for (let c = 0; c < NX * NY; c++) { if (sim.KU[c] === 1) top = Math.max(top, Math.abs(sim.FU[c])); if (sim.KV[c] === 1) top = Math.max(top, Math.abs(sim.FV[c])); }
    return `${Math.sqrt(s / m).toExponential(1)} (${(top * dx / Math.sqrt(G * dx)).toExponential(1)})`;
  };
  sim.start();
  const out = [`0 s ${read()}`], every = Math.round(T * DT / 5);
  for (let s = 1; s <= Math.round(T * DT); s++) { sim.step(1 / DT); if (s % every === 0) out.push(`${(s / DT).toFixed(2)} s ${read()}`); if (!Number.isFinite(sim.energy().ke)) { out.push('not finite'); break; } }
  console.log(`slope ${slope}, ${NX}x${NY}: sawtooth in cells (fastest face / sqrt(g dx)) at ${out.join(', ')}; ${sim.steps} parts`);
}
