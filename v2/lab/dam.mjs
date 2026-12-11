// Dam break of Martin and Moyce (1952): a column a long and 2a tall at rest
// against the wall x = 0 collapses on a dry floor. Front position Z = z / a
// at the measured times T = t sqrt(2 g / a), and the water's energy over
// its potential energy at the start (1 without viscosity until water meets
// water or a wall at speed). The grid is that of the v1 runs in the README:
// 20 cells per a, 320 x 64 cells.
//   node v2/lab/dam.mjs [--PER=20 --DT=240 --T=0.6 --PIC=0.2,0.4 --SET={...}]
import fs from 'node:fs';
import { Luke2D } from './luke2d.mjs';
import { Links2D } from './links2d.mjs';
const flags = Object.fromEntries(process.argv.slice(2).map((a) => a.replace(/^--/, '').split('=')));
const PER = +(flags.PER || 20), a = 0.05715, dx = a / PER, NX = 16 * PER, NY = Math.round(3.2 * PER), DT = +(flags.DT || 240), T = +(flags.T || 0.6), G = 9.81;
const sim = new (flags.SCHEME === 'luke' ? Luke2D : Links2D)({ nx: NX, ny: NY, dx, ...(flags.SET ? JSON.parse(flags.SET) : {}) });
for (let j = 0; j < 2 * PER; j++) for (let i = 0; i < PER; i++) sim.f[i + NX * j] = 1;
const pics = (flags.PIC || '').split(',').filter(Boolean).map(Number);
const picture = () => {
  const rows = [];
  for (let j = Math.min(NY, 3 * PER) - 2; j >= 0; j -= 2) {
    let s = '';
    for (let i = 0; i < Math.min(NX, 160); i++) { const v = 0.5 * (sim.f[i + NX * j] + sim.f[i + NX * (j + 1)]); s += v > 0.75 ? '#' : v > 0.4 ? '+' : v > 0.05 ? '.' : ' '; }
    rows.push(s.replace(/\s+$/, ''));
  }
  while (rows.length && !rows[0]) rows.shift();
  return rows.join('\n');
};
const e0 = sim.energy(), series = [];
const front = () => {
  let i = NX - 1; while (i >= 0 && sim.f[i] < 0.5) i--;
  if (i < 0) return 0;
  if (i === NX - 1) return NX * dx;
  return (i + 0.5 + (sim.f[i] - 0.5) / Math.max(sim.f[i] - sim.f[i + 1], 1e-12)) * dx;
};
const t0 = performance.now();
let worst = 0;
for (let s = 0; s <= Math.round(T * DT); s++) {
  const t = s / DT, e = sim.energy();
  series.push([t, front(), (e.ke + e.pe) / e0.pe, e.vol / e0.vol]);
  for (const p of pics) if (Math.abs(t - p) < 0.5 / DT) console.log(`t ${t.toFixed(3)} s\n${picture()}`);
  sim.step(1 / DT);
  if (!Number.isFinite(sim.energy().ke)) { console.log(`not finite after t ${t.toFixed(4)} s`); break; }
}
const ms = performance.now() - t0;
const at = (t, col) => { const i = series.findIndex((r) => r[0] >= t); if (i < 1) return NaN; const p = series[i - 1], q = series[i]; return p[col] + (q[col] - p[col]) * (t - p[0]) / (q[0] - p[0]); };
console.log(`${NX}x${NY} cells, ${PER} per a, steps of 1/${DT} s: ${sim.steps} parts, ${(sim.iters / sim.steps).toFixed(1)} iterations a part, ${(sim.work / sim.steps).toFixed(0)} cells solved a part, ${ms.toFixed(0)} ms, pairs of bodies matched ${sim.matched ?? sim.merges ?? 0}, orphans ${sim.orphans || 0}`);
console.log(`energy / initial potential at ${[0.1, 0.2, 0.3, 0.4, 0.5].map((t) => `${t} s ${at(t, 2).toFixed(4)}`).join(', ')}; volume ${(series[series.length - 1][3] - 1).toExponential(1)}`);
const file = flags.DATA || 'tools/out/data/db_exp_data.py';
if (fs.existsSync(file)) {
  const text = fs.readFileSync(file, 'utf8'), s = Math.sqrt(2 * G / a);
  const d = [];
  for (const name of ['mm_data_1', 'mm_data_2']) {
    const m = text.match(new RegExp(`^${name}\\s*=\\s*u?"""([\\s\\S]*?)"""`, 'm'));
    for (const r of m[1].split('\n').map((l) => l.trim().split(/\s+/).map(Number)).filter((r) => r.length === 2 && r.every(Number.isFinite))) { const v = at(r[0] / s, 1) / a - r[1]; if (v === v) d.push(v); }
  }
  console.log(`front Z - measured Z at ${d.length} times: rms ${Math.sqrt(d.reduce((x, v) => x + v * v, 0) / d.length).toFixed(3)}, mean ${(d.reduce((x, v) => x + v, 0) / d.length).toFixed(3)}`);
}
