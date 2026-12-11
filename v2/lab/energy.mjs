// Energy of water released from rest in a closed box, as the share of the
// energy that is free to move: (kinetic + potential - potential at rest) /
// (the same at the start). Without viscosity it stays 1 until water meets
// water at speed. Cases: a smooth hump on a layer, a column on a wet floor,
// a column on a dry floor.
//   node v2/lab/energy.mjs [--CASE=hump,wet,dry --PER=20 --T=0.3 --EVERY=0.03 --SET={...}]
import { Luke2D } from './luke2d.mjs';
import { Links2D } from './links2d.mjs';
const flags = Object.fromEntries(process.argv.slice(2).map((a) => a.replace(/^--/, '').split('=')));
const PER = +(flags.PER || 20), a = 0.05715, dx = a / PER, G = 9.81, T = +(flags.T || 0.3), EVERY = +(flags.EVERY || 0.03), DT = +(flags.DT || 240);
for (const name of (flags.CASE || 'hump,wet,dry').split(',')) {
  const NX = 8 * PER, NY = Math.round(3.2 * PER);
  const sim = new (flags.SCHEME === 'luke' ? Luke2D : Links2D)({ nx: NX, ny: NY, dx, ...(flags.SET ? JSON.parse(flags.SET) : {}) });
  for (let j = 0; j < NY; j++) for (let i = 0; i < NX; i++) {
    // The hump is the share of each cell under the curve, from 64 strips.
    // Columns filled flat to their mean height are a staircase, which
    // starts the surface with a sawtooth two cells long.
    if (name === 'hump') { let m = 0; for (let q = 0; q < 64; q++) m += Math.min(1, Math.max(0, 0.4 * PER + 1.6 * PER * Math.exp(-(((i + (q + 0.5) / 64) / PER) ** 2)) - j)) / 64; sim.f[i + NX * j] = m; continue; }
    const h = (i < PER ? 2 * PER : 0) + (name === 'wet' ? 0.2 * PER : 0);   // height of the water in column i, in cells
    sim.f[i + NX * j] = Math.min(1, Math.max(0, h - j));
  }
  const e0 = sim.energy(), rest = 0.5 * G * e0.vol * e0.vol / (NX * dx), free = e0.pe - rest;
  const out = [];
  let next = EVERY;
  for (let s = 1; s <= Math.round(T * DT); s++) {
    sim.step(1 / DT);
    if (s / DT >= next - 1e-9) { const e = sim.energy(); out.push(`${(s / DT).toFixed(2)} s ${((e.ke + e.pe - rest) / free).toFixed(4)} (kinetic ${(e.ke / free).toFixed(3)})`); next += EVERY; if (!Number.isFinite(e.ke)) break; }
  }
  const e1 = sim.energy();
  console.log(`${name}, ${NX}x${NY}: ${out.join(', ')}; volume ${(e1.vol / e0.vol - 1).toExponential(1)}, ${sim.steps} parts, orphans ${sim.orphans || 0}`);
}
