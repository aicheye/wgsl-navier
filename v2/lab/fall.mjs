// A slab of water in free fall with a ripple on its top face. Without
// gravity in the frame of the slab nothing restores the ripple and nothing
// drives it: its amplitude must stay what it was. Prints the amplitude of
// the ripple, over its first value, as the slab falls --FALL cells.
//   node v2/lab/fall.mjs [--WAVES=4,8,16 --AMP=0.05 --DT=240 --FALL=20]
import { Luke2D } from './luke2d.mjs';
import { Links2D } from './links2d.mjs';
const flags = Object.fromEntries(process.argv.slice(2).map((a) => a.replace(/^--/, '').split('=')));
const NX = 32, NY = 64, dx = 0.01875, AMP = +(flags.AMP || 0.05), DT = +(flags.DT || 240), FALL = +(flags.FALL || 20), G = 9.81;
for (const per of (flags.WAVES || '4,8,16').split(',').map(Number)) {
  const sim = new (flags.SCHEME === 'luke' ? Luke2D : Links2D)({ nx: NX, ny: NY, dx, ...(flags.SET ? JSON.parse(flags.SET) : {}) });
  const k = 2 * Math.PI / per, bottom = 40.3, top = 52.6;
  for (let j = 0; j < NY; j++) for (let i = 0; i < NX; i++) {
    const eta = top + AMP * (Math.sin(k * (i + 1)) - Math.sin(k * i)) / k;
    sim.f[i + NX * j] = Math.min(1, Math.max(0, eta - j)) - Math.min(1, Math.max(0, bottom - j));
  }
  const amp = () => { let a = 0; for (let i = 0; i < NX; i++) { let col = 0; for (let j = 0; j < NY; j++) col += sim.f[i + NX * j]; a += col * Math.cos(k * (i + 0.5)); } return a * 2 / NX; };
  const a0 = amp(), e0 = sim.energy(), out = [];
  const T = Math.sqrt(2 * FALL * dx / G), N = Math.round(T * DT);
  for (let s = 1; s <= N; s++) { sim.step(1 / DT); if (s % Math.max(1, Math.round(N / 8)) === 0) out.push((amp() / a0).toFixed(3)); if (!Number.isFinite(sim.energy().ke)) { out.push('not finite'); break; } }
  const e1 = sim.energy();
  console.log(`${per} cells per wavelength, ripple of ${AMP} cells: amplitude / first ${out.join(' ')}; energy ${((e1.ke + e1.pe) / e0.pe).toFixed(5)}, volume ${(e1.vol / e0.vol - 1).toExponential(1)}, ${sim.steps} parts`);
}
