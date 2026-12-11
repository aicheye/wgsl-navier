// A slab of water in free fall with a ripple on its top face that varies
// along x and z. In the frame of the slab nothing restores the ripple and
// nothing drives it: its amplitude must stay what it was. Prints the
// amplitude over its first value as the slab falls --FALL cells.
//   node v2/lab/fall3d.mjs [--WAVES=4,8,16 --AMP=0.05 --DT=240 --FALL=20 --N=16]
import { Links3D } from './links3d.mjs';
const flags = Object.fromEntries(process.argv.slice(2).map((a) => a.replace(/^--/, '').split('=')));
const NX = +(flags.N || 16), NZ = NX, NY = 64, dx = 0.01875, AMP = +(flags.AMP || 0.05), DT = +(flags.DT || 240), FALL = +(flags.FALL || 20), G = 9.81;
for (const per of (flags.WAVES || '4,8,16').split(',').map(Number)) {
  const sim = new Links3D({ nx: NX, ny: NY, nz: NZ, dx, ...(flags.SET ? JSON.parse(flags.SET) : {}) });
  const k = 2 * Math.PI / per, bottom = 40.3, top = 52.6, mean = (i) => (Math.sin(k * (i + 1)) - Math.sin(k * i)) / k;
  const at = (i, j, kk) => i + NX * (j + NY * kk);
  for (let kk = 0; kk < NZ; kk++) for (let j = 0; j < NY; j++) for (let i = 0; i < NX; i++) sim.f[at(i, j, kk)] = Math.min(1, Math.max(0, top + AMP * mean(i) * mean(kk) - j)) - Math.min(1, Math.max(0, bottom - j));
  const amp = () => { let a = 0; for (let kk = 0; kk < NZ; kk++) for (let i = 0; i < NX; i++) { let col = 0; for (let j = 0; j < NY; j++) col += sim.f[at(i, j, kk)]; a += col * Math.cos(k * (i + 0.5)) * Math.cos(k * (kk + 0.5)); } return a * 4 / (NX * NZ); };
  const a0 = amp(), e0 = sim.energy(), out = [];
  const T = Math.sqrt(2 * FALL * dx / G), N = Math.round(T * DT), t0 = performance.now();
  for (let s = 1; s <= N; s++) { sim.step(1 / DT); if (s % Math.max(1, Math.round(N / 8)) === 0) out.push((amp() / a0).toFixed(3)); if (!Number.isFinite(sim.energy().ke2)) { out.push('not finite'); break; } }
  const e1 = sim.energy();
  console.log(`${per} cells per wavelength along x and along z, ripple of ${AMP} cells: amplitude / first ${out.join(' ')}; energy ${((e1.ke2 + e1.pe) / e0.pe).toFixed(5)}, volume ${(e1.vol / e0.vol - 1).toExponential(1)}, orphans ${sim.orphans}, ${sim.steps} parts, ${(performance.now() - t0).toFixed(0)} ms`);
}
