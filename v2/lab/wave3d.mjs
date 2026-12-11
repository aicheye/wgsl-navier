// Standing wave in a box in three dimensions: period against the linear
// dispersion relation, and for a wave along x against the third-order
// period, and the amplitude kept. The box is that of `tools/f-slosh.js
// --Q=low`: cells of 18.75 mm, water 0.36 m deep, 64 cells long. A mode is
// m (half waves along x) or m:p (and p half waves along z).
//   node v2/lab/wave3d.mjs [--MODES=8,8:8 --NX=64 --NZ=4 --AK=0.1 --DT=120 --PERIODS=6.2]
import { Links3D } from './links3d.mjs';
const flags = Object.fromEntries(process.argv.slice(2).map((a) => a.replace(/^--/, '').split('=')));
const NX = +(flags.NX || 64), NY = +(flags.NY || NX / 2), NZ = +(flags.NZ || 4), L = 1.2, dx = L / NX, LZ = NZ * dx, h = 0.36, AK = +(flags.AK || 0.1), DT = +(flags.DT || 120);
for (const mode of (flags.MODES || '8').split(',')) {
  const [mx, mz = 0] = mode.split(':').map(Number);
  const kx = mx * Math.PI / L, kz = mz * Math.PI / LZ, k = Math.hypot(kx, kz), amp = AK / k, T = 2 * Math.PI / Math.sqrt(9.81 * k * Math.tanh(k * h));
  const sim = new Links3D({ nx: NX, ny: NY, nz: NZ, dx, ...(flags.SET ? JSON.parse(flags.SET) : {}) });
  // the mean over a cell of cos(q x), for q = 0 too
  const mean = (q, i) => q > 0 ? (Math.sin(q * (i + 1) * dx) - Math.sin(q * i * dx)) / (q * dx) : 1;
  const at = (i, j, kk) => i + NX * (j + NY * kk);
  for (let kk = 0; kk < NZ; kk++) for (let j = 0; j < NY; j++) for (let i = 0; i < NX; i++) sim.f[at(i, j, kk)] = Math.min(1, Math.max(0, (h + amp * mean(kx, i) * mean(kz, kk)) / dx - j));
  const e0 = sim.energy(), free0 = e0.pe - 0.5 * 9.81 * e0.vol * e0.vol / (L * LZ);
  const series = [], N = Math.round(+(flags.PERIODS || 6.2) * T * DT);
  const t0 = performance.now();
  let spread = 0;
  for (let s = 0; s <= N; s++) {
    let a = 0;
    for (let kk = 0; kk < NZ; kk++) for (let i = 0; i < NX; i++) { let col = 0; for (let j = 0; j < NY; j++) col += sim.f[at(i, j, kk)]; a += (col * dx - h) * Math.cos(kx * (i + 0.5) * dx) * Math.cos(kz * (kk + 0.5) * dx); }
    series.push(a * 2 / NX * (mz ? 2 : 1) / NZ);
    sim.step(1 / DT);
  }
  // how far the columns of one x differ along z, for a wave along x
  if (!mz) for (let i = 0; i < NX; i++) { let lo = Infinity, hi = -Infinity; for (let kk = 0; kk < NZ; kk++) { let col = 0; for (let j = 0; j < NY; j++) col += sim.f[at(i, j, kk)]; lo = Math.min(lo, col); hi = Math.max(hi, col); } spread = Math.max(spread, hi - lo); }
  const ms = performance.now() - t0;
  const zc = [];
  for (let i = 1; i < series.length; i++) if ((series[i - 1] > 0) !== (series[i] > 0)) zc.push((i - 1 + series[i - 1] / (series[i - 1] - series[i])) / DT);
  const per = []; for (let i = 2; i < zc.length; i++) per.push(zc[i] - zc[i - 2]);
  const peaks = []; for (let i = 1; i < series.length - 1; i++) if (Math.abs(series[i]) > Math.abs(series[i - 1]) && Math.abs(series[i]) >= Math.abs(series[i + 1])) peaks.push(+(Math.abs(series[i]) / Math.abs(series[0])).toFixed(3));
  const mp = per.reduce((a, v) => a + v, 0) / per.length, e1 = sim.energy();
  const th = Math.tanh(k * h), T3 = T / (1 + AK * AK / 64 * (9 / th ** 4 - 12 / th ** 2 - 3 - 2 * th * th));
  console.log(`mode ${mode}, ${NX}x${NY}x${NZ}, ${(2 * Math.PI / k / dx).toFixed(1)} cells per wavelength, amplitude ${(amp / dx).toFixed(2)} cells: period ${mp.toFixed(4)} s against ${T.toFixed(4)} linear (${(100 * (mp / T - 1)).toFixed(2)}%)${mz ? '' : `, ${T3.toFixed(4)} third order (${(100 * (mp / T3 - 1)).toFixed(2)}%)`}`);
  console.log(`  peaks / initial: ${peaks.join(' ')}`);
  console.log(`  energy / first ${((e1.ke2 + e1.pe - e0.pe + free0) / free0).toFixed(4)}, volume ${(e1.vol / e0.vol - 1).toExponential(1)}, clipped ${sim.clipped.toExponential(1)} cells, orphans ${sim.orphans}${mz ? '' : `, columns differ along z by ${spread.toExponential(1)} cells`}, ${sim.steps} parts, ${(sim.iters / sim.steps).toFixed(1)} iterations a part, ${sim.cells} cells solved, ${ms.toFixed(0)} ms`);
}
