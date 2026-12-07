// Standing wave in a box: period against the linear dispersion relation and
// against the third-order period at the wave's amplitude, and
// the amplitude kept, against the number of cells in a wavelength. The box
// and the amplitudes are those of `tools/f-slosh.js --Q=low` (64 x 32 cells
// of 18.75 mm, water 0.36 m deep, steepness a k = 0.1 unless --AK).
//   node v2/lab/wave.mjs [--MODES=2,4,8,16,32 --AK=0.1 --DT=120 --PERIODS=6.2 --NX=64]
import { Luke2D } from './luke2d.mjs';
import { Links2D } from './links2d.mjs';
const flags = Object.fromEntries(process.argv.slice(2).map((a) => a.replace(/^--/, '').split('=')));
const NX = +(flags.NX || 64), NY = NX / 2, L = 1.2, dx = L / NX, h = 0.36, AK = +(flags.AK || 0.1), DT = +(flags.DT || 120);
for (const mode of (flags.MODES || '2,4,8,16,32').split(',').map(Number)) {
  const k = mode * Math.PI / L, amp = AK / k, T = 2 * Math.PI / Math.sqrt(9.81 * k * Math.tanh(k * h));
  const sim = new (flags.SCHEME === 'luke' ? Luke2D : Links2D)({ nx: NX, ny: NY, dx, ...(flags.SET ? JSON.parse(flags.SET) : {}) });
  for (let j = 0; j < NY; j++) for (let i = 0; i < NX; i++) {
    // The mean of the surface height over the cell's width.
    const x0 = i * dx, x1 = x0 + dx, eta = h + amp * (Math.sin(k * x1) - Math.sin(k * x0)) / (k * dx);
    sim.f[i + NX * j] = Math.min(1, Math.max(0, eta / dx - j));
  }
  const e0 = sim.energy();
  const series = [], N = Math.round(+(flags.PERIODS || 6.2) * T * DT);
  const t0 = performance.now();
  for (let s = 0; s <= N; s++) {
    let a = 0;
    for (let i = 0; i < NX; i++) { let col = 0; for (let j = 0; j < NY; j++) col += sim.f[i + NX * j]; a += (col * dx - h) * Math.cos(k * (i + 0.5) * dx); }
    series.push(a * 2 / NX);
    sim.step(1 / DT);
  }
  const ms = performance.now() - t0;
  const zc = [];
  for (let i = 1; i < series.length; i++) if ((series[i - 1] > 0) !== (series[i] > 0)) zc.push((i - 1 + series[i - 1] / (series[i - 1] - series[i])) / DT);
  const per = []; for (let i = 2; i < zc.length; i++) per.push(zc[i] - zc[i - 2]);
  const peaks = []; for (let i = 1; i < series.length - 1; i++) if (Math.abs(series[i]) > Math.abs(series[i - 1]) && Math.abs(series[i]) >= Math.abs(series[i + 1])) peaks.push(+(Math.abs(series[i]) / Math.abs(series[0])).toFixed(3));
  const mean = per.reduce((a, v) => a + v, 0) / per.length, e1 = sim.energy();
  // The period of a standing wave of finite amplitude, to third order
  // (Tadjbakhsh and Keller 1960): omega / omega0 = 1 + (a k)^2 / 64 *
  // (9 T^-4 - 12 T^-2 - 3 - 2 T^2), T = tanh(k h). In deep water -(a k)^2 / 8.
  const th = Math.tanh(k * h), T3 = T / (1 + AK * AK / 64 * (9 / th ** 4 - 12 / th ** 2 - 3 - 2 * th * th));
  console.log(`mode ${mode}, ${(2 * NX / mode).toFixed(0)} cells per wavelength, amplitude ${(amp / dx).toFixed(2)} cells: period ${mean.toFixed(4)} s against ${T.toFixed(4)} linear (${(100 * (mean / T - 1)).toFixed(2)}%), ${T3.toFixed(4)} third order (${(100 * (mean / T3 - 1)).toFixed(2)}%)`);
  console.log(`  peaks / initial: ${peaks.join(' ')}`);
  console.log(`  volume ${(e1.vol / e0.vol - 1).toExponential(1)}, clipped ${(sim.clipped || 0).toExponential(1)} cells, ${sim.steps} parts, ${(sim.iters / sim.steps).toFixed(1)} iterations a part, ${ms.toFixed(0)} ms`);
}
