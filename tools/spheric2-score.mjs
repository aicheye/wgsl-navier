// Score runs of tools/f-spheric2.js against the experiment of SPHERIC
// benchmark test 2 (Kleefsman et al. 2005).
//
// usage: node tools/spheric2-score.mjs <data.csv> <run.txt> [...] [--TMAX=6]
//   data.csv: the sheet "Experimental data" of test_case_2_exp_data.xls
//             (from https://www.spheric-sph.org/tests/test-02) saved as CSV:
//             Time (s), P1 to P8 (Pa), an empty column, H1 to H4 (m).
// Printed per run, for 0 < t < TMAX:
//   H1 to H4: RMS difference of the water depth, in mm
//   P1 to P8: the pressure impulse (the integral of the pressure over time,
//             Pa s) of the experiment and of the run, and their difference
//             in % of the experiment's. Amaro Jr et al. 2023 (arXiv
//             2306.01959, Table 2) score particle codes by this number at
//             P1, P2 and P3.
import fs from 'node:fs';

const args = process.argv.slice(2);
const [csv, ...runs] = args.filter((a) => !a.startsWith('--'));
const TMAX = +(args.find((a) => a.startsWith('--TMAX=')) || '--TMAX=6').slice(7);
if (!csv || !runs.length) { console.error('usage: node tools/spheric2-score.mjs <data.csv> <run.txt> [...] [--TMAX=6]'); process.exit(1); }
const exp = fs.readFileSync(csv, 'utf8').split('\n').slice(1).map((l) => l.split(',').map(Number)).filter((r) => r.length >= 14 && Number.isFinite(r[0]));
// Column k of rows as a series [t, v].
const series = (rows, k) => rows.map((r) => [r[0], r[k]]).filter(([, v]) => Number.isFinite(v));
const at = (s, t) => {
  if (t <= s[0][0]) return s[0][1];
  if (t >= s.at(-1)[0]) return s.at(-1)[1];
  let lo = 0, hi = s.length - 1;
  while (hi - lo > 1) { const m = (lo + hi) >> 1; if (s[m][0] <= t) lo = m; else hi = m; }
  const [t0, v0] = s[lo], [t1, v1] = s[hi];
  return t1 > t0 ? v0 + (v1 - v0) * (t - t0) / (t1 - t0) : v0;
};
// Trapezoid rule on [0, tmax].
const integral = (s, tmax) => {
  let sum = 0;
  for (let k = 1; k < s.length && s[k - 1][0] < tmax; k++) {
    const t1 = Math.min(s[k][0], tmax);
    sum += 0.5 * (s[k - 1][1] + at(s, t1)) * (t1 - s[k - 1][0]);
  }
  return sum;
};
const expP = Array.from({ length: 8 }, (_, k) => series(exp, 1 + k)), expH = Array.from({ length: 4 }, (_, k) => series(exp, 10 + k));
console.log(`experiment, impulse over 0 < t < ${TMAX} s, Pa s: ` + expP.map((s, k) => `P${k + 1} ${integral(s, TMAX).toFixed(0)}`).join(', '));
for (const file of runs) {
  const out = fs.readFileSync(file, 'utf8');
  const head = out.match(/^grid .*$/m), wall = out.match(/^wall .*$/m);
  if (!head || !wall || !out.includes('SERIES\n')) { console.log(`${file}: not a complete run`); continue; }
  const rows = out.split('SERIES\n')[1].trim().split('\n').map((l) => l.split(' ').map(Number));
  const tEnd = Math.min(TMAX, rows.at(-1)[0]);
  let line = '  depth RMS, mm:';
  for (let k = 0; k < 4; k++) {
    const own = series(rows, 1 + k);
    const d = expH[k].filter(([t]) => t > 0 && t < tEnd).map(([t, v]) => at(own, t) - v);
    line += ` H${k + 1} ${(1000 * Math.sqrt(d.reduce((a, v) => a + v * v, 0) / d.length)).toFixed(1)}`;
  }
  line += '\n  impulse, Pa s (difference from the experiment):';
  for (let k = 0; k < 8; k++) {
    const own = integral(series(rows, 5 + k), tEnd), ref = integral(expP[k], tEnd);
    line += ` P${k + 1} ${own.toFixed(0)} (${(100 * (own - ref) / ref).toFixed(1)}%)`;
  }
  console.log(`${head[0]}; ${wall[0]}${tEnd < TMAX ? `; scored to ${tEnd} s` : ''}\n${line}`);
}
