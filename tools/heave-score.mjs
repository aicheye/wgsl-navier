// Score heave decay runs against the public benchmark of Kramer et al.,
// Energies 14 (2021) 269, with the same measure for every model: the
// deviation from the mean of the measured heave, in percent of the drop
// height, at every sample of the experiment with 0 < t/Te0 < 8.
//
// usage: node tools/heave-score.mjs <Datafile> <prefix>
//   Datafile: the unpacked supplementary dataset of the paper
//             (https://www.mdpi.com/1996-1073/14/2/269/s1), which holds
//             "Experimental results" and "Numerical results".
//   prefix:   runs of tools/f-heave.js saved as <prefix>-01D.txt,
//             <prefix>-03D.txt and <prefix>-05D.txt.
import fs from 'node:fs';
import path from 'node:path';

const [root, prefix] = process.argv.slice(2);
if (!root) { console.error('usage: node tools/heave-score.mjs <Datafile> [prefix]'); process.exit(1); }
const TE0 = 0.76, D = 0.3;

// Rows of numbers; columns a and b.
const load = (file, a = 0, b = 1) => fs.readFileSync(file, 'latin1').split('\n')
  .map((ln) => ln.trim().split(/\s+/).map(Number))
  .filter((p) => p.length > Math.max(a, b) && Number.isFinite(p[a]) && Number.isFinite(p[b]))
  .map((p) => [p[a], p[b]]);
// Linear interpolation in a series sorted by time.
const at = (s, t) => {
  let lo = 0, hi = s.length - 1;
  if (t <= s[0][0]) return s[0][1];
  if (t >= s[hi][0]) return s[hi][1];
  while (hi - lo > 1) { const m = (lo + hi) >> 1; if (s[m][0] <= t) lo = m; else hi = m; }
  const [t0, v0] = s[lo], [t1, v1] = s[hi];
  return t1 > t0 ? v0 + (v1 - v0) * (t - t0) / (t1 - t0) : v0;
};
// model and exp hold (t / Te0, x / H0).
const score = (model, exp, lo = 0, hi = 8) => {
  const d = exp.filter(([t]) => t > lo && t < hi && t <= model.at(-1)[0]).map(([t, v]) => at(model, t) - v);
  return { rms: Math.sqrt(d.reduce((a, x) => a + x * x, 0) / d.length), max: Math.max(...d.map(Math.abs)), end: model.at(-1)[0] };
};
const turning = (s) => {
  const out = [];
  for (let i = 1; i < s.length - 1; i++) {
    if ((s[i][1] - s[i - 1][1]) * (s[i + 1][1] - s[i][1]) <= 0 && Math.abs(s[i][1]) > 0.01 && s[i][0] > 0.1 && (!out.length || s[i][0] - out.at(-1)[0] > 0.2)) out.push(s[i]);
  }
  return out.slice(0, 10).map(([t, v]) => `${t.toFixed(3)}:${v >= 0 ? '+' : ''}${v.toFixed(3)}`).join(' ');
};

for (const [name, h] of [['01D', 0.1], ['03D', 0.3], ['05D', 0.5]]) {
  const H0 = h * D;
  const expFile = path.join(root, 'Experimental results', `${name}_CI95_Normalized.txt`);
  const exp = load(expFile), upper = load(expFile, 0, 3);
  const half = upper.reduce((a, [, u], i) => a + u - exp[i][1], 0) / exp.length;
  console.log(`drop ${h} D (H0 = ${H0 * 1000} mm). Experiment: 95% confidence half width ${(100 * half).toFixed(2)}% of H0`);
  const rows = [];
  const dir = path.join(root, 'Numerical results');
  for (const m of fs.readdirSync(dir).sort()) {
    const f = path.join(dir, m, `${name}_${m}.txt`);
    if (fs.existsSync(f)) rows.push({ name: m, ...score(load(f).map(([t, x]) => [t / TE0, x / H0]), exp) });
  }
  let own = null;
  if (prefix && fs.existsSync(`${prefix}-${name}.txt`)) {
    const text = fs.readFileSync(`${prefix}-${name}.txt`, 'latin1');
    own = load(`${prefix}-${name}.txt`).map(([t, x]) => [t / TE0, x / H0]);
    rows.push({ name: 'this solver', ...score(own, exp), note: (text.match(/^grid .*$/m) || [''])[0] + '; ' + (text.match(/^wall [0-9.]+ s for [0-9]+ steps/m) || [''])[0] });
  }
  rows.sort((a, b) => a.rms - b.rms);
  for (const r of rows) console.log(`  ${r.name.padEnd(12)} rms ${(100 * r.rms).toFixed(2).padStart(5)}%  max ${(100 * r.max).toFixed(2).padStart(5)}%  (series to t/Te0 = ${r.end.toFixed(1)})${r.note ? '  ' + r.note : ''}`);
  console.log(`  turning points t/Te0 : x/H0\n    experiment  ${turning(exp.filter(([t]) => t > 0))}`);
  if (own) console.log(`    this solver ${turning(own)}`);
}
