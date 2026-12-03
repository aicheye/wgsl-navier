// Score dam-break runs of tools/f-dambreak.js against the surge-front
// positions that Martin and Moyce measured (Phil. Trans. R. Soc. A 244 (1952)
// 312) for a column twice as tall as it is long (n^2 = 2), of length
// a = 1.125 in and a = 2.25 in. The numbers are read from the public file
// pysph/examples/db_exp_data.py of PySPH (github.com/pypr/pysph), where they
// were taken from the paper's Figure 3: T = t sqrt(2 g / a) against Z = z / a.
// Without viscosity and surface tension the flow has no scale, so one run
// stands for both columns.
//
// usage: node tools/dambreak-score.mjs <db_exp_data.py> <run.txt> [...]
//   prints, per run, the RMS and largest difference of Z at the measured
//   times, for each column and for both together.
import fs from 'node:fs';

const [dataFile, ...runs] = process.argv.slice(2);
if (!dataFile || !runs.length) { console.error('usage: node tools/dambreak-score.mjs <db_exp_data.py> <run.txt> [...]'); process.exit(1); }
const text = fs.readFileSync(dataFile, 'utf8');
const table = (name) => {
  const m = text.match(new RegExp(`^${name}\\s*=\\s*u?"""([\\s\\S]*?)"""`, 'm'));
  if (!m) throw new Error(`no table ${name} in ${dataFile}`);
  return m[1].split('\n').map((l) => l.trim().split(/\s+/).map(Number)).filter((r) => r.length === 2 && r.every(Number.isFinite));
};
const sets = [['a = 1.125 in', table('mm_data_1')], ['a = 2.25 in', table('mm_data_2')]];
const G = 9.81;

for (const file of runs) {
  const out = fs.readFileSync(file, 'utf8');
  const head = out.match(/^grid .*$/m), wall = out.match(/^wall .*$/m), col = out.match(/column ([0-9.]+)x([0-9.]+) m/);
  if (!head || !wall || !col || !out.includes('SERIES\n')) { console.log(`${file}: not a complete run`); continue; }
  const a = +col[1], s = Math.sqrt(2 * G / a);
  const rows = out.split('SERIES\n')[1].trim().split('\n').map((l) => l.split(' ').map(Number));
  // Z at dimensionless time T, by linear interpolation of the run's series.
  const at = (T) => {
    const t = T / s, i = rows.findIndex((r) => r[0] >= t);
    if (i < 1) return NaN;
    const [t0, z0] = rows[i - 1], [t1, z1] = rows[i];
    return (z0 + (z1 - z0) * (t - t0) / (t1 - t0)) / a;
  };
  const stat = (d) => `rms ${Math.sqrt(d.reduce((x, v) => x + v * v, 0) / d.length).toFixed(3)} max ${Math.max(...d.map(Math.abs)).toFixed(3)} mean ${(d.reduce((x, v) => x + v, 0) / d.length).toFixed(3)} (${d.length} points)`;
  const all = [];
  let line = '';
  for (const [name, set] of sets) {
    const d = set.map(([T, Z]) => at(T) - Z).filter((v) => v === v);
    all.push(...d);
    line += `  ${name}: ${stat(d)}`;
  }
  console.log(`${head[0]}; ${wall[0]}`);
  console.log(`  front Z - measured Z, both columns: ${stat(all)}\n${line}`);
}
