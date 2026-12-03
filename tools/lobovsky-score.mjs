// Score dam-break runs of tools/f-dambreak.js against the experiment of
// Lobovský, Botia-Vera, Castellana, Mas-Soler and Souto-Iglesias, J. Fluids
// Struct. 48 (2014) 407 (arXiv 1308.0115): a tank 1610 mm long, 600 mm tall
// and 150 mm wide, with water H = 300 mm deep behind a gate 600 mm from the
// end wall. The run that fits it:
//   node tools/fprobe.mjs tools/f-dambreak.js --L=1.61 --A=0.6 --H=0.3 --NX=352 --NY=160 --NZ=32 \
//     --DT=960 --T=1.45 --XH=0.3,0.865,1.114,1.3625 --YP=0.003,0.015,0.03,0.08
// (level probes H1 to H4 and pressure sensors 1 to 4 of the paper).
//
// usage: node tools/lobovsky-score.mjs <data_ASCII> <run.txt> [...]
//   data_ASCII: the directory of that name from
//               https://canal.etsin.upm.es/papers/lobovskyetaljfs2014/
// Everything is in the paper's units: time t sqrt(g / H), lengths over H,
// pressure over rho g H. The experiment's time starts when the gate starts
// to move; the run has no gate. Printed per run:
//   front: RMS difference of the front position while the measured front is
//          between 0.1 H and 3 H from the gate
//   H1 to H4: RMS difference of the water level from the mean of the
//          experiment's two repeats, for 0 < t* < TMAX (default 6: later the
//          two repeats differ by more than 0.1 H), and the RMS difference
//          between the two repeats over the same time
//   P1: RMS difference from the median of 100 repeats at sensor 1, and the
//          share of the time the run is inside the 2.5% to 97.5% band
import fs from 'node:fs';
import path from 'node:path';

const [dir, ...runs] = process.argv.slice(2).filter((a) => !a.startsWith('--'));
const TMAX = +(process.argv.find((a) => a.startsWith('--TMAX=')) || '--TMAX=6').slice(7);
if (!dir || !runs.length) { console.error('usage: node tools/lobovsky-score.mjs <data_ASCII> <run.txt> [...] [--TMAX=6]'); process.exit(1); }
const curve = (name) => fs.readFileSync(path.join(dir, name), 'latin1').split('\n')
  .map((l) => l.trim().split(/\s+/).map(Number)).filter((r) => r.length === 2 && r.every(Number.isFinite));
const at = (s, t) => {
  if (t <= s[0][0]) return s[0][1];
  if (t >= s.at(-1)[0]) return s.at(-1)[1];
  let lo = 0, hi = s.length - 1;
  while (hi - lo > 1) { const m = (lo + hi) >> 1; if (s[m][0] <= t) lo = m; else hi = m; }
  const [t0, v0] = s[lo], [t1, v1] = s[hi];
  return t1 > t0 ? v0 + (v1 - v0) * (t - t0) / (t1 - t0) : v0;
};
const rms = (d) => Math.sqrt(d.reduce((a, v) => a + v * v, 0) / d.length);
const front = curve('Fig12_01_ETSIN_Front_Dressler_Martin_2.dat');
// Level probes: the two repeats, where there are two.
const levels = [['H1', ['Fig16_WaterLevels_H1_2.dat']], ['H2', ['Fig16_WaterLevels_H2_4.dat', 'Fig16_WaterLevels_H2_3.dat']],
  ['H3', ['Fig16_WaterLevels_H3_4.dat', 'Fig16_WaterLevels_H3_3.dat']], ['H4', ['Fig16_WaterLevels_H4_5.dat', 'Fig16_WaterLevels_H4_4.dat']]]
  .map(([name, files]) => [name, files.map(curve)]);
const [pLow, pMed, pHigh] = ['2p5', '50', '97p5'].map((q) => curve(`Fig21_h30_sensor1_pressure_${q}percent.dat`));

console.log(`experiment: two repeats differ for 0 < t* < ${TMAX} by ` + levels.filter(([, c]) => c.length === 2)
  .map(([name, [a, b]]) => `${name} ${(100 * rms(a.filter(([t]) => t > 0 && t < TMAX).map(([t, v]) => v - at(b, t)))).toFixed(2)}`).join(', ') + ' % of H (RMS)');
for (const file of runs) {
  const out = fs.readFileSync(file, 'utf8');
  const head = out.match(/^grid .*$/m), wall = out.match(/^wall .*$/m), col = out.match(/column ([0-9.]+)x([0-9.]+) m/), cols = out.match(/^COLUMNS (.*)$/m);
  if (!head || !wall || !col || !cols || !out.includes('SERIES\n')) { console.log(`${file}: not a complete run`); continue; }
  const A = +col[1], H = +col[2], G = 9.81, RHO = 998, ts = Math.sqrt(G / H);
  const names = cols[1].split(' ');
  const rows = out.split('SERIES\n')[1].trim().split('\n').map((l) => l.split(' ').map(Number));
  const series = (k, f) => rows.map((r) => [r[0] * ts, f(r[k])]);
  const own = { front: series(1, (x) => (x - A) / H) };
  names.forEach((n, k) => { if (n.startsWith('h@')) (own.h ||= []).push(series(k, (h) => h / H)); if (n.startsWith('p@')) (own.p ||= []).push(series(k, (p) => p / (RHO * G * H))); });
  let line = `  front ${rms(front.filter(([, x]) => x > 0.1 && x < 3).map(([t, x]) => at(own.front, t) - x)).toFixed(3)} H`;
  if (own.h && own.h.length === 4) {
    line += '; levels, % of H:';
    const all = [];
    levels.forEach(([name, cs], k) => {
      const d = cs[0].filter(([t]) => t > 0 && t < TMAX).map(([t, v]) => at(own.h[k], t) - (cs.length === 2 ? 0.5 * (v + at(cs[1], t)) : v));
      all.push(...d);
      line += ` ${name} ${(100 * rms(d)).toFixed(2)}`;
    });
    line += `, all ${(100 * rms(all)).toFixed(2)}`;
  }
  if (own.p) {
    const pts = pMed.filter(([t]) => t > 0 && t <= own.p[0].at(-1)[0]);
    const d = pts.map(([t, v]) => at(own.p[0], t) - v);
    const inside = pts.filter(([t]) => { const v = at(own.p[0], t); return v >= at(pLow, t) && v <= at(pHigh, t); }).length / pts.length;
    line += `; P1 rms ${rms(d).toFixed(3)} rho g H, inside the band ${(100 * inside).toFixed(0)}% of the time, peak ${Math.max(...own.p[0].map((r) => r[1])).toFixed(2)} (median of the experiment ${Math.max(...pMed.map((r) => r[1])).toFixed(2)})`;
  }
  console.log(`${head[0]}; ${wall[0]}\n${line}`);
}
