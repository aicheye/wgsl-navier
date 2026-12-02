// Run a script in the app page and print what it returns.
// usage: node tools/probe.mjs script.js [--q=medium]
import fs from 'node:fs';
import { open } from './browser.mjs';
const args = process.argv.slice(2);
const flags = Object.fromEntries(args.filter((a) => a.startsWith('--')).map((a) => a.slice(2).split('=')));
const script = fs.readFileSync(args[0], 'utf8');
const { page, close } = await open(`/index.html?manual&q=${flags.q || 'medium'}`);
await page.waitForFunction(() => window.app, null, { timeout: 20000 });
const res = await page.evaluate(async ([script, flags]) => {
  Object.assign(globalThis, flags);
  const app = window.app;
  const run = async (frames, dt = 1 / 60) => { for (let i = 0; i < frames; i++) app.frame(dt); await app.device.queue.onSubmittedWorkDone(); };
  const stats = async () => {
    const s = await app.sim.readState();
    let mn = 1e9, mx = -1e9, sum = 0, maxSlope = 0;
    const nx = app.sim.nx, nz = app.sim.nz, dx = app.sim.cellX;
    for (let j = 0; j < nz; j++) for (let i = 0; i < nx; i++) {
      const v = s[2 * (j * nx + i)]; mn = Math.min(mn, v); mx = Math.max(mx, v); sum += v;
      if (i > 0) maxSlope = Math.max(maxSlope, Math.abs(v - s[2 * (j * nx + i - 1)]) / dx);
    }
    const b = await app.sim.readBodiesNow();
    return { zetaMin: +mn.toFixed(4), zetaMax: +mx.toFixed(4), mean: +(sum / (nx * nz)).toExponential(2), maxSlope: +maxSlope.toFixed(2),
      pos: [...b.slice(0, 3)].map((x) => +x.toFixed(3)), vel: [...b.slice(4, 7)].map((x) => +x.toFixed(3)), force: [...b.slice(8, 11)].map((x) => +x.toFixed(1)), level: +b[11].toFixed(4), sub: +b[18].toFixed(3), src: [...b.slice(12, 16)].map((x) => +x.toExponential(1)), D: +b[16].toFixed(3) };
  };
  const AsyncFunction = (async () => {}).constructor;
  return await new AsyncFunction('app', 'run', 'stats', script)(app, run, stats);
}, [script, flags]);
console.log(JSON.stringify(res, null, 0).replace(/\},/g, '},\n'));
await close();
