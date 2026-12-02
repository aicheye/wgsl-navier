// Run a scenario script in the app page. The script calls `await snap(name)`
// to save tools/out/<name>.png.
// usage: node tools/shot.mjs script.js [--q=medium --w=1280 --h=720]
import fs from 'node:fs';
import { open } from './browser.mjs';

const args = process.argv.slice(2);
const flags = Object.fromEntries(args.filter((a) => a.startsWith('--')).map((a) => a.slice(2).split('=')));
const script = fs.readFileSync(args[0], 'utf8');
const { page, close } = await open(`/index.html?manual&q=${flags.q || 'medium'}${flags.r ? '&r=' + flags.r : ''}${flags.fc ? '&fc=' + flags.fc : ''}`, { width: Number(flags.w || 1280), height: Number(flags.h || 720) });
await page.exposeFunction('__shot', async (name) => { await page.screenshot({ path: `tools/out/${name}.png` }); });
await page.waitForFunction(() => window.app, null, { timeout: 20000 });
await page.evaluate(async ([script, flags]) => {
  Object.assign(globalThis, flags);
  const app = window.app;
  const run = async (frames, dt = 1 / 60) => { for (let i = 0; i < frames; i++) app.frame(dt); await app.device.queue.onSubmittedWorkDone(); };
  const snap = async (name) => { app.frame(0); await app.device.queue.onSubmittedWorkDone(); await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r))); await window.__shot(name); };
  const AsyncFunction = (async () => {}).constructor;
  await new AsyncFunction('app', 'run', 'snap', script)(app, run, snap);
}, [script, flags]);
await close();
