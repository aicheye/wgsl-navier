// Time from opening the page to its first frame, and the grid it runs on over
// the following seconds. usage: node tools/startup.mjs [query] [seconds]
import { open } from './browser.mjs';
const q = process.argv[2] || '', secs = Number(process.argv[3]) || 8;
for (let i = 0; i < 2; i++) {
  const t0 = Date.now();
  const { page, close } = await open('/index.html' + q, { width: 1280, height: 720 });
  page.on('console', (m) => { if (m.type() === 'error' && !/404/.test(m.text())) console.log('console:', m.text().slice(0, 400)); });
  page.on('pageerror', (e) => console.log('pageerror:', String(e).slice(0, 400)));
  await page.waitForFunction(() => document.getElementById('hud').textContent, null, { timeout: 60000, polling: 10 });
  const first = Date.now() - t0;
  const log = [], series = [];
  let lastQ = '';
  for (const end = Date.now() + secs * 1000; Date.now() < end;) {
    const s = await page.evaluate(() => ({ q: window.app.quality, w: (() => { const w = Math.round(window.app.ctl.worst); window.app.ctl.worst = 0; return w; })(), th: window.app.sim.opts.thinc + ":" + window.app.sim.maxSpeed.toFixed(1), ms: +window.app.stepMs.toFixed(2), hz: window.app.hz, capped: window.app.capped, hud: document.getElementById('hud').textContent.split('\n')[0] }));
    series.push(`${s.q[0]}${s.w}`);
    if (s.q !== lastQ) { log.push(`${((Date.now() - t0) / 1000).toFixed(2)} s ${s.q}`); lastQ = s.q; }
    await new Promise((r) => setTimeout(r, 50));
  }
  const s = await page.evaluate(() => ({ ms: +window.app.stepMs.toFixed(2), hz: window.app.hz, capped: window.app.capped, m: window.app.ctl.m, draw: +window.app.ctl.drawFull.toFixed(2), n: window.app.nSteps, marks: window.app.marks.map((m) => m.join(' ')).join(', '), hud: document.getElementById('hud').textContent.split('\n')[0] }));
  console.log('first frame after', first, 'ms;', log.join(', '), JSON.stringify(s));
  if (process.argv[4]) console.log(series.join(' '));
  await close();
}
