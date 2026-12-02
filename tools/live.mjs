import { open } from './browser.mjs';
for (const [w, h, q] of [[1280, 720, ''], [390, 844, ''], [1280, 720, '?hz=120'], [1280, 720, '?q=high']]) {
  const { page, close } = await open('/index.html' + q, { width: w, height: h });
  page.on('console', (m) => { if (m.type() === 'error' && !/404/.test(m.text())) console.log('console:', m.text().slice(0, 300)); });
  await page.waitForFunction(() => window.app, null, { timeout: 60000 });
  await new Promise((r) => setTimeout(r, 6000));
  const info = await page.evaluate(() => ({ hud: document.getElementById('hud').textContent.split('\n')[0], stepMs: +window.app.stepMs.toFixed(2), thinc: window.app.sim.opts.thinc, ball: Array.from(window.app.sim.bodies.subarray(0, 3)).map((v) => +v.toFixed(3)) }));
  console.log(`${w}x${h} ${q}`, JSON.stringify(info));
  if (w === 390) await page.screenshot({ path: 'tools/out/live-phone.png' });
  await close();
}
