// Checks of what the page does on a device without GPU timestamps, and when
// the browser takes the GPU device away. All on 64x32x32.
//   1. The step time the display-paced loop measures without timestamps
//      (?notime) against the one from timestamps.
//   2. A device --LOAD times slower (each step is run that many times),
//      without timestamps: the step time measured, the steps per frame, the
//      resolution, and what the page noted, over --T seconds.
//   3. The device is reported lost three times: the page starts again twice
//      and then shows a message.
//   node tools/phone.mjs [--LOAD=20 --T=15 --ONLY=2]
import { open } from './browser.mjs';
const arg = (k, d) => Number((process.argv.find((a) => a.startsWith(`--${k}=`)) || '').split('=')[1]) || d;
const only = arg('ONLY', 0);
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
const ready = (page) => page.waitForFunction(() => window.app && document.body.classList.contains('ready'), null, { timeout: 60000 });
const state = (page) => page.evaluate(() => ({ dt: Math.round(1 / window.app.sim.opts.dt), step: +window.app.stepMs.toFixed(2), n: window.app.nSteps, timed: window.app.timed, stat: document.getElementById('stat').textContent, events: window.app.events.map((e) => `${(e[0] / 1000).toFixed(1)} s ${e[1]}`) }));

for (const q of only && only !== 1 ? [] : ['?q=low', '?q=low&notime']) {
  const { page, close } = await open('/index.html' + q, { width: 800, height: 500 });
  await ready(page);
  const seen = [];
  for (let i = 0; i < 4; i++) { await wait(3000); seen.push((await state(page)).step); }
  const s = await state(page);
  console.log(`${q}: timestamps ${s.timed}, step ms after 3, 6, 9, 12 s: ${seen.join(', ')}; steps per frame ${s.n}; ${s.stat}`);
  await close();
}

if (!only || only === 2) {
  const load = arg('LOAD', 20), T = arg('T', 15);
  const { page, close } = await open('/tools/blank.html', { width: 800, height: 500 });
  // The page starts on the low grid as if kept from the last visit, with the
  // next grid marked as too slow.
  await page.evaluate(() => localStorage.setItem('navier2', JSON.stringify({ k: 0, hz: 60, best: { 1: [1e6, Date.now()] } })));
  await page.addInitScript((load) => {
    import('/src/fluid.js').then(({ Fluid }) => { const step = Fluid.prototype.step; Fluid.prototype.step = function (enc, n, t) { return step.call(this, enc, n * load, t); }; });
  }, load);
  await page.goto('http://localhost:8123/index.html?notime');
  await ready(page);
  for (let t = 3; t <= T; t += 3) {
    await wait(3000);
    const s = await state(page);
    console.log(`load x${load}, ${t} s: step ${s.step} ms, steps per frame ${s.n} of 1/${s.dt} s, ${s.stat}, resolution ${await page.evaluate(() => Math.round(100 * window.app.renderer.hdr.width / document.getElementById('c').width))}%`);
  }
  console.log('noted:', (await state(page)).events.join(' | '));
  await close();
}

if (!only || only === 3) {
  const { page, close } = await open('/index.html?q=low', { width: 800, height: 500 });
  const out = [];
  for (let i = 0; i < 3; i++) {
    await ready(page);
    await page.evaluate(() => { window.before = true; window.app.onLost({ reason: 'unknown' }); });
    await wait(1500);
    const again = await page.evaluate(() => !window.before).catch(() => true);
    out.push(again ? 'started again' : `message: ${await page.evaluate(() => document.getElementById('msg').textContent)}`);
    if (!again) break;
  }
  console.log('device lost three times:', out.join(' | '));
  await close();
}
