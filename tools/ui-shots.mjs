// Screenshots of the page's controls, on a desktop window and on a phone's:
// tools/out/ui-<name>.png, with the GPU time of the drawing in each view.
// The page runs on the low grid.
//   node tools/ui-shots.mjs
import { open } from './browser.mjs';
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
for (const [name, w, h] of [['wide', 1280, 720], ['phone', 390, 844]]) {
  const { page, close } = await open('/index.html?q=low', { width: w, height: h });
  page.on('console', (m) => { if (m.type() === 'error' && !/404/.test(m.text())) console.log('console:', m.text().slice(0, 400)); });
  await page.waitForFunction(() => window.app && document.body.classList.contains('ready'), null, { timeout: 60000 });
  await wait(1500);
  await page.screenshot({ path: `tools/out/ui-${name}-0-start.png` });
  // The drawing's GPU time at full resolution, the median of the last five timed frames.
  const draw = () => page.evaluate(() => +window.app.ctl.drawFull.toFixed(2));
  const times = [`photo ${await draw()}`];
  // Push the ball under and across, so that the fields have something in them.
  const hold = (x, y) => page.evaluate(([x, y]) => { const s = window.app.sim; s.setControl(0, { target: [s.size[0] * x, y, s.size[2] * 0.5], grab: 1 }); }, [x, y]);
  await page.mouse.click(w / 2, h / 2);
  await hold(0.5, 0.2); await wait(500);
  await hold(0.3, 0.2); await wait(500);
  await hold(0.65, 0.22); await wait(450);
  for (const [m, label] of [[1, 'speed'], [2, 'pressure'], [3, 'vorticity'], [4, 'cells']]) {
    await page.keyboard.press(String(m + 1));
    await hold(m % 2 ? 0.35 : 0.65, 0.2); await wait(450);
    await page.screenshot({ path: `tools/out/ui-${name}-${m}-${label}.png` });
    await wait(600); times.push(`${label} ${await draw()}`);
  }
  await page.evaluate(() => window.app.sim.setControl(0, {}));
  await page.keyboard.press('2');
  await page.click('#cut'); await wait(300);
  await page.click('#stat'); await page.click('#pause'); await wait(500);
  await page.screenshot({ path: `tools/out/ui-${name}-5-readings.png` });
  console.log(name, `${w}x${h}`, 'draw ms:', times.join(', '), '|', await page.evaluate(() => document.getElementById('stat').textContent));
  await close();
}
