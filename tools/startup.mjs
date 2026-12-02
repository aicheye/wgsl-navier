// Time from opening the page to its first frame, and the choices it made.
import { open } from './browser.mjs';
for (let i = 0; i < 3; i++) {
  const t0 = Date.now();
  const { page, close } = await open('/index.html', { width: 1280, height: 720 });
  await page.waitForFunction(() => window.app, null, { timeout: 60000, polling: 20 });
  const ms = Date.now() - t0;
  const info = await page.evaluate(() => ({ quality: window.app.quality, nSteps: window.app.nSteps, stepMs: +window.app.stepMs.toFixed(2), hz: window.app.hz }));
  console.log('ready after', ms, 'ms', JSON.stringify(info));
  await close();
}
