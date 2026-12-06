// Longest time between two frames around a change of grid made by hand.
// usage: node tools/switch.mjs [from] [to]
import { open } from './browser.mjs';
const from = process.argv[2] || 'high', to = process.argv[3] || 'medium';
const { page, close } = await open(`/index.html?q=${from}`, { width: 1280, height: 720 });
page.on('pageerror', (e) => console.log('pageerror:', String(e).slice(0, 400)));
await page.waitForFunction(() => document.getElementById('stat').textContent, null, { timeout: 60000, polling: 10 });
await new Promise((r) => setTimeout(r, 3000));
const worst = () => page.evaluate(() => { const w = Math.round(window.app.ctl.worst); window.app.ctl.worst = 0; return w; });
await worst();
await new Promise((r) => setTimeout(r, 1000));
const before = await worst();
await page.evaluate((k) => { window.app.change(k); }, ['low', 'medium', 'high', 'ultra'].indexOf(to));
const during = [];
for (let i = 0; i < (Number(process.argv[4]) || 30); i++) { await new Promise((r) => setTimeout(r, 100)); during.push(`${(await page.evaluate(() => window.app.quality))[0]}${await worst()}`); }
console.log(`${from} -> ${to}: longest frame in the second before ${before} ms; per 100 ms after asking:`, during.join(' '));
console.log(await page.evaluate(() => window.app.marks.slice(-3).map((m) => m.join(' ')).join(', ') + ' | ' + document.getElementById('stat').textContent));
console.log('noted:', await page.evaluate(() => window.app.events.map((e) => e[1]).join(' | ')));
await close();
