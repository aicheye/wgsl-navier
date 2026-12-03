// Drive the live page with real pointer events and save screenshots.
// usage: node tools/play.mjs [--q=low --tank=0.9 --w=1280 --h=720 --name=play]
import { open } from './browser.mjs';
const flags = Object.fromEntries(process.argv.slice(2).filter((a) => a.startsWith('--')).map((a) => a.slice(2).split('=')));
const W = Number(flags.w || 1280), H = Number(flags.h || 720), name = flags.name || 'play';
const { page, close } = await open(`/index.html?${[flags.q && 'q=' + flags.q, flags.tank && 'tank=' + flags.tank].filter(Boolean).join('&')}`, { width: W, height: H });
await page.waitForFunction(() => window.app, null, { timeout: 30000 });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const ballXY = () => page.evaluate(() => {
  const a = window.app, c = document.getElementById('c');
  const v = a.viewFor(c.clientWidth / c.clientHeight), b = a.sim.bodies, m = v.viewProj;
  const x = b[0], y = b[1], z = b[2];
  const cw = m[3] * x + m[7] * y + m[11] * z + m[15];
  return [(0.5 + 0.5 * (m[0] * x + m[4] * y + m[8] * z + m[12]) / cw) * c.clientWidth, (0.5 - 0.5 * (m[1] * x + m[5] * y + m[9] * z + m[13]) / cw) * c.clientHeight, b[0], b[1], b[2]];
});
const hud = () => page.evaluate(() => document.getElementById('hud').textContent.split('\n')[0]);
let n = 0;
const snap = async (label) => { await page.screenshot({ path: `tools/out/${name}-${String(n++).padStart(2, '0')}-${label}.png` }); };
await sleep(2500);
console.log('hud:', await hud(), 'quality', await page.evaluate(() => window.app.quality));
let [bx, by, , y0] = await ballXY();
console.log('ball floating at y', y0.toFixed(3), 'screen', bx.toFixed(0), by.toFixed(0));
await snap('float');
// lift the ball out of the water
await page.mouse.move(bx, by); await page.mouse.down();
await page.mouse.move(bx, by - 150, { steps: 12 }); await sleep(500);
console.log('lifted to', (await ballXY())[3].toFixed(3)); await snap('lifted');
// plunge it
await page.mouse.move(bx, by + 110, { steps: 4 });
for (const ms of [80, 80, 80, 100, 120, 160]) { await sleep(ms); await snap('plunge'); }
console.log('plunged to', (await ballXY())[3].toFixed(3));
// sweep sideways under water
await page.mouse.move(bx - 260, by + 90, { steps: 6 }); await sleep(120); await snap('sweep');
await page.mouse.move(bx + 240, by + 60, { steps: 6 }); await sleep(120); await snap('sweep');
await page.mouse.up(); await sleep(400); await snap('released');
await sleep(1500); await snap('settle');
// orbit
await page.mouse.move(100, 100); await page.mouse.down(); await page.mouse.move(400, 260, { steps: 10 }); await page.mouse.up();
await sleep(300); await snap('orbit');
console.log('hud:', await hud());
const st = await page.evaluate(async () => { const s = window.app.sim; const phi = await s.read(s.phiBuf); let v = 0, bad = 0; for (const f of phi) { v += f; if (!Number.isFinite(f)) bad++; } return [s.water(phi, v, await s.read(s.bodyBuf)) * s.grid.dx ** 3 * 1000, bad]; });
console.log('water litres', st[0].toFixed(3), 'non-finite cells', st[1]);
await close();
