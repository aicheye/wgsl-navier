// Checks of the page's field views against known values, on the low grid:
//   1. Pressure less the still water's weight on the side cut, in water that
//      the ball has been lifted out of and that has had --WAIT seconds to
//      come to rest,
//      at full speed and in slow motion (where the time step is 4 times
//      shorter, so the conversion to Pa is tested apart from the step).
//   2. Simulated time against the clock at each rate.
//   node tools/ui-check.mjs [--WAIT=20]
import { open } from './browser.mjs';
const arg = (k, d) => Number((process.argv.find((a) => a.startsWith(`--${k}=`)) || '').split('=')[1]) || d;
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
const { page, close } = await open('/index.html?q=low', { width: 800, height: 500 });
await page.waitForFunction(() => window.app && document.body.classList.contains('ready'), null, { timeout: 60000 });
await page.evaluate(() => { const s = window.app.sim; s.setControl(0, { target: [s.size[0] * 0.5, s.size[1] * 0.85, s.size[2] * 0.5], grab: 1 }); });
await page.keyboard.press('3');   // pressure
await wait(arg('WAIT', 20) * 1000);
// The values below which half and 98 in 100 of the cut's cells of water lie.
const spread = () => page.evaluate(async () => {
  const { SLICE_FLOOR, SLICE_PER_OCTAVE } = await import('/src/shaders.js');
  const app = window.app, h = app.renderer.hist, total = h.bins.reduce((a, b) => a + b, 0);
  const at = (q) => { let k = 0, sum = h.bins[0]; while (sum < q * total) sum += h.bins[++k]; return SLICE_FLOOR[h.mode] * 2 ** ((k + 1) / SLICE_PER_OCTAVE); };
  const o = app.sim.opts;
  return { cells: total, half: +at(0.5).toFixed(2), most: +at(0.98).toFixed(2), bottom: Math.round(o.rhoW * o.g * o.depth), dt: +(1 / o.dt).toFixed(0), fastest: app.sim.maxSpeed };
});
const rate = async () => {
  const a = await page.evaluate(() => [window.app.state.time, performance.now()]);
  await wait(4000);
  const b = await page.evaluate(() => [window.app.state.time, performance.now()]);
  return +((b[0] - a[0]) / ((b[1] - a[1]) / 1000)).toFixed(4);
};
for (const name of ['1', '1/4', '1/16']) {
  await wait(1500);
  const s = await spread();
  console.log(`rate ${name}: step 1/${s.dt} s, fastest face ${s.fastest} m/s, |p - rho g (depth - y)| below ${s.half} Pa in half of ${s.cells} cells and below ${s.most} Pa in 98 in 100; rho g depth = ${s.bottom} Pa; simulated seconds per second ${await rate()}`);
  await page.keyboard.press('t');
}
await close();
