// Runs a script inside a page that has the 3D solver loaded.
// usage: node tools/fprobe.mjs script.js [--KEY=value ...]
// GPU_SHARE=0.35 in the environment leaves the rest of the GPU's time to the
// desktop: run() then submits about 12 ms of steps at a time and waits
// between them. Without it the steps are queued as fast as they are encoded,
// which is what a timing needs and what makes the machine hard to use.
import fs from 'node:fs';
import { open } from './browser.mjs';
const [file, ...rest] = process.argv.slice(2);
const flags = Object.fromEntries(rest.map((a) => a.replace(/^--/, '').split('=')));
const { page, close } = await open();
const share = Math.min(1, Math.max(0.05, +process.env.GPU_SHARE || 1));
const out = await page.evaluate(async ({ src, flags, share }) => {
  const { Fluid: Base, QUALITY_GRIDS } = await import('/src/fluid.js');
  // --SET={"airBand":3}: solver options that replace the tool's own, to run
  // any check with a change.
  const set = flags.SET ? JSON.parse(flags.SET) : null;
  const Fluid = set ? class extends Base { constructor(device, opts) { super(device, { ...opts, ...set }); } } : Base;
  const adapter = await navigator.gpu.requestAdapter();
  // Grids above 8 million cells have buffers past the default limit of 128 MB.
  const device = await adapter.requestDevice({ requiredLimits: { maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize, maxBufferSize: adapter.limits.maxBufferSize } });
  const errors = [];
  device.addEventListener('uncapturederror', (e) => { if (errors.length < 6) errors.push(e.error.message.slice(0, 600)); });
  const log = [];
  const print = (...a) => log.push(a.map((v) => (typeof v === 'string' ? v : JSON.stringify(v))).join(' '));
  let chunk = 1;
  // The solver dispatches the transport sub-steps that the fastest speed it
  // last read back asks for, and the page reads that speed every frame. Here
  // it is read before every submission. (Without it a tool ran one sub-step
  // whatever the speed, and a face faster than 2.9 cells a step was moved
  // 2.9 cells.)
  const pace = async (sim) => { if (sim.opts.autoThinc) sim.maxSpeed = (await sim.read(sim.fastBuf, Uint32Array, 4))[0] / 1000; };
  const run = async (sim, n, per = 8) => {
    if (share >= 1) {
      // At most 240 steps in one submission: one of 960 steps lost the device.
      const m = Math.min(per, 240);
      for (let k = 0; k < n; k += m) { await pace(sim); const enc = device.createCommandEncoder(); sim.step(enc, Math.min(m, n - k)); device.queue.submit([enc.finish()]); }
      await device.queue.onSubmittedWorkDone();
      return;
    }
    for (let k = 0; k < n;) {
      const m = Math.min(chunk, n - k), t0 = performance.now();
      await pace(sim);
      const enc = device.createCommandEncoder(); sim.step(enc, m); device.queue.submit([enc.finish()]);
      await device.queue.onSubmittedWorkDone();
      const busy = performance.now() - t0;
      await new Promise((r) => setTimeout(r, busy * (1 / share - 1)));
      k += m; chunk = Math.min(16, Math.max(1, Math.round(m * 12 / Math.max(busy, 1))));
    }
  };
  // Volume of water, largest speed, largest divergence, and the surface height range.
  const stats = async (sim) => {
    const g = sim.grid, n = sim.n;
    const [phi, vx, vy, vz, coef, p] = await Promise.all([sim.read(sim.phiBuf), ...sim.vel.map((v) => sim.read(v)), sim.read(sim.coef), sim.read(sim.p)]);
    let vol = 0, vmaxW = 0, vmaxA = 0, dmax = 0, nan = 0, over = 0;
    const sxy = g.nx * g.ny;
    for (let k = 0; k < g.nz; k++) for (let j = 0; j < g.ny; j++) for (let i = 0; i < g.nx; i++) {
      const c = i + g.nx * (j + g.ny * k);
      const f = phi[c]; vol += f; if (f !== f) nan++; if (f > 1.0001 || f < -0.0001) over++;
      const v = Math.hypot(vx[c], vy[c], vz[c]);
      if (f > 0.5) vmaxW = Math.max(vmaxW, v); else if (coef[4 * c + 3] < 2.5) vmaxA = Math.max(vmaxA, v);
      if (coef[4 * c + 3] < 2.5) {
        let d = -(vx[c] + vy[c] + vz[c]);
        if (i < g.nx - 1) d += vx[c + 1]; if (j < g.ny - 1) d += vy[c + g.nx]; if (k < g.nz - 1) d += vz[c + sxy];
        dmax = Math.max(dmax, Math.abs(d));
      }
    }
    // column heights
    let hmin = 1e9, hmax = -1e9;
    for (let k = 0; k < g.nz; k++) for (let i = 0; i < g.nx; i++) { let h = 0; for (let j = 0; j < g.ny; j++) h += phi[i + g.nx * (j + g.ny * k)]; hmin = Math.min(hmin, h); hmax = Math.max(hmax, h); }
    const r = (v, d = 4) => +v.toPrecision(d);
    // phi is the water fraction of the fluid: cells the ball cuts count the share it leaves them.
    if (sim.opts.nBodies > 0) vol = sim.water(phi, vol, await sim.read(sim.bodyBuf));
    return { vol: r(vol * g.dx ** 3 * 1000, 7), vmaxW: r(vmaxW), vmaxA: r(vmaxA), div: r(dmax), colMin: r(hmin * g.dx), colMax: r(hmax * g.dx), nan, over, phi, vel: [vx, vy, vz], coef, p };
  };
  // Text picture of the volume fraction in the plane z = zc (cell index), y up.
  const slice = async (sim, zc, x0 = 0, x1 = 1e9, bodies = null) => {
    const g = sim.grid, phi = await sim.read(sim.phiBuf); const rows = [];
    for (let j = g.ny - 1; j >= 0; j--) { let r = ''; for (let i = Math.max(0, x0); i < Math.min(g.nx, x1); i++) {
      const f = phi[i + g.nx * (j + g.ny * zc)];
      let ch = f < 0.02 ? ' ' : f < 0.5 ? '.' : f < 0.98 ? 'o' : '#';
      if (bodies) { const d = Math.hypot((i + 0.5) * g.dx - bodies[0], (j + 0.5) * g.dx - bodies[1], (zc + 0.5) * g.dx - bodies[2]); if (d < bodies[3]) ch = f < 0.5 ? '-' : '='; }
      r += ch; } rows.push(r); }
    while (rows.length && !rows[0].trim()) rows.shift();
    return rows.join('\n');
  };
  const brief = (s) => { const { phi, vel, coef, p, ...o } = s; return o; };
  const fn = new (Object.getPrototypeOf(async function () {}).constructor)('ctx', src);
  try { await fn({ Fluid, QUALITY_GRIDS, device, run, stats, brief, slice, print, flags }); } catch (e) { print('EXCEPTION', e.stack || e.message); }
  await new Promise((r) => setTimeout(r, 200));
  return { log, errors };
}, { src: fs.readFileSync(file, 'utf8'), flags, share });
for (const l of out.log) console.log(l);
for (const e of out.errors) console.log('[gpu error]', e);
await close();
