// Numerical checks of the solver against closed-form results.
import { open } from './browser.mjs';

const { page, close } = await open();
const results = await page.evaluate(async () => {
  const { WaveSim } = await import('/src/sim.js');
  const adapter = await navigator.gpu.requestAdapter();
  const device = await adapter.requestDevice();
  const errors = [];
  device.addEventListener('uncapturederror', (e) => errors.push(e.error.message));
  const out = {};
  const run = async (sim, n) => { const enc = device.createCommandEncoder(); sim.step(enc, n); device.queue.submit([enc.finish()]); };

  // 1. Round trip: with the propagator set to identity the state must not change.
  {
    const sim = new WaveSim(device, { nx: 256, nz: 128, nBodies: 0 });
    const id = new Float32Array(256 * 128 * 4); for (let i = 0; i < 256 * 128; i++) { id[4 * i] = 1; id[4 * i + 3] = 1; }
    device.queue.writeBuffer(sim.propBuf, 0, id);
    const init = new Float32Array(256 * 128 * 2); for (let i = 0; i < init.length; i++) init[i] = Math.sin(i * 12.9898) * 0.5;
    sim.writeState(init);
    await run(sim, 3);
    const got = await sim.readState();
    let err = 0; for (let i = 0; i < init.length; i++) err = Math.max(err, Math.abs(got[i] - init[i]));
    out.roundTripMaxError = err;
    sim.destroy();
  }

  // 2. Standing wave: a single cosine mode must oscillate at the analytic frequency.
  {
    const nx = 256, nz = 128, lx = 4.8, lz = 2.4, depth = 1.2;
    const sim = new WaveSim(device, { nx, nz, lx, lz, depth, nBodies: 0, nu: 0, dt: 1 / 240 });
    const mi = 3, mj = 2, amp = 0.01;
    const kx = Math.PI * mi / lx, kz = Math.PI * mj / lz, k = Math.hypot(kx, kz);
    const w = Math.sqrt((9.81 * k + 7.28e-5 * k ** 3) * Math.tanh(k * depth));
    const init = new Float32Array(nx * nz * 2);
    for (let j = 0; j < nz; j++) for (let i = 0; i < nx; i++)
      init[2 * (j * nx + i)] = amp * Math.cos(kx * (i + 0.5) * lx / nx) * Math.cos(kz * (j + 0.5) * lz / nz);
    sim.writeState(init);
    const steps = 480;
    await run(sim, steps);
    const got = await sim.readState();
    const t = steps / 240;
    let err = 0;
    for (let i = 0; i < nx * nz; i++) err = Math.max(err, Math.abs(got[2 * i] - init[2 * i] * Math.cos(w * t)));
    out.standingWave = { omega: w, periods: w * t / (2 * Math.PI), maxErrorOverAmp: err / amp };
    sim.destroy();
  }

  // 3. Buoyancy: a ball released at the surface must settle with the
  //    displaced water mass equal to its own mass.
  {
    const sim = new WaveSim(device, { nx: 512, nz: 256, nBodies: 1, extraDamping: 0.5 });
    const radius = 0.17, density = 500;
    sim.setBody(0, { pos: [2.4, 0.0, 1.2], radius, density });
    for (let i = 0; i < 40; i++) await run(sim, 60);   // 10 s
    const b = await sim.readBodiesNow();
    const yc = b[1];
    // Spherical cap below the rest level: V = pi d^2 (3R - d) / 3, d = R - yc.
    const dd = radius - yc;
    const cap = Math.PI * dd * dd * (3 * radius - dd) / 3;
    const vol = 4 / 3 * Math.PI * radius ** 3;
    out.buoyancy = { y: yc, vy: b[5], submergedFraction: cap / vol, expected: density / 1000, force: [b[8], b[9], b[10]], level: b[11] };
    sim.destroy();
  }
  out.errors = errors;
  return out;
});
console.log(JSON.stringify(results, null, 1));
await close();
