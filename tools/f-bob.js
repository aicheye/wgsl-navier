// A floating ball released near its rest height. Prints the heave history.
// --CARRY=1: with the solver option carryAir (see the README).
const { Fluid, QUALITY_GRIDS, device, run, print, flags } = ctx;
const R = +(flags.R || 0.065), dens = +(flags.DENS || 500);
const sim = new Fluid(device, { ...QUALITY_GRIDS[flags.Q || 'low'], nBodies: 1, maxRadius: R, autoThinc: true, ...(flags.DT ? { dt: 1 / +flags.DT } : {}), ...(flags.CARRY ? { carryAir: true } : {}), ...(flags.CYCLES ? { cycles: +flags.CYCLES } : {}) });
const [LX, , LZ] = sim.size;
sim.setBody(0, { pos: [LX / 2, +(flags.Y0 || 0.5), LZ / 2], radius: R, density: dens });
sim.setControl(0, {});
const per = Math.round(0.05 / sim.opts.dt);
let line = '', peaks = [], prev = null, prevV = 0;
for (let k = 0; k <= +(flags.T || 8) / 0.05; k++) {
  const b = await sim.read(sim.bodyBuf);
  if (prev !== null && prevV > 0 && b[5] <= 0) peaks.push(`${(k * 0.05).toFixed(2)}:${b[1].toFixed(4)}`);
  prevV = b[5]; prev = b[1];
  if (k % 4 === 0) line += b[1].toFixed(3) + ' ';
  if (flags.JITTER) {
    // Steps of varying length that add up to 0.05 s, as in the free-running page.
    let left = 0.05, s = k * 7919;
    while (left > 1e-6) { s = (s * 1103515245 + 12345) % 2147483648; const dt = Math.min(left, (1 / 120) * (0.5 + 1.2 * s / 2147483648)); sim.setDt(dt); await run(sim, 1, 1); left -= dt; }
  } else await run(sim, per, per);
}
print('y every 0.2 s:', line);
print('upper turning points t:y', peaks.join(' '));
