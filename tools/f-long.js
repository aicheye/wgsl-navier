// A hand drag at the step lengths a slow frame gives the page, with the
// page's options: every 0.5 s the fastest face, the cells that hold a
// mixture (fraction between 0.05 and 0.95; still water has one layer of
// them), the water above the tank's still level and the total volume.
//   node tools/fprobe.mjs tools/f-long.js --Q=high --DT=30 [--FPS=30 --T=4 --SPEED=1]
// --DT: steps per second of simulated time. --FPS: how often the hand's
// target moves, per second (default: every step). --LIMIT=1: each step is
// at most the solver's maxDt(), as on the page, and the hand's path follows
// simulated time.
const { Fluid, QUALITY_GRIDS, device, run, print, flags } = ctx;
const DT = +(flags.DT || 60), FPS = +(flags.FPS || DT), T = +(flags.T || 4), SPEED = +(flags.SPEED || 1);
const sim = new Fluid(device, { ...QUALITY_GRIDS[flags.Q || 'high'], lx: 1.2, depth: 0.36, autoThinc: true, nBodies: 1, maxRadius: 0.065, dt: 1 / DT });
const [LX, , LZ] = sim.size, g = sim.grid, n = g.nx * g.ny * g.nz;
sim.setBody(0, { pos: [LX / 2, 0.5, LZ / 2], radius: 0.065, density: 500 }); sim.setControl(0, {});
await run(sim, DT, 2);
const report = async (t) => {
  const phi = await sim.read(sim.phiBuf);
  const b = await sim.read(sim.bodyBuf), fast = (await sim.read(sim.fastBuf, Uint32Array, 4))[0] / 1000;
  const level = Math.round(0.36 / g.dx);
  let mixed = 0, vol = 0, above = 0;
  for (let k = 0; k < g.nz; k++) for (let j = 0; j < g.ny; j++) for (let i = 0; i < g.nx; i++) {
    const f = phi[i + g.nx * (j + g.ny * k)];
    vol += f; if (f > 0.05 && f < 0.95) mixed++;
    if (j >= level + 2) above += Math.max(f, 0);
  }
  // --FACES=1: the fastest face among those with a neighbouring cell that
  // holds any water, more water than air by mass, and a fraction above 0.05
  // and 0.5.
  if (flags.FACES) {
    const vel = [await sim.read(sim.vel[0]), await sim.read(sim.vel[1]), await sim.read(sim.vel[2])];
    const str = [1, g.nx, g.nx * g.ny], dims = [g.nx, g.ny, g.nz], o = sim.opts, cuts = [1e-30, o.rhoA / (o.rhoA + o.rhoW), 0.05, 0.5], top = [0, 0, 0, 0];
    for (let k = 0; k < g.nz; k++) for (let j = 0; j < g.ny; j++) for (let i = 0; i < g.nx; i++) {
      const c = i + g.nx * (j + g.ny * k), q = [i, j, k];
      for (let d = 0; d < 3; d++) {
        if (q[d] === 0) continue;
        const f = Math.max(phi[c], phi[c - str[d]]), v = Math.abs(vel[d][c]);
        for (let m = 0; m < 4; m++) if (f > cuts[m] && v > top[m]) top[m] = v;
      }
    }
    print(`  fastest face next to: any water ${top[0].toFixed(2)}, more water than air by mass ${top[1].toFixed(2)}, fraction above 0.05 ${top[2].toFixed(2)}, above 0.5 ${top[3].toFixed(2)} m/s`);
  }
  print(`t ${t.toFixed(2)} s  fastest face ${fast.toFixed(2)} m/s  sub-steps ${sim.dispatched}  mixed cells ${mixed}  water more than 2 cells above the still level ${(100 * above / vol).toFixed(1)}%  volume ${(vol / n).toFixed(5)}  ball ${[b[0], b[1], b[2]].map((v) => v.toFixed(2)).join(',')} at ${Math.hypot(b[4], b[5], b[6]).toFixed(2)} m/s`);
};
await report(0);
const per = Math.max(1, Math.round(DT / FPS));
let t = 0, next = 0.5;
const steps = [];   // [step length, the speed reckoned with]
const advance = async () => {
  // --COLD=1: the pressure solve starts from zero and not from the last
  // step's pressure (one step per frame only).
  if (flags.COLD) { const e = device.createCommandEncoder(); e.clearBuffer(sim.p); device.queue.submit([e.finish()]); }
  if (!flags.LIMIT) { await run(sim, per, 2); return per / DT; }
  sim.readBodies(); await device.queue.onSubmittedWorkDone();
  const dt = Math.min(1 / DT, sim.maxDt()); steps.push([dt, sim.reckoned()]);
  sim.setDt(dt); await run(sim, per, 2); return per * dt;
};
while (t < T) {
  sim.setControl(0, { target: [LX / 2 + 0.4 * Math.sin(SPEED * 4.4 * t), 0.30 + 0.2 * Math.sin(SPEED * 6.2 * t), LZ / 2 + 0.13 * Math.sin(SPEED * 8.8 * t)], grab: 1 });
  t += await advance();
  if (t >= next - 1e-9) { await report(t); next += 0.5; }
}
sim.setControl(0, {});
while (t < T + 2) { t += await advance(); if (t >= next - 1e-9) { await report(t); next += 0.5; } }
if (flags.LIMIT) {
  const cut = steps.filter((v) => v[0] < 1 / DT), by = steps.map((v) => v[1]).sort((a, b) => b - a);
  print(`${steps.length} steps, ${cut.length} shorter than 1/${DT} s, simulated ${t.toFixed(2)} s against ${(steps.length / DT).toFixed(2)} s of frames; shortest 1/${(1 / Math.min(...steps.map((v) => v[0]))).toFixed(0)} s; speeds reckoned with, largest five: ${by.slice(0, 5).map((v) => v.toFixed(1)).join(', ')} m/s, median ${by[by.length >> 1].toFixed(1)}`);
}
