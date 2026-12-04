// The hand alone, on the low grid: how the ball follows a pointer.
// --K, --C, --F: spring, damper and strength in place of the solver's own.
// The pointer is reported once per step of 1/60 s, at a time that varies by
// --JIT of a step (default 0.6), rounded to 2 mm (a pixel).
//   node tools/fprobe.mjs tools/f-hand.js
const { Fluid, QUALITY_GRIDS, device, run, print, flags } = ctx;
const mk = () => {
  const sim = new Fluid(device, { ...QUALITY_GRIDS.low, nBodies: 1, maxRadius: 0.065, autoThinc: true, dt: 1 / 60 });
  return sim;
};
const hand = { ...(flags.K ? { kSpring: +flags.K } : {}), ...(flags.C ? { cSpring: +flags.C } : {}), ...(flags.F ? { maxForce: +flags.F } : {}) };
const jit = +(flags.JIT ?? 0.6), px = 0.002, dt = 1 / 60;
let seed = 7; const rnd = () => { seed = (seed * 1103515245 + 12345) % 2147483648; return seed / 2147483648 - 0.5; };
// path(t) -> [x, y, z]; returns the ball's state after each step.
const follow = async (sim, path, T) => {
  let tPrev = 0; const out = [];
  for (let s = 1; s <= Math.round(T / dt); s++) {
    const t = Math.max(tPrev + 1e-3, (s + jit * rnd()) * dt);
    const to = path(t).map((v) => Math.round(v / px) * px);
    sim.setControl(0, { target: to, grab: 1, ...hand });
    tPrev = t;
    await run(sim, 1, 1);
    const b = await sim.read(sim.bodyBuf);
    out.push({ t: s * dt, pos: [b[0], b[1], b[2]], vel: [b[4], b[5], b[6]], to });
  }
  return out;
};
const start = async (pos) => { const sim = mk(); sim.setBody(0, { pos, radius: 0.065, density: 500 }); sim.setControl(0, { target: pos, grab: 1, ...hand }); await run(sim, 30, 2); return sim; };
{ // 1. A step of 0.1 m under water.
  const sim = await start([0.5, 0.2, 0.3]);
  const r = await follow(sim, () => [0.6, 0.2, 0.3], 1);
  const peak = Math.max(...r.map((q) => q.pos[0])), within = r.find((q, i) => r.slice(i).every((w) => Math.abs(w.pos[0] - 0.6) < 0.01));
  print(`step of 0.1 m under water: overshoot ${(1000 * Math.max(0, peak - 0.6)).toFixed(0)} mm, within 10 mm after ${within ? within.t.toFixed(2) : '> 1'} s, fastest ${Math.max(...r.map((q) => q.vel[0])).toFixed(2)} m/s`);
}
{ // 2. Back and forth, 0.05 m at 2 Hz, under water.
  const sim = await start([0.6, 0.2, 0.3]);
  const r = await follow(sim, (t) => [0.6 + 0.05 * Math.sin(4 * Math.PI * t), 0.2, 0.3], 2);
  const late = r.filter((q) => q.t > 0.5);
  let acc = 0; for (let i = 1; i < late.length; i++) acc = Math.max(acc, Math.abs(late[i].vel[0] - late[i - 1].vel[0]) / dt);
  let jerk = 0; for (let i = 2; i < late.length; i++) jerk += (late[i].vel[0] - 2 * late[i - 1].vel[0] + late[i - 2].vel[0]) ** 2;
  print(`0.05 m at 2 Hz under water (pointer 0.63 m/s, 7.9 m/s2): ball fastest ${Math.max(...late.map((q) => Math.abs(q.vel[0]))).toFixed(2)} m/s, largest acceleration ${acc.toFixed(1)} m/s2, rms change of acceleration per step ${(Math.sqrt(jerk / (late.length - 2)) / dt).toFixed(1)} m/s2`);
}
for (const V of [2, 4]) { // 3. A plunge: the pointer goes down at V from 0.15 m above the water to 0.09 m above the floor.
  const sim = await start([0.6, 0.51, 0.3]); const depth = sim.opts.depth;
  const r = await follow(sim, (t) => [0.6, Math.max(0.09, 0.51 - V * t), 0.3], 0.6);
  const entry = r.find((q) => q.pos[1] < depth + 0.065), mid = r.find((q) => q.pos[1] < depth - 0.065);
  print(`plunge, pointer at ${V} m/s: ball touches the water at ${entry ? (-entry.vel[1]).toFixed(2) : '-'} m/s, is under it at ${mid ? (-mid.vel[1]).toFixed(2) : '-'} m/s, fastest ${Math.max(...r.map((q) => -q.vel[1])).toFixed(2)} m/s, lowest ${Math.min(...r.map((q) => q.pos[1])).toFixed(3)} m (pointer stops at 0.090)`);
}
