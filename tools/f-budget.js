// Where the energy of a collapsing column goes in each step. The step is
// run in its two parts with a read-back between them: the transport, which
// moves the water with its velocity and without error changes no kinetic
// energy, and the rest, in which gravity and the pressure act. Without error
// those add the kinetic energy that the potential energy loses. Energies are
// those of tools/f-dambreak.js, over the potential energy at the start. The
// transport's change is also given for the steps whose passes run x, y, z
// and for those that run z, y, x (they alternate).
//   node tools/fprobe.mjs tools/f-budget.js --L=0.9144 --A=0.05715 --H=0.1143 --NX=320 --NY=64 --NZ=16 --DT=240 --T=0.4
const { Fluid, device, print, flags } = ctx;
const L = +(flags.L || 0.9144), A = +(flags.A || 0.05715), H = +(flags.H || 0.1143), G = 9.81;
const nx = +(flags.NX || 320), ny = +(flags.NY || 64), nz = +(flags.NZ || 16);
const sim = new Fluid(device, { nx, ny, nz, lx: L, depth: 0, dt: 1 / +(flags.DT || 240), nBodies: 0, autoThinc: true, readCarried: true, ...(flags.OPTS ? JSON.parse(flags.OPTS) : {}) });
const dx = sim.grid.dx, o = sim.opts, dt = o.dt, n = nx * ny * nz;
const cover = (edge, centre) => Math.min(1, Math.max(0, (edge - (centre - 0.5 * dx)) / dx));
sim.reset((x, y) => cover(A, x) * cover(H, y));
const share = +(flags.GPU_SHARE || 1);
const idle = (ms) => new Promise((r) => setTimeout(r, ms));
const readCarried = async () => {
  const buf = device.createBuffer({ size: n * 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const enc = device.createCommandEncoder();
  enc.copyTextureToBuffer({ texture: sim.carried[0] }, { buffer: buf, bytesPerRow: nx * 16, rowsPerImage: ny }, [nx, ny, nz]);
  device.queue.submit([enc.finish()]);
  await buf.mapAsync(GPUMapMode.READ);
  const a = new Float32Array(buf.getMappedRange().slice(0)); buf.unmap(); buf.destroy();
  return a;
};
const dims = [nx, ny, nz], str = [1, nx, nx * ny];
// pe and ke. v: four numbers a cell.
const energy = (phi, v) => {
  let pe = 0, ke = 0;
  for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    const c = i + nx * (j + ny * k), f = phi[c], q = [i, j, k];
    if (f > 0) {
      const fc = Math.min(1, f), up = j < ny - 1 ? phi[c + nx] : 0, down = j > 0 ? phi[c - nx] : 2 * fc - up;
      pe += f * (j + (down >= up ? 0.5 * fc : 1 - 0.5 * fc)) * dx * G;
    }
    for (let d = 0; d < 3; d++) {
      if (q[d] === 0) continue;
      const m = 0.5 * (Math.max(0, f) + Math.max(0, phi[c - str[d]]));
      if (m > 0) ke += 0.5 * m * v[4 * c + d] ** 2;
    }
  }
  return [pe, ke];
};
const run = async (first) => {
  const t0 = performance.now();
  let enc, pass; const J = sim.jobs;
  if (first) {
    sim.phi0 = null;
    // The sub-steps the fastest speed of the last step asks for, as step() dispatches them.
    const fast = (await sim.read(sim.fastBuf, Uint32Array, 4))[0] / 1000;
    const k = o.autoThinc ? Math.min(o.maxThinc, Math.max(1, Math.ceil(2 * fast * dt / (o.cfl * dx)))) : o.thinc;
    if (k !== sim.dispatched) { sim.dispatched = k; sim.writeParams(); }
    enc = device.createCommandEncoder(); pass = enc.beginComputePass();
    sim.runJob(pass, J.bodyMove);
    for (let m = 0; m < sim.dispatched; m++) for (const j of J.thinc[m][(sim.thincParity + m) & 1]) sim.runJob(pass, j);
    sim.thincParity ^= 1;
  } else {
    enc = device.createCommandEncoder(); pass = enc.beginComputePass();
    sim.runJob(pass, J.cut);
    if (!sim.grid.box) sim.runJob(pass, J.bodyHull[sim.phiCur]);
    for (const j of J.flood[sim.phiCur]) sim.runJob(pass, j);
    sim.runJob(pass, J.coef[sim.phiCur]);
    for (const Lv of sim.levels) sim.runJob(pass, Lv.build);
    for (const Lv of sim.levels) sim.runJob(pass, Lv.diag);
    sim.residual(pass);
    if (o.cycles === 2) sim.solveTwo(pass); else for (let c = 0; c < o.cycles; c++) sim.iterate(pass, c === 0, c === o.cycles - 1);
    sim.finish(pass);
  }
  pass.end(); device.queue.submit([enc.finish()]);
  await device.queue.onSubmittedWorkDone();
  if (share < 1) await idle((performance.now() - t0) * (1 / share - 1));
};
const T = +(flags.T || 0.4), every = +(flags.EVERY || 0.05), steps = Math.round(T / dt), per = Math.round(every / dt);
print(`grid ${nx}x${ny}x${nz}, dt 1/${Math.round(1 / dt)} s, ${o.autoThinc ? 'the sub-steps the speed asks for' : o.thinc + ' transport sub-step(s) a step'}`);
print('t[s]  pe+ke | in the interval: the transport changes ke by (in steps x y z, in steps z y x) | gravity and pressure change ke by | pe changes by');
let e0 = energy(await sim.read(sim.phiBuf), await readCarried());
const pe0 = e0[0];
let acc = [0, 0, 0, 0, 0];
for (let s = 1; s <= steps; s++) {
  const order = sim.thincParity;
  await run(true);
  const e1 = energy(await sim.read(sim.phiBuf), await readCarried());
  await run(false);
  const e2 = energy(await sim.read(sim.phiBuf), await readCarried());
  acc[0] += e1[1] - e0[1]; acc[1 + order] += e1[1] - e0[1]; acc[3] += e2[1] - e1[1]; acc[4] += e2[0] - e0[0];
  e0 = e2;
  if (s % per === 0) {
    const f = (x) => (x / pe0).toFixed(4);
    print(`${(s * dt).toFixed(2)}  ${f(e2[0] + e2[1])} | ${f(acc[0])} (${f(acc[1])}, ${f(acc[2])}) | ${f(acc[3])} | ${f(acc[4])}`);
    acc = [0, 0, 0, 0, 0];
  }
}
