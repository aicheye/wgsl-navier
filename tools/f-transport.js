// The transport alone, on velocity fields whose answer is known. The tool
// writes the water, the velocity that moves it and the velocity that is
// carried, runs the passes of one step's transport and nothing else, and
// compares. Cells of 1 cm, a step of 1/100 s: a velocity of C m/s crosses C
// cells a step. --C (default 2.3), --K transport sub-steps (default 1).
//   --CASE=shift  the tank full of water moving at C along x; the carried
//                 velocity has a bump 12 cells wide in each component, which
//                 must arrive C cells further on with its shape
//   --CASE=film   a slab of water 2 cells thick (--THICK) and 40 long on the
//                 floor, moving at C along x, the air at --AIR times that
//                 (default 1). It must move on with its velocity unchanged.
//   --CASE=ramp   the same slab with a velocity that rises linearly from
//                 0.5 C at its tail to C at its front, in the air as well
// Printed: the water's momentum and kinetic energy after over before, and
// the velocities of the slab's lowest row along x.
const { Fluid, device, print, flags } = ctx;
const nx = 128, ny = 32, nz = 16, C = +(flags.C || 2.3), K = +(flags.K || 1), kind = flags.CASE || 'shift';
const AIR = +(flags.AIR ?? 1), THICK = +(flags.THICK || 2), STEPS = +(flags.STEPS || 1);
const sim = new Fluid(device, { nx, ny, nz, lx: 1.28, depth: 0, dt: 0.01, nBodies: 0, autoThinc: false, thinc: K, readCarried: true });
const n = nx * ny * nz, I = (i, j, k) => i + nx * (j + ny * k);
const I0 = 24, I1 = 64;
const water = (i, j) => (kind === 'shift' ? 1 : (j < Math.floor(THICK) ? 1 : j < THICK ? THICK - Math.floor(THICK) : 0) * (i >= I0 && i < I1 ? 1 : 0));
sim.reset((x, y) => water(Math.floor(x / 0.01), Math.floor(y / 0.01)));
const bump = (x, x0) => Math.exp(-(((x - x0) / 6) ** 2));
// Velocity along x at position x (in cells) of row j.
const ux = (x, j) => {
  if (kind === 'shift') return C;
  const w = j < THICK ? 1 : AIR;
  if (kind === 'ramp') return w * C * Math.min(1, Math.max(0.5, 0.5 + 0.5 * (x - I0) / (I1 - I0)));
  return w * C;
};
const adv = [0, 1, 2].map(() => new Float32Array(n)), car = new Float32Array(4 * n);
for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
  const c = I(i, j, k);
  adv[0][c] = i === 0 ? 0 : ux(i, j);
  if (kind === 'shift') { car[4 * c] = bump(i, 40); car[4 * c + 1] = j === 0 ? 0 : bump(i + 0.5, 44); car[4 * c + 2] = k === 0 ? 0 : bump(i + 0.5, 48); }
  else car[4 * c] = adv[0][c];
}
for (let d = 0; d < 3; d++) device.queue.writeBuffer(sim.vel[d], 0, adv[d]);
device.queue.writeTexture({ texture: sim.carried[0] }, car, { bytesPerRow: nx * 16, rowsPerImage: ny }, [nx, ny, nz]);
const readCarried = async () => {
  const buf = device.createBuffer({ size: n * 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const enc = device.createCommandEncoder();
  enc.copyTextureToBuffer({ texture: sim.carried[0] }, { buffer: buf, bytesPerRow: nx * 16, rowsPerImage: ny }, [nx, ny, nz]);
  device.queue.submit([enc.finish()]);
  await buf.mapAsync(GPUMapMode.READ);
  const a = new Float32Array(buf.getMappedRange().slice(0)); buf.unmap(); buf.destroy();
  return a;
};
// Momentum along x and kinetic energy of the water: a face has the mean of its two cells' fractions.
const sums = (phi, v) => {
  let mom = 0, ke = 0, vol = 0;
  const str = [1, nx, nx * ny];
  for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    const c = I(i, j, k), q = [i, j, k];
    vol += phi[c];
    for (let d = 0; d < 3; d++) {
      if (q[d] === 0) continue;
      const m = 0.5 * (Math.min(1, Math.max(0, phi[c])) + Math.min(1, Math.max(0, phi[c - str[d]])));
      if (d === 0) mom += m * v[4 * c];
      ke += 0.5 * m * v[4 * c + d] ** 2;
    }
  }
  return [mom, ke, vol];
};
const transport = async () => {
  const enc = device.createCommandEncoder(), pass = enc.beginComputePass(), J = sim.jobs;
  sim.phi0 = null;
  if (K !== sim.dispatched) { sim.dispatched = K; sim.writeParams(); }
  sim.runJob(pass, J.bodyMove);
  for (let m = 0; m < sim.dispatched; m++) for (const j of J.thinc[m][(sim.thincParity + m) & 1]) sim.runJob(pass, j);
  sim.thincParity ^= 1;
  pass.end(); device.queue.submit([enc.finish()]);
  await device.queue.onSubmittedWorkDone();
};
const phi0 = await sim.read(sim.phiBuf), s0 = sums(phi0, car);
for (let s = 0; s < STEPS; s++) await transport();
const phi1 = await sim.read(sim.phiBuf), v1 = await readCarried(), s1 = sums(phi1, v1);
print(`${kind}: ${C} cells a step in ${K} sub-step(s), ${STEPS} step(s)`);
print(`water ${(s1[2] / s0[2]).toFixed(6)}  momentum ${(s1[0] / s0[0]).toFixed(5)}  kinetic energy ${(s1[1] / s0[1]).toFixed(5)}`);
if (kind === 'shift') {
  const err = [0, 0, 0], shift = C * STEPS;
  for (let i = 8; i < nx - 8; i++) {
    const c = I(i, 4, 4);
    err[0] = Math.max(err[0], Math.abs(v1[4 * c] - bump(i - shift, 40)));
    err[1] = Math.max(err[1], Math.abs(v1[4 * c + 1] - bump(i + 0.5 - shift, 44)));
    err[2] = Math.max(err[2], Math.abs(v1[4 * c + 2] - bump(i + 0.5 - shift, 48)));
  }
  print(`largest difference from the bump moved ${shift} cells, of its height: along the motion ${err[0].toFixed(4)}, across it ${err[1].toFixed(4)} ${err[2].toFixed(4)}`);
} else {
  const row = (a, st, j) => { let s = ''; for (let i = I0 - 4; i < I1 + 6 + Math.ceil(C * STEPS); i++) s += ' ' + a[st * I(i, j, 4)].toFixed(2); return s; };
  print('fraction, lowest row:' + row(phi1, 1, 0));
  print('u before, lowest row:' + row(car, 4, 0));
  print('u after,  lowest row:' + row(v1, 4, 0));
  print(`u after,  row ${Math.ceil(THICK) - 1}:` + row(v1, 4, Math.ceil(THICK) - 1));
  print(`u after,  row ${Math.ceil(THICK)} (air):` + row(v1, 4, Math.ceil(THICK)));
}
