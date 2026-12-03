// Share of 4x4x4 blocks whose volume fraction is exactly 0 (or exactly 1),
// and of those whose two neighbours along an axis are the same: the blocks a
// transport pass along that axis could leave alone.
// usage: node tools/fprobe.mjs tools/f-blocks.js [--Q=high]
const { Fluid, QUALITY_GRIDS, device, run, print, flags } = ctx;
const sim = new Fluid(device, { ...QUALITY_GRIDS[flags.Q || 'high'], nBodies: 1, maxRadius: 0.065, autoThinc: true, dt: 1 / 60 });
const [LX, , LZ] = sim.size, g = sim.grid, { nx, ny, nz } = g, bx = nx / 4, by = ny / 4, bz = nz / 4;
sim.setBody(0, { pos: [LX / 2, 0.30, LZ / 2], radius: 0.065, density: 500 }); sim.setControl(0, {});
await run(sim, 60, 4);
const report = async (tag) => {
  const phi = new Float32Array(await sim.read(sim.phi[sim.phiCur]));
  const z = new Uint8Array(bx * by * bz), o = new Uint8Array(bx * by * bz);
  for (let k = 0; k < bz; k++) for (let j = 0; j < by; j++) for (let i = 0; i < bx; i++) {
    let allZ = 1, allO = 1;
    for (let c = 0; c < 64 && (allZ || allO); c++) { const v = phi[4 * i + (c & 3) + nx * (4 * j + ((c >> 2) & 3) + ny * (4 * k + (c >> 4)))]; if (v !== 0) allZ = 0; if (v !== 1) allO = 0; }
    z[i + bx * (j + by * k)] = allZ; o[i + bx * (j + by * k)] = allO;
  }
  const share = (m) => [1, bx, bx * by].map((st, d) => { let n = 0; const lim = [bx, by, bz][d];
    for (let k = 0; k < bz; k++) for (let j = 0; j < by; j++) for (let i = 0; i < bx; i++) { const q = i + bx * (j + by * k), p = [i, j, k][d]; if (m[q] && (p === 0 || m[q - st]) && (p === lim - 1 || m[q + st])) n++; }
    return (100 * n / m.length).toFixed(0); });
  const cnt = (m) => (100 * m.reduce((a, b) => a + b, 0) / m.length).toFixed(0);
  print(tag, `all-zero blocks ${cnt(z)}% (skippable along x y z: ${share(z).join(' ')}%)  all-one blocks ${cnt(o)}% (${share(o).join(' ')}%)`);
};
await report('still');
let t = 0;
for (let f = 1; f <= 360; f++) {
  t += 1 / 60;
  if (t < 4) sim.setControl(0, { target: [LX / 2 + 0.4 * Math.sin(4.4 * t), 0.30 + 0.2 * Math.sin(6.2 * t), LZ / 2 + 0.13 * Math.sin(8.8 * t)], grab: 1 }); else sim.setControl(0, {});
  await run(sim, 1, 1);
  if (f % 60 === 0) await report(`t ${t.toFixed(0)} s`);
}
