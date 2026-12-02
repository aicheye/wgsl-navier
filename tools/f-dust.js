// Histogram of the air fraction in cells below the surface after a drag.
const { Fluid, QUALITY_GRIDS, device, run, print, flags } = ctx;
const q = flags.Q || 'high';
const sim = new Fluid(device, { ...QUALITY_GRIDS[q], nBodies: 1, maxRadius: 0.065, autoThinc: true, dt: 1 / 60, ...(flags.V ? { thincVariant: flags.V } : {}) });
const [LX, , LZ] = sim.size, g = sim.grid;
sim.setBody(0, { pos: [LX / 2, 0.46, LZ / 2], radius: 0.065, density: 500 }); sim.setControl(0, {});
await run(sim, 30);
let t = 0;
const hist = async (label) => {
  const phi = await sim.read(sim.phiBuf);
  const edges = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 0.1, 0.5, 1.0001];
  const h = new Array(edges.length + 1).fill(0); let n = 0, air = 0;
  const jmax = Math.floor(0.25 / g.dx);   // well below the surface at 0.36 m
  for (let k = 0; k < g.nz; k++) for (let j = 0; j < jmax; j++) for (let i = 0; i < g.nx; i++) {
    const a = 1 - phi[i + g.nx * (j + g.ny * k)]; n++; air += Math.max(a, 0);
    let b = 0; while (b < edges.length && a >= edges[b]) b++; h[b]++;
  }
  print(label, 'cells below 0.25 m by air fraction: <1e-6', ...h.map((v, i) => (i ? '<' + edges[i] + ': ' : '') + (100 * v / n).toFixed(1) + '%').slice(0, -1), '| mean air', (air / n).toExponential(2));
};
await hist('start');
for (let f = 0; f < 480; f++) {
  t += 1 / 60;
  if (f < 240) sim.setControl(0, { target: [LX / 2 + 0.4 * Math.sin(4.4 * t), 0.30 + 0.2 * Math.sin(6.2 * t), LZ / 2 + 0.13 * Math.sin(8.8 * t)], grab: 1 }); else sim.setControl(0, {});
  await run(sim, 1, 2);
  if (f % 120 === 119) await hist(`t ${(t).toFixed(0)} s${f >= 240 ? ' (released)' : ''}`);
}
