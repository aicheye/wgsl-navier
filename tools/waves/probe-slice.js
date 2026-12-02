const { sim } = app;
const U = Number(globalThis.SPEED ?? 0.3);
sim.writeState(new Float32Array(sim.nx * sim.nz * 2));
sim.setBody(0, { pos: [1.0, 0.0, 1.2], radius: 0.17, density: 450 });
const out = [];
const slice = async (label) => {
  const s = await sim.readState(); const b = await sim.readBodiesNow();
  const j = Math.floor(b[2] / sim.cellZ);
  const i0 = Math.floor(b[0] / sim.cellX);
  const row = [];
  for (let i = i0 - 120; i <= i0 + 120; i += 6) row.push((s[2 * (j * sim.nx + i)] * 100).toFixed(1));
  let mx = 0; for (let i = 0; i < sim.nx * sim.nz; i++) mx = Math.max(mx, Math.abs(s[2 * i]));
  out.push(label + ' y=' + b[1].toFixed(3) + ' vy=' + b[5].toFixed(2) + ' level=' + b[11].toFixed(3) + ' F=' + [b[8], b[9], b[10]].map((x) => x.toFixed(0)).join(',') + ' sub=' + b[18].toFixed(2) + ' max|z|=' + (mx * 100).toFixed(1) + 'cm : ' + row.join(' '));
};
for (let i = 0; i < 6; i++) { await run(20); await slice('settle' + i); }
await run(240);
await slice('rest');
for (let i = 0; i < 180; i++) {
  sim.setControl(0, { target: [1.0 + U * i / 60, 0, 1.2], grab: 1 });
  await run(1);
  if (i === 20 || i === 60 || i === 119 || i === 179) await slice('t' + i);
}
return out.join('\n');
