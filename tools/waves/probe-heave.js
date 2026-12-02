// Time series for three cases under each contact variant.
const { sim } = app;
const res = {};
const zmaxFree = async () => {
  const s = await sim.readState(); const b = await sim.readBodiesNow();
  let mx = -1e9, mn = 1e9; const nx = sim.nx, nz = sim.nz;
  for (let j = 0; j < nz; j += 2) for (let i = 0; i < nx; i += 2) {
    const x = (i + 0.5) * sim.cellX - b[0], z = (j + 0.5) * sim.cellZ - b[2];
    if (x * x + z * z < 0.2 * 0.2) continue;
    const v = s[2 * (j * nx + i)]; mx = Math.max(mx, v); mn = Math.min(mn, v);
  }
  return [+b[1].toFixed(3), +b[5].toFixed(2), +mn.toFixed(3), +mx.toFixed(3)];
};
for (const variant of [0, 1, 2, 3]) {
  sim.variant = variant; sim.writeParams();
  const r = res['v' + variant] = {};
  // A: release from 10 cm below equilibrium.
  sim.writeState(new Float32Array(sim.nx * sim.nz * 2));
  sim.setBody(0, { pos: [2.4, -0.12, 1.2], radius: 0.17, density: 450 });
  sim.setControl(0, { grab: 0 });
  r.heave = [];
  for (let i = 0; i < 8; i++) { await run(15); r.heave.push(await zmaxFree()); }
  // B: straight drag at 0.3 m/s.  C: at 0.8 m/s.
  for (const [name, U] of [['slow', 0.3], ['fast', 0.8]]) {
    sim.writeState(new Float32Array(sim.nx * sim.nz * 2));
    sim.setBody(0, { pos: [1.0, -0.02, 1.2], radius: 0.17, density: 450 });
    await run(60);
    r[name] = [];
    for (let i = 0; i < 150; i++) {
      sim.setControl(0, { target: [1.0 + U * i / 60, 0, 1.2], grab: 1 });
      await run(1);
      if (i % 25 === 24) r[name].push(await zmaxFree());
    }
    sim.setControl(0, { grab: 0 });
  }
}
return res;
