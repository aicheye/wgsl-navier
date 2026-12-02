// First guess of the pressure solve. Compared: the last pressure, the last two
// extrapolated in time, and the combination of the last two or three that is
// closest to the solution in the energy norm (Galerkin projection).
// Prints the residual before any iteration and after each one.
const { Fluid, QUALITY_GRIDS, device, run, print, flags } = ctx;
const q = flags.Q || 'medium';
const sim = new Fluid(device, { ...QUALITY_GRIDS[q], nBodies: 1, maxRadius: 0.065, dt: 1 / +(flags.DT || 120) });
const [LX, , LZ] = sim.size;
sim.setBody(0, { pos: [LX / 2, 0.46, LZ / 2], radius: 0.065, density: 500 }); sim.setControl(0, {});
await run(sim, 60);
const submit = async (fn) => { const enc = device.createCommandEncoder(); const pass = enc.beginComputePass(); fn(pass); pass.end(); device.queue.submit([enc.finish()]); await device.queue.onSubmittedWorkDone(); };
const dot = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };
const norm = (r) => Math.sqrt(dot(r, r));
// Solve the small system G c = h by Gaussian elimination.
const solve = (G, h) => {
  const n = h.length, M = G.map((r, i) => [...r, h[i]]);
  for (let i = 0; i < n; i++) {
    let p = i; for (let r = i + 1; r < n; r++) if (Math.abs(M[r][i]) > Math.abs(M[p][i])) p = r;
    [M[i], M[p]] = [M[p], M[i]];
    for (let r = i + 1; r < n; r++) { const f = M[r][i] / M[i][i]; for (let c = i; c <= n; c++) M[r][c] -= f * M[i][c]; }
  }
  const x = new Array(n).fill(0);
  for (let i = n - 1; i >= 0; i--) { let s = M[i][n]; for (let c = i + 1; c < n; c++) s -= M[i][c] * x[c]; x[i] = s / M[i][i]; }
  return x;
};
let t = 0;
const per = Math.round(1 / 60 / sim.opts.dt);
const rows = [];
const residualOf = async (x) => { device.queue.writeBuffer(sim.p, 0, x); await submit((pass) => sim.residual(pass)); return sim.read(sim.r); };
for (let f = 0; f < +(flags.FRAMES || 160); f++) {
  t += 1 / 60;
  sim.setControl(0, { target: [LX / 2 + 0.4 * Math.sin(4.4 * t), 0.30 + 0.2 * Math.sin(6.2 * t), LZ / 2 + 0.13 * Math.sin(8.8 * t)], grab: flags.FREE ? 0 : 1 });
  if (f % 20 !== 19) { await run(sim, per, 2); continue; }
  await run(sim, per - 2, 2);
  const pm2 = await sim.read(sim.p);
  await run(sim, 1, 1);
  const pm1 = await sim.read(sim.p);
  await run(sim, 1, 1);
  await submit((pass) => sim.prepare(pass));
  const p0 = await sim.read(sim.p);
  const b = await residualOf(new Float32Array(p0.length));
  const mask = (v) => v.map((x, i) => (p0[i] === 0 ? 0 : x));
  const basis = [p0, mask(pm1), mask(pm2)];
  const S = [];
  for (const v of basis) { const r = await residualOf(v); S.push(r.map((x, i) => b[i] - x)); }
  const combo = (n) => {
    const c = solve(basis.slice(0, n).map((u, i) => basis.slice(0, n).map((v, j) => dot(u, S[j]))), basis.slice(0, n).map((u) => dot(u, b)));
    const x = new Float32Array(p0.length);
    for (let k = 0; k < n; k++) for (let i = 0; i < x.length; i++) x[i] += c[k] * basis[k][i];
    return [x, c];
  };
  const [x2, c2] = combo(2), [x3, c3] = combo(3);
  const guesses = { last: p0, extra: p0.map((v, i) => 2 * v - basis[1][i]), two: x2, three: x3 };
  const row = { c2, c3 };
  for (const [kind, guess] of Object.entries(guesses)) {
    const h = [norm(await residualOf(guess))];
    for (let k = 0; k < 2; k++) { await submit((pass) => sim.iterate(pass, k === 0, false)); h.push(norm(await sim.read(sim.r))); }
    row[kind] = h;
  }
  rows.push(row);
  // Finish this step as the page would, from the last pressure.
  device.queue.writeBuffer(sim.p, 0, p0);
  await submit((pass) => { sim.residual(pass); for (let c = 0; c < 2; c++) sim.iterate(pass, c === 0, c === 1); sim.finish(pass); });
}
print(q, 'dt 1/' + Math.round(1 / sim.opts.dt), flags.FREE ? 'ball free' : 'ball dragged', ' residual at start, after 1, after 2 iterations; last column: after 1 iteration relative to the last pressure after 2');
const f = (h) => h.map((v) => v.toExponential(1)).join(' ');
for (const r of rows) print('last', f(r.last), '| extrapolated', f(r.extra), '| two', f(r.two), '| three', f(r.three), '| coefficients', r.c2.map((v) => v.toFixed(2)).join(' '), '/', r.c3.map((v) => v.toFixed(2)).join(' '),
  '|', ['extra', 'two', 'three'].map((k) => (r[k][1] / r.last[2]).toFixed(2)).join(' '));
