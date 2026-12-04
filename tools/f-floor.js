// Force on the floor against the weight of the water, in a dam break. The
// mean over a time window of both, as pressures over the floor's area, must
// be equal when the water's centre of mass has no mean vertical acceleration
// over the window. A scheme that makes kinetic energy shows as a floor
// pressure above the weight.
//   --S=dam    a column 1.228 x 0.55 m in a tank 3.22 m long (128x40x40)
//   --S=still  water 0.2 m deep at rest
//   --S=slosh  the same with its first sloshing mode, --AMP metres high
//   --T0, --T1: the window in seconds; --DT: steps per second
//   node tools/fprobe.mjs tools/f-floor.js --S=dam --DT=960 --T0=3 --T1=6
const { Fluid, device, run, print, flags } = ctx;
const nx = 128, ny = 40, nz = +(flags.NZ || 40);
const sim = new Fluid(device, { nx, ny, nz, lx: 3.22, depth: 0, dt: 1 / +(flags.DT || 480), nBodies: 0, autoThinc: true, ...(flags.OPTS ? JSON.parse(flags.OPTS) : {}) });
const g = sim.grid, dx = g.dx, [LX] = sim.size;
const cover = (edge, c) => Math.min(1, Math.max(0, (edge - (c - 0.5 * dx)) / dx));
const S = flags.S || 'dam';
if (S === 'dam') sim.reset((x, y) => cover(1.228, x) * cover(0.55, y));
if (S === 'still') sim.reset((x, y) => cover(0.2, y));
if (S === 'slosh') sim.reset((x, y) => cover(0.2 + +(flags.AMP || 0.02) * Math.cos(Math.PI * x / LX), y));
// The solver's unknown is pressure times (1/120 s) / dx.
const dt = sim.opts.dt, PA = dx * 120, T0 = +(flags.T0 || 3), T1 = +(flags.T1 || 6), every = +(flags.EVERY || Math.max(1, Math.round(0.02 / dt)));
await run(sim, Math.round(T0 / dt), 8);
let n = 0, sp = 0, sw = 0, sp2 = 0; const bins = [];
const N = Math.round((T1 - T0) / dt / every);
for (let s = 0; s < N; s++) {
  await run(sim, every, every);
  const [phi, p] = await Promise.all([sim.read(sim.phiBuf), sim.read(sim.p)]);
  let w = 0, f = 0;
  for (let c = 0; c < sim.n; c++) w += phi[c];
  // The pressure is at the centre of the cells on the floor; the half cell
  // of water below it adds its weight.
  for (let k = 0; k < nz; k++) for (let i = 0; i < nx; i++) f += p[sim.sidx(i, 0, k)] + 998 * 9.81 * 0.5 * dx * Math.min(1, phi[i + nx * ny * k]) / PA;
  const pf = f * PA / (nx * nz), pw = 998 * 9.81 * w * dx / (nx * nz);
  sp += pf; sw += pw; sp2 += (pf - pw) ** 2; n++;
  const b = Math.floor(s * 6 / N); (bins[b] ||= [0, 0])[0] += pf - pw; bins[b][1]++;
}
print(`${S} dt 1/${Math.round(1 / dt)} s, ${T0} to ${T1} s, a sample every ${every} steps: floor ${(sp / n).toFixed(1)} Pa, weight ${(sw / n).toFixed(1)} Pa, excess ${((sp - sw) / n).toFixed(1)} Pa, rms of the excess of one sample ${Math.sqrt(sp2 / n).toFixed(0)}; six parts of the window: ${bins.map((b) => (b[0] / b[1]).toFixed(0)).join(' ')}`);
