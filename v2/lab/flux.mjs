// One solve and one sweep against an exact potential flow, with nothing
// moved in time: Phi = A cos(k x) cosh(k y) in a box, under a surface with
// slopes up to 1.4. psi is set to Phi at the crossings. The water that
// passes each grid line x = I per unit time is then known exactly,
//   F(I) = -A sin(k I) sinh(k eta(I)),
// and F(I + 1) - F(I) is the rate at which column I loses height.
// Prints, over the columns under the slope, the rms error of that rate and
// of its part two cells long (fourth difference over 16), both over the
// largest velocity times dx / a, so that a number that stays the same from
// one grid to the next is an error of a fixed number of cells in a fixed
// time, and a second-order scheme halves it with the cell.
//   node v2/lab/flux.mjs [--PER=10,20,40,80 --SET={...}]
import { Links2D } from './links2d.mjs';
const flags = Object.fromEntries(process.argv.slice(2).map((a) => a.replace(/^--/, '').split('=')));
for (const PER of (flags.PER || '10,20,40,80').split(',').map(Number)) {
  const NX = 8 * PER, NY = Math.round(3.2 * PER), dx = 0.05715 / PER, k = Math.PI / NX, A = 1;
  const sim = new Links2D({ nx: NX, ny: NY, dx, free: false, ...(flags.SET ? JSON.parse(flags.SET) : {}) });
  const eta = (x) => 0.4 * PER + 1.6 * PER * Math.exp(-((x / PER) ** 2)) + 0.137;
  for (let j = 0; j < NY; j++) for (let i = 0; i < NX; i++) { let s = 0; for (let q = 0; q < 64; q++) s += Math.min(1, Math.max(0, eta(i + (q + 0.5) / 64) - j)) / 64; sim.f[i + NX * j] = s; }
  const Phi = (x, y) => A * Math.cos(k * x) * Math.cosh(k * y) * dx * dx;
  sim.geometry();
  for (let j = 0; j < NY; j++) for (let i = 0; i < NX; i++) { const c = i + NX * j; if (sim.XU[c] === sim.XU[c]) sim.psU[c] = Phi(sim.XU[c], j + 0.5); if (sim.YV[c] === sim.YV[c]) sim.psV[c] = Phi(i + 0.5, sim.YV[c]); }
  sim.hubs(); sim.settle(); sim.started = true;
  let top = 0; for (let c = 0; c < NX * NY; c++) if (sim.KU[c] === 1) top = Math.max(top, Math.abs(sim.FU[c]), Math.abs(sim.FV[c]));
  // --MODE: 1 every face exact at its centre, 2 every face exact at the
  // centre of the water on it, 3 only the faces outside the solve exact (as
  // 2), 4 only the faces of the solve exact (as 2)
  const MODE = +(flags.MODE || 0), ux = (x, y) => -A * k * Math.sin(k * x) * Math.cosh(k * y);
  if (MODE) for (let j = 0; j < NY; j++) for (let i = 1; i < NX; i++) {
    const c = i + NX * j, K = sim.KU[c];
    if (!K || (MODE === 3 && K === 1) || (MODE === 4 && K !== 1)) continue;
    // the wet part of the face, from the exact surface
    const top = Math.min(1, Math.max(0, eta(i) - j));
    sim.FU[c] = ux(i, j + (MODE > 1 && top > 0 ? 0.5 * top : 0.5));
  }
  // The velocity the carry of psi uses at the crossings under the slope,
  // against the exact one: along the surface and across it.
  {
    const uy = (x, y) => A * k * Math.cos(k * x) * Math.sinh(k * y), M = Math.round(2.5 * PER);
    let sn = 0, st = 0, m = 0, wn = 0;
    const one = (x, y, cu, cv, c) => {
      if (x > M) return;
      const d = -2 * 1.6 * (x / PER) * Math.exp(-((x / PER) ** 2)), l = Math.hypot(1, d), tx = 1 / l, ty = d / l;
      sim.iu = cu[c] * dx; sim.iv = cv[c] * dx;
      const eu = sim.iu / dx - ux(x, y), ev = sim.iv / dx - uy(x, y), en = -eu * ty + ev * tx, et = eu * tx + ev * ty;
      if (flags.WHERE && Math.abs(en) / (top / PER) > +flags.WHERE) { const q = 2 * c + (cu === sim.cVx ? 1 : 0); console.log(`    ${cu === sim.cVx ? 'V' : 'U'} link at ${c % NX},${Math.floor(c / NX)}: crossing ${x.toFixed(3)},${y.toFixed(3)} theta ${(cu === sim.cVx ? sim.thV : sim.thU)[c].toExponential(2)} slope ${d.toFixed(2)} error across ${(en / (top / PER)).toFixed(3)} along ${(et / (top / PER)).toFixed(3)} own ${(sim.sA[q]).toFixed(4)} used ${sim.sQ[q].toFixed(4)} exact ${(-ux(x, y) * ty + uy(x, y) * tx).toFixed(4)}`); }
      sn += en * en; st += et * et; m++; wn = Math.max(wn, Math.abs(en));
    };
    for (let j = 0; j < NY; j++) for (let i = 0; i < NX; i++) { const c = i + NX * j; if (sim.XU[c] === sim.XU[c]) one(sim.XU[c], j + 0.5, sim.cUx, sim.cUy, c); if (sim.YV[c] === sim.YV[c]) one(i + 0.5, sim.YV[c], sim.cVx, sim.cVy, c); }
    console.log(`  velocity at the crossings, error over largest velocity x dx / a: across the surface rms ${(Math.sqrt(sn / m) / (top / PER)).toFixed(3)} worst ${(wn / (top / PER)).toFixed(3)}, along it rms ${(Math.sqrt(st / m) / (top / PER)).toFixed(3)}`);
  }
  const dt = +(flags.S || 1e-4) / top; sim.faces(dt);
  const cc = new Float64Array(NX * NY); for (let c = 0; c < NX * NY; c++) cc[c] = sim.kind[c];
  sim.advect(0, cc);
  const F = new Float64Array(NX + 1), E = new Float64Array(NX + 1);
  for (let I = 1; I < NX; I++) { for (let j = 0; j < NY; j++) F[I] += sim.flux[I + NX * j] / dt; E[I] = -A * Math.sin(k * I) * Math.sinh(k * eta(I)); }
  const M = Math.round(2.5 * PER), err = (i) => (F[i + 1] - F[i]) - (E[i + 1] - E[i]), scale = top / PER;
  let s = 0, s4 = 0, m = 0, worst = 0;
  for (let i = 2; i < M; i++) { const e = err(i), d = (err(i - 2) - 4 * err(i - 1) + 6 * e - 4 * err(i + 1) + err(i + 2)) / 16; s += e * e; s4 += d * d; m++; worst = Math.max(worst, Math.abs(e)); }
  console.log(`${PER} cells per a: rate of height, error rms ${(Math.sqrt(s / m) / scale).toFixed(4)}, two cells long ${(Math.sqrt(s4 / m) / scale).toFixed(4)}, worst ${(worst / scale).toFixed(4)} (of largest velocity x dx / a)`);
  if (flags.SHOW) console.log(Array.from({ length: Math.min(M, 30) }, (_, i) => (err(i) / scale).toFixed(2)).join(' '));
}
