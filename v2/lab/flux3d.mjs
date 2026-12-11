// The surface's velocity of links3d.mjs against an exact potential flow,
// with nothing moved in time: Phi = A cos(kx x) cos(kz z) cosh(k y) in a
// box, under a round hump in the corner with slopes up to 1.4. psi is set
// to Phi at the crossings and one solve is made.
// Prints the rms and the worst error of the velocity at the crossings
// within 2.5 a of the corner, across the surface and along it, over the
// largest velocity times dx / a: a number that stays the same from one grid
// to the next is first order, one that halves is second order.
//   node v2/lab/flux3d.mjs [--PER=5,10,20 --SET={...} --WHERE=0.5]
import { Links3D } from './links3d.mjs';
const flags = Object.fromEntries(process.argv.slice(2).map((a) => a.replace(/^--/, '').split('=')));
for (const PER of (flags.PER || '5,10,20').split(',').map(Number)) {
  const NX = 4 * PER, NZ = NX, NY = Math.round(3.2 * PER), dx = 0.05715 / PER, kx = Math.PI / NX, kz = Math.PI / NZ, k = Math.hypot(kx, kz);
  const sim = new Links3D({ nx: NX, ny: NY, nz: NZ, dx, ...(flags.SET ? JSON.parse(flags.SET) : {}) });
  const eta = (x, z) => 0.4 * PER + 1.6 * PER * Math.exp(-((x / PER) ** 2) - (z / PER) ** 2) + 0.137;
  for (let kk = 0; kk < NZ; kk++) for (let j = 0; j < NY; j++) for (let i = 0; i < NX; i++) {
    let fill = 0;
    for (let b = 0; b < 8; b++) for (let a = 0; a < 8; a++) fill += Math.min(1, Math.max(0, eta(i + (a + 0.5) / 8, kk + (b + 0.5) / 8) - j)) / 64;
    sim.f[i + NX * (j + NY * kk)] = fill;
  }
  const Phi = (x, y, z) => Math.cos(kx * x) * Math.cos(kz * z) * Math.cosh(k * y) * dx * dx;
  const grad = (x, y, z) => [-kx * Math.sin(kx * x) * Math.cos(kz * z) * Math.cosh(k * y), k * Math.cos(kx * x) * Math.cos(kz * z) * Math.sinh(k * y), -kz * Math.cos(kx * x) * Math.sin(kz * z) * Math.cosh(k * y)];
  sim.geometry();
  const { links, X, ps } = sim, pos = [0, 0, 0];
  const place = (ax, c) => { pos[0] = c % NX + 0.5; pos[1] = Math.floor(c / NX) % NY + 0.5; pos[2] = Math.floor(c / (NX * NY)) + 0.5; pos[ax] = X[ax][c]; };
  for (let l = 0; l < links.length; l += 2) { place(links[l], links[l + 1]); ps[links[l]][links[l + 1]] = Phi(pos[0], pos[1], pos[2]); }
  sim.hubs(); sim.settle(); sim.started = true;
  let top = 0; for (let a = 0; a < 3; a++) for (let c = 0; c < sim.n; c++) if (sim.K[a][c] === 1) top = Math.max(top, Math.abs(sim.W[a][c]));
  const scale = top / PER, vel = sim.iv;
  let sn = 0, st = 0, m = 0, wn = 0, wt = 0;
  for (let l = 0; l < links.length; l += 2) {
    const ax = links[l], c = links[l + 1], li = l >> 1;
    place(ax, c);
    if (Math.hypot(pos[0], pos[2]) > 2.5 * PER) continue;
    // the exact normal of the surface y = eta(x, z)
    const e = 1.6 * PER * Math.exp(-((pos[0] / PER) ** 2) - (pos[2] / PER) ** 2), n = [2 * pos[0] / PER ** 2 * e, 1, 2 * pos[2] / PER ** 2 * e], ln = Math.hypot(...n);
    const u = [sim.cv[3 * li], sim.cv[3 * li + 1], sim.cv[3 * li + 2]];
    const g = grad(pos[0], pos[1], pos[2]), d = [u[0] - g[0], u[1] - g[1], u[2] - g[2]];
    const en = (d[0] * n[0] + d[1] * n[1] + d[2] * n[2]) / ln, et = Math.sqrt(Math.max(0, d[0] ** 2 + d[1] ** 2 + d[2] ** 2 - en * en));
    sn += en * en; st += et * et; m++; wn = Math.max(wn, Math.abs(en)); wt = Math.max(wt, et);
    if (flags.WHERE && Math.max(Math.abs(en), et) / scale > +flags.WHERE) console.log(`    axis ${ax} at ${pos.map((p) => p.toFixed(2)).join(',')}: across ${(en / scale).toFixed(2)} along ${(et / scale).toFixed(2)}, theta ${sim.th[ax][c].toFixed(3)}`);
  }
  console.log(`${PER} cells per a, ${m} crossings: velocity error over largest velocity x dx / a: across the surface rms ${(Math.sqrt(sn / m) / scale).toFixed(3)} worst ${(wn / scale).toFixed(3)}, along it rms ${(Math.sqrt(st / m) / scale).toFixed(3)} worst ${(wt / scale).toFixed(3)}`);
}
