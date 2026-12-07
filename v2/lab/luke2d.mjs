// A two-dimensional lab for the v2 technique: the water is two scalars per
// cell, the volume fraction f and a velocity potential phi. No velocity is
// stored. One step:
//   1. face velocities are differences of phi; f moves with them (PLIC,
//      split, conservative);
//   2. phi* = phi - dt (K + g y), Bernoulli without pressure (K: kinetic
//      energy per unit mass);
//   3. in the cells that are at least half full, phi = phi* - q with q =
//      dt p / rho from one Poisson solve that makes phi discretely harmonic
//      there, with p = 0 at the interface, placed within the cell pair
//      (ghost fluid);
//   4. the cells next to them take phi* less the pressure continued through
//      the interface; cells with water and no such neighbour take phi*
//      (free flight); a halo of empty cells continues phi outward.
// x is across, y is up, cell (i, j) has its centre at ((i + 1/2) dx,
// (j + 1/2) dx), the box has solid walls and an open top.
export class Luke2D {
  constructor({ nx, ny, dx, g = 9.81, halo = 3, order = 2, tol = 1e-10, maxIter = 4000, gauge = true }) {
    Object.assign(this, { nx, ny, dx, g, halo, order, tol, maxIter, gauge });
    const n = this.n = nx * ny;
    this.f = new Float64Array(n); this.phi = new Float64Array(n);
    this.kind = new Uint8Array(n);          // 0 outside the band, 1 water (f >= 1/2), 2 active, 3 halo
    this.q = new Float64Array(n);           // dt p / rho of the last solve
    this.t = 0; this.steps = 0; this.iters = 0; this.work = 0;
    this.solid = null;                      // optional: Uint8Array, 1 in solid cells
    this.label = new Int32Array(n).fill(-1);
    this.sweep = 0;
  }
  // The fraction of the unit square with m1 x + m2 y <= alpha, m1, m2 >= 0.
  static area(m1, m2, alpha) {
    if (alpha <= 0) return 0;
    if (alpha >= m1 + m2) return 1;
    const a = Math.min(m1, m2), b = Math.max(m1, m2);
    if (a < 1e-12 * b) return alpha / b;
    if (alpha < a) return alpha * alpha / (2 * a * b);
    if (alpha < b) return (alpha - 0.5 * a) / b;
    const r = a + b - alpha; return 1 - r * r / (2 * a * b);
  }
  static alphaOf(m1, m2, f) {
    const a = Math.min(m1, m2), b = Math.max(m1, m2);
    if (a < 1e-12 * b) return f * b;
    const f1 = a / (2 * b);
    if (f < f1) return Math.sqrt(2 * a * b * f);
    if (f <= 1 - f1) return f * b + 0.5 * a;
    return a + b - Math.sqrt(2 * a * b * (1 - f));
  }
  at(i, j) { const { nx, ny } = this; return Math.min(nx - 1, Math.max(0, i)) + nx * Math.min(ny - 1, Math.max(0, j)); }
  // The normal of the interface in each cell, out of the water, by Youngs'
  // differences; walls mirror f.
  normals() {
    const { nx, ny, f } = this, mx = this.mx ??= new Float64Array(this.n), my = this.my ??= new Float64Array(this.n);
    for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      const F = (a, b) => f[this.at(i + a, j + b)];
      mx[i + nx * j] = -((F(1, 1) + 2 * F(1, 0) + F(1, -1)) - (F(-1, 1) + 2 * F(-1, 0) + F(-1, -1)));
      my[i + nx * j] = -((F(1, 1) + 2 * F(0, 1) + F(-1, 1)) - (F(1, -1) + 2 * F(0, -1) + F(-1, -1)));
    }
  }
  // Water (in cells) of cell c inside the strip of width s at its upper
  // (side = 1) or lower (side = -1) end along axis d.
  strip(c, d, side, s) {
    const fc = this.f[c];
    if (fc <= 1e-12) return 0;
    if (fc >= 1 - 1e-12) return s;
    let m1 = d === 0 ? this.mx[c] : this.my[c], m2 = d === 0 ? this.my[c] : this.mx[c];
    let x0 = side > 0 ? 1 - s : 0, x1 = side > 0 ? 1 : s;
    if (m1 < 0) { m1 = -m1; [x0, x1] = [1 - x1, 1 - x0]; }
    m2 = Math.abs(m2);
    const sum = m1 + m2;
    if (sum < 1e-14) return fc * s;
    m1 /= sum; m2 /= sum;
    const alpha = Luke2D.alphaOf(m1, m2, fc);
    return s * Luke2D.area(m1 * s, m2, alpha - m1 * x0);
  }
  // Face velocities times dt / dx: U[c] on the lower x face of c, V[c] on
  // the lower y face.
  faces(dt) {
    const { nx, ny, n, phi, kind, dx } = this, U = this.U ??= new Float64Array(n), V = this.V ??= new Float64Array(n), k = dt / (dx * dx);
    U.fill(0); V.fill(0);
    for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      const c = i + nx * j;
      if (!kind[c]) continue;
      if (i > 0 && kind[c - 1] && this.joined(c, c - 1)) U[c] = (phi[c] - phi[c - 1]) * k;
      if (j > 0 && kind[c - nx] && this.joined(c, c - nx)) V[c] = (phi[c] - phi[c - nx]) * k;
    }
  }
  // Two cells of the band may be differenced when they do not belong to two
  // different bodies of water.
  joined(a, b) { const la = this.label[a], lb = this.label[b]; return la < 0 || lb < 0 || la === lb; }
  // Move f along axis d with the face velocities, conservatively.
  advect(d, cc) {
    const { nx, ny, n, f } = this, W = d === 0 ? this.U : this.V, st = d === 0 ? 1 : nx;
    const flux = this.flux ??= new Float64Array(n);
    this.normals();
    for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      const c = i + nx * j, s = W[c];
      flux[c] = s > 0 ? this.strip(c - st, d, 1, s) : s < 0 ? -this.strip(c, d, -1, -s) : 0;
    }
    for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      const c = i + nx * j, last = d === 0 ? i === nx - 1 : j === ny - 1;
      const out = last ? 0 : flux[c + st], so = last ? 0 : W[c + st];
      f[c] += flux[c] - out + cc[c] * (so - W[c]);
    }
  }
  // Classes of cells from f, and the band around them.
  classify() {
    const { nx, ny, n, f, kind, halo } = this, solid = this.solid;
    const dist = this.dist ??= new Int32Array(n);
    const queue = this.queue ??= new Int32Array(n);
    let head = 0, tail = 0;
    for (let c = 0; c < n; c++) { if (f[c] < 1e-10) f[c] = 0; else if (f[c] > 1 - 1e-10) f[c] = 1; }
    for (let c = 0; c < n; c++) kind[c] = solid && solid[c] ? 0 : f[c] >= 0.5 ? 1 : 0;
    for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      const c = i + nx * j;
      if (kind[c] === 1 || (solid && solid[c])) continue;
      const near = (i > 0 && kind[c - 1] === 1) || (i < nx - 1 && kind[c + 1] === 1) || (j > 0 && kind[c - nx] === 1) || (j < ny - 1 && kind[c + nx] === 1);
      if (near || f[c] > 0) kind[c] = 2;
    }
    dist.fill(-1);
    for (let c = 0; c < n; c++) if (kind[c]) { dist[c] = 0; queue[tail++] = c; }
    this.first = tail;
    while (head < tail) {
      const c = queue[head++], i = c % nx, j = (c - i) / nx;
      if (dist[c] >= halo) continue;
      for (const [a, b] of [[-1, 0], [1, 0], [0, -1], [0, 1]]) {
        const x = i + a, y = j + b;
        if (x < 0 || x >= nx || y < 0 || y >= ny) continue;
        const m = x + nx * y;
        if (dist[m] >= 0 || (solid && solid[m])) continue;
        dist[m] = dist[c] + 1; kind[m] = 3; queue[tail++] = m;
      }
    }
    this.count = tail;
  }
  // Continue phi into the halo, a layer at a time: along each axis, the
  // line through the two cells behind, or the value of the one behind.
  extend(had) {
    const { nx, ny, phi, dist, queue } = this;
    for (let q = this.first; q < this.count; q++) {
      const c = queue[q], i = c % nx, j = (c - i) / nx, dc = dist[c];
      if (had && had[c]) continue;
      let sum = 0, cnt = 0;
      for (const [a, b] of [[-1, 0], [1, 0], [0, -1], [0, 1]]) {
        const x = i + a, y = j + b;
        if (x < 0 || x >= nx || y < 0 || y >= ny) continue;
        const m = x + nx * y;
        if (dist[m] < 0 || dist[m] >= dc) continue;
        const x2 = x + a, y2 = y + b, m2 = x2 + nx * y2;
        const two = x2 >= 0 && x2 < nx && y2 >= 0 && y2 < ny && dist[m2] >= 0 && dist[m2] <= dist[m] && this.joined(m, m2);
        sum += two ? 2 * phi[m] - phi[m2] : phi[m]; cnt++;
      }
      if (cnt) phi[c] = sum / cnt;
    }
  }
  // Where the interface lies between the centre of water cell c and the
  // centre of its neighbour m along axis d, as a share of dx from c.
  theta(c, m, d) {
    const { f, mx, my } = this, a = Math.abs(d === 0 ? mx[c] + mx[m] : my[c] + my[m]), b = Math.abs(d === 0 ? my[c] + my[m] : mx[c] + mx[m]);
    const t = a >= b ? f[c] - 0.5 + f[m] : (f[c] - 0.5) / Math.max(f[c] - f[m], 1e-12);
    return Math.min(1, Math.max(1e-3, t));
  }
  // Bodies of water: cells that hold water or are water's neighbours,
  // joined through faces with water on a side. The potential of a body is
  // defined up to a constant; when two bodies meet, the smaller one is
  // shifted by the mean difference across the faces where they meet.
  bodies() {
    const { nx, ny, n, kind, f, label, phi } = this;
    const old = this.oldLabel ??= new Int32Array(n);
    old.set(label);
    const parent = this.parent ??= new Int32Array(n);
    for (let c = 0; c < n; c++) parent[c] = c;
    const find = (a) => { while (parent[a] !== a) { parent[a] = parent[parent[a]]; a = parent[a]; } return a; };
    const wet = (c) => kind[c] === 1 || (kind[c] === 2 && f[c] > 0);
    const links = [];
    for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      const c = i + nx * j;
      if (!wet(c)) continue;
      for (const m of [i < nx - 1 ? c + 1 : -1, j < ny - 1 ? c + nx : -1]) {
        if (m < 0 || !wet(m)) continue;
        // Two cells are one body when one of them is at least half full.
        if (kind[c] !== 1 && kind[m] !== 1) continue;
        if (old[c] >= 0 && old[m] >= 0 && old[c] !== old[m]) links.push([c, m]);
        const a = find(c), b = find(m); if (a !== b) parent[b] = a;
      }
    }
    // Shift bodies that have just met. Sizes by the old labels.
    if (links.length) {
      const size = new Map();
      for (let c = 0; c < n; c++) if (old[c] >= 0) size.set(old[c], (size.get(old[c]) || 0) + f[c]);
      const group = new Map();
      for (const [c, m] of links) {
        const a = old[c], b = old[m], big = size.get(a) >= size.get(b) ? a : b, small = big === a ? b : a;
        const key = small + ':' + big, g = group.get(key) || { small, big, sum: 0, cnt: 0 };
        g.sum += old[c] === small ? phi[m] - phi[c] : phi[c] - phi[m]; g.cnt++; group.set(key, g);
      }
      const done = new Set();
      for (const g of group.values()) {
        if (done.has(g.small)) continue;
        done.add(g.small);
        const shift = g.sum / g.cnt;
        for (let c = 0; c < n; c++) if (old[c] === g.small) phi[c] += shift;
        this.merges = (this.merges || 0) + 1;
      }
    }
    label.fill(-1);
    for (let c = 0; c < n; c++) if (wet(c)) label[c] = find(c);
    // Active cells without water and the halo take the label of the nearest
    // body, in the order of the band.
    for (let q = 0; q < this.count; q++) {
      const c = this.queue[q];
      if (label[c] >= 0) continue;
      const i = c % nx, j = (c - i) / nx;
      let best = -1, bd = 1e9;
      for (const m of [i > 0 ? c - 1 : -1, i < nx - 1 ? c + 1 : -1, j > 0 ? c - nx : -1, j < ny - 1 ? c + nx : -1]) {
        if (m < 0 || label[m] < 0) continue;
        const dm = kind[m] === 1 ? -1 : this.dist[m] + (kind[m] === 3 ? 1 : 0);
        if (dm < bd) { bd = dm; best = label[m]; }
      }
      label[c] = best;
    }
  }
  // K = half the mean of the squares of the face velocities of a cell.
  kinetic(c, dt) {
    const { nx, ny, U, V, dx } = this, i = c % nx, j = (c - i) / nx, s = dx / dt;
    const ul = U[c], ur = i < nx - 1 ? U[c + 1] : 0, vb = V[c], vt = j < ny - 1 ? V[c + nx] : 0;
    return 0.25 * s * s * (ul * ul + ur * ur + vb * vb + vt * vt);
  }
  // One step of length dt (split into parts that keep the fastest face
  // below half a cell).
  step(dt) {
    let left = dt;
    while (left > 1e-15) {
      this.faces(1);
      let top = 0; for (let c = 0; c < this.n; c++) top = Math.max(top, Math.abs(this.U[c]), Math.abs(this.V[c]));
      const part = Math.min(left, top > 0 ? 0.4 / top : left);
      this.part(part); left -= part;
    }
  }
  part(dt) {
    const { nx, ny, n, f, phi, kind, g, dx } = this;
    if (!this.count) { this.classify(); if (this.gauge) this.bodies(); this.extend(null); }
    // 1. transport
    this.faces(dt);
    const cc = this.cc ??= new Float64Array(n);
    for (let c = 0; c < n; c++) cc[c] = f[c] > 0.5 ? 1 : 0;
    const had = this.had ??= new Uint8Array(n);
    for (let c = 0; c < n; c++) had[c] = kind[c] === 1 || kind[c] === 2 ? 1 : 0;
    // 2. Bernoulli without pressure, with the velocities before the move
    const star = this.star ??= new Float64Array(n);
    for (let c = 0; c < n; c++) {
      if (!kind[c]) { star[c] = 0; continue; }
      const j = (c - (c % nx)) / nx;
      star[c] = phi[c] - dt * (this.kinetic(c, dt) + g * (j + 0.5) * dx);
    }
    if (this.sweep++ & 1) { this.advect(1, cc); this.advect(0, cc); } else { this.advect(0, cc); this.advect(1, cc); }
    let lost = 0;
    for (let c = 0; c < n; c++) { if (f[c] < 0) { lost += f[c]; f[c] = 0; } else if (f[c] > 1) { lost += f[c] - 1; f[c] = 1; } }
    this.clipped = (this.clipped || 0) + Math.abs(lost);
    // 3. classes of the new f; cells new to the band take the continued phi*
    const was = this.was ??= new Uint8Array(n);
    was.set(kind);
    this.classify();
    phi.set(star);
    // A cell that is new to the band continues phi* from the cells that had it.
    const known = this.known ??= new Uint8Array(n);
    for (let c = 0; c < n; c++) known[c] = was[c] ? 1 : 0;
    this.fill(known);
    if (this.gauge) this.bodies();
    this.normals();
    this.solve(dt);
    // 5. the halo
    for (let c = 0; c < n; c++) known[c] = kind[c] === 1 || kind[c] === 2 ? 1 : 0;
    this.extend(null);
    this.t += dt; this.steps++;
  }
  // Give phi to band cells that had none, from neighbours that have it.
  fill(known) {
    const { nx, ny, phi, kind, queue } = this;
    for (let pass = 0; pass < this.halo + 2; pass++) {
      let any = false;
      const add = [];
      for (let q = 0; q < this.count; q++) {
        const c = queue[q];
        if (known[c]) continue;
        const i = c % nx, j = (c - i) / nx;
        let sum = 0, cnt = 0;
        for (const [a, b] of [[-1, 0], [1, 0], [0, -1], [0, 1]]) {
          const x = i + a, y = j + b;
          if (x < 0 || x >= nx || y < 0 || y >= ny) continue;
          const m = x + nx * y;
          if (!known[m]) continue;
          const x2 = x + a, y2 = y + b, m2 = x2 + nx * y2;
          const two = x2 >= 0 && x2 < nx && y2 >= 0 && y2 < ny && known[m2];
          sum += two ? 2 * phi[m] - phi[m2] : phi[m]; cnt++;
        }
        if (cnt) { add.push([c, sum / cnt]); any = true; }
      }
      for (const [c, v] of add) { phi[c] = v; known[c] = 1; }
      if (!any) break;
    }
  }
  // q in the water cells: sum over faces of [(phi*_n - q_n) - (phi*_c - q_c)] = 0,
  // with q_n = -q_c (1 - theta) / theta in a neighbour that is not water.
  solve(dt) {
    const { nx, ny, n, phi, kind, q } = this;
    const diag = this.diag ??= new Float64Array(n), ax = this.ax ??= new Float64Array(n), ay = this.ay ??= new Float64Array(n), b = this.b ??= new Float64Array(n);
    const gsum = this.gsum ??= new Float64Array(n), gcnt = this.gcnt ??= new Float64Array(n);
    diag.fill(0); ax.fill(0); ay.fill(0); b.fill(0); gsum.fill(0); gcnt.fill(0);
    const th = this.th ??= new Float64Array(4 * n);
    let cells = 0;
    for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      const c = i + nx * j;
      if (kind[c] !== 1) continue;
      cells++;
      const nb = [i > 0 ? c - 1 : -1, i < nx - 1 ? c + 1 : -1, j > 0 ? c - nx : -1, j < ny - 1 ? c + nx : -1];
      for (let e = 0; e < 4; e++) {
        const m = nb[e];
        if (m < 0 || (this.solid && this.solid[m])) continue;
        b[c] -= phi[m] - phi[c];
        if (kind[m] === 1) { diag[c] += 1; if (e === 1) ax[c] = -1; if (e === 3) ay[c] = -1; }
        else { const t = this.theta(c, m, e < 2 ? 0 : 1); th[4 * c + e] = t; diag[c] += 1 / t; }
      }
    }
    if (this.wall) this.wall(b, dt);
    this.pcg(diag, ax, ay, b, q);
    this.cells = cells; this.work += cells;
    // phi in the water, and the continued pressure in its neighbours
    for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      const c = i + nx * j;
      if (kind[c] !== 1) continue;
      const nb = [i > 0 ? c - 1 : -1, i < nx - 1 ? c + 1 : -1, j > 0 ? c - nx : -1, j < ny - 1 ? c + nx : -1];
      for (let e = 0; e < 4; e++) {
        const m = nb[e];
        if (m < 0 || kind[m] === 1 || (this.solid && this.solid[m])) continue;
        const t = th[4 * c + e];
        gsum[m] += -q[c] * (1 - t) / t; gcnt[m] += 1;
      }
    }
    for (let c = 0; c < n; c++) {
      if (kind[c] === 1) phi[c] -= q[c];
      else if (gcnt[c] > 0) { q[c] = gsum[c] / gcnt[c]; phi[c] -= q[c]; }
      else q[c] = 0;
    }
  }
  // Conjugate gradients with the modified incomplete Cholesky factor, over
  // the water cells.
  pcg(diag, ax, ay, b, x) {
    const { nx, n, kind } = this;
    const pre = this.pre ??= new Float64Array(n), r = this.r ??= new Float64Array(n), z = this.z ??= new Float64Array(n), s = this.s ??= new Float64Array(n), w = this.w ??= new Float64Array(n), y = this.y ??= new Float64Array(n);
    const tau = 0.97;
    for (let c = 0; c < n; c++) {
      if (kind[c] !== 1) { pre[c] = 0; continue; }
      const l = c % nx > 0 ? c - 1 : -1, d = c >= nx ? c - nx : -1;
      const pl = l >= 0 ? pre[l] : 0, pd = d >= 0 ? pre[d] : 0, al = l >= 0 ? ax[l] : 0, ad = d >= 0 ? ay[d] : 0;
      let e = diag[c] - (al * pl) ** 2 - (ad * pd) ** 2 - tau * (al * (l >= 0 ? ay[l] : 0) * pl * pl + ad * (d >= 0 ? ax[d] : 0) * pd * pd);
      if (e < 0.25 * diag[c]) e = diag[c];
      pre[c] = 1 / Math.sqrt(e);
    }
    const apply = () => {
      for (let c = 0; c < n; c++) {
        if (kind[c] !== 1) { y[c] = 0; continue; }
        const l = c % nx > 0 ? c - 1 : -1, d = c >= nx ? c - nx : -1;
        y[c] = (r[c] - (l >= 0 ? ax[l] * pre[l] * y[l] : 0) - (d >= 0 ? ay[d] * pre[d] * y[d] : 0)) * pre[c];
      }
      for (let c = n - 1; c >= 0; c--) {
        if (kind[c] !== 1) { z[c] = 0; continue; }
        const rr = (c % nx) < nx - 1 ? c + 1 : -1, u = c + nx < n ? c + nx : -1;
        z[c] = (y[c] - ax[c] * pre[c] * (rr >= 0 ? z[rr] : 0) - ay[c] * pre[c] * (u >= 0 ? z[u] : 0)) * pre[c];
      }
    };
    const mul = (v, out) => {
      for (let c = 0; c < n; c++) {
        if (kind[c] !== 1) { out[c] = 0; continue; }
        let t = diag[c] * v[c];
        if (ax[c]) t += ax[c] * v[c + 1];
        if (ay[c]) t += ay[c] * v[c + nx];
        if (c % nx > 0 && ax[c - 1]) t += ax[c - 1] * v[c - 1];
        if (c >= nx && ay[c - nx]) t += ay[c - nx] * v[c - nx];
        out[c] = t;
      }
    };
    let bn = 0;
    for (let c = 0; c < n; c++) { if (kind[c] !== 1) x[c] = 0; }
    mul(x, w);
    for (let c = 0; c < n; c++) { r[c] = kind[c] === 1 ? b[c] - w[c] : 0; bn = Math.max(bn, Math.abs(b[c])); }
    if (bn === 0) { x.fill(0); return; }
    apply(); s.set(z);
    let rz = 0; for (let c = 0; c < n; c++) rz += r[c] * z[c];
    let it = 0;
    for (; it < this.maxIter; it++) {
      mul(s, w);
      let sw = 0; for (let c = 0; c < n; c++) sw += s[c] * w[c];
      if (!(sw > 0)) break;
      const a = rz / sw;
      let rn = 0;
      for (let c = 0; c < n; c++) { x[c] += a * s[c]; r[c] -= a * w[c]; const v = Math.abs(r[c]); if (v > rn) rn = v; }
      if (rn <= this.tol * bn) { it++; break; }
      apply();
      let rz2 = 0; for (let c = 0; c < n; c++) rz2 += r[c] * z[c];
      const be = rz2 / rz; rz = rz2;
      for (let c = 0; c < n; c++) s[c] = z[c] + be * s[c];
    }
    this.iters += it; this.lastIters = it;
  }
  // Energy per unit depth and density: kinetic (faces, each with half the
  // water of its two cells) and potential (water resting on the bottom of
  // its cell).
  energy() {
    const { nx, ny, n, f, dx, g } = this;
    this.faces(1);
    let ke = 0, pe = 0, vol = 0;
    for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      const c = i + nx * j;
      if (i > 0) ke += 0.25 * (f[c] + f[c - 1]) * this.U[c] * this.U[c];
      if (j > 0) ke += 0.25 * (f[c] + f[c - nx]) * this.V[c] * this.V[c];
      pe += g * f[c] * (j + 0.5 * f[c]) * dx; vol += f[c];
    }
    return { ke: ke * dx * dx * dx * dx, pe: pe * dx * dx, vol: vol * dx * dx };
  }
}
