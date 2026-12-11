// The v2 scheme of links2d.mjs in three dimensions: the volume fraction f of
// each cell and the potential psi on the water surface, stored where the
// surface crosses the links between cell centres. Read links2d.mjs for the
// formulation; this file notes only what the third dimension changes.
//
// Axes: x and z horizontal, y up. Cell c = i + nx (j + ny k).
//
// Solve. The seven-point Laplacian over the wet cells and the dry cells
// next to them, each dry cell with one value of each body's potential, by
// least squares over its crossed links (settle below).
//
// Surface. The links are the edges of the cubes whose corners are cell
// centres. The crossings on the edges of a cube are joined to their mean C,
// those on the edges of each of its square faces to their mean F, and the
// surface is the triangles (crossing, F, C), with psi linear on each. For
// a flow that does not change along z these are the polyline of
// links2d.mjs drawn out along z.
//
// Free water, bodies and landing are those of links2d.mjs: a wet cell is
// solved when it is in a block of two by two by two wet centres or next to
// such a cell.
//
// Normals are Youngs' here, ELVIRA in links2d.mjs.
export class Links3D {
  constructor(o) {
    const { nx, ny, nz, dx } = o;
    Object.assign(this, { nx, ny, nz, dx, g: o.g ?? 9.81, tol: o.tol ?? 1e-12, extrap: o.extrap ?? true, maxIter: o.maxIter ?? 4000, passes: o.passes ?? 4, cfl: o.cfl ?? 0.4, floor: o.floor ?? 1e-4 });
    const n = this.n = nx * ny * nz, F = (m = n) => new Float64Array(m), B = (m = n) => new Uint8Array(m), T = (m = n) => [F(m), F(m), F(m)];
    this.N = [nx, ny, nz]; this.S = [1, nx, nx * ny];
    this.NV = [nx + 1, ny + 1, nz + 1]; this.VS = [1, nx + 1, (nx + 1) * (ny + 1)];
    const nv = this.nv = (nx + 1) * (ny + 1) * (nz + 1);
    Object.assign(this, { f: F(), phi: F(), x: F(), kind: B(), cut: B(), al: F(), D: F(),
      m: T(), h: T(),                              // Youngs' normal out of the water, and the same of unit length
      W: T(), K: [B(), B(), B()], U: T(),          // per axis, on the lower face of each cell: velocity (cells per second), what set it, displacement in a part
      X: T(), th: T(), ps: T(), nq: [T(), T(), T()], // per axis, on the link from the cell below: the crossing's coordinate along the link (NaN without one), theta, psi, the normal
      // per corner: the crossings on the edges of its cube: how many, the sums of their offsets d from the corner and of psi; the velocity at their mean
      hc: B(nv), hd: T(nv), hp: F(nv), hv: T(nv),
      // per square face of those cubes, by the axis across it: how many crossings, the sums of their positions and psi
      fc: [B(nv), B(nv), B(nv)], fs: [T(nv), T(nv), T(nv)], fp: T(nv), cst: new Int32Array(nv + 1) });
    // free water: the class of each cell (0 no water, 1 solved, 2 at the surface of solved water, 3 free), its body, its velocity (cells per second), its momentum during transport
    Object.assign(this, { free: o.free ?? true, cls: B(), ocls: B(), wet: B(), blk: B(), lab: new Int32Array(n), u: T(), u0: T(), pm: T(), wm: F(), wp: T() });
    this.t = 0; this.steps = 0; this.iters = 0; this.work = 0; this.sweep = 0; this.clipped = 0; this.orphans = 0; this.held = 0; this.landed = 0; this.sunk = 0; this.matched = 0; this.bodies = 0;
    this.links = []; this.tri = new Float64Array(15 * 1024); this.bin = new Int32Array(n + 1);
  }
  // Volume under the plane m . x = alpha in the unit cube, m >= 0.
  static vol(m1, m2, m3, alpha) {
    if (!(alpha > 0)) return 0;
    if (alpha >= m1 + m2 + m3) return 1;
    let a = m1, b = m2, c = m3, t;
    if (a > b) { t = a; a = b; b = t; }
    if (b > c) { t = b; b = c; c = t; }
    if (a > b) { t = a; a = b; b = t; }
    const p = (v) => v > 0 ? v : 0;
    // a component too small for the cubic: the plane at the middle of that axis
    if (b < 1e-5 * c) return Math.min(1, Math.max(0, (alpha - 0.5 * (a + b)) / c));
    if (a < 1e-5 * c) { const q = alpha - 0.5 * a; return Math.min(1, Math.max(0, (p(q) ** 2 - p(q - b) ** 2 - p(q - c) ** 2 + p(q - b - c) ** 2) / (2 * b * c))); }
    return Math.min(1, Math.max(0, (alpha ** 3 - p(alpha - a) ** 3 - p(alpha - b) ** 3 - p(alpha - c) ** 3 + p(alpha - a - b) ** 3 + p(alpha - a - c) ** 3 + p(alpha - b - c) ** 3) / (6 * a * b * c)));
  }
  // The principal axes of the symmetric 3 x 3 matrix A (row major), by
  // Jacobi rotations. Leaves the eigenvalues on the diagonal of A and the
  // axes in the columns of E.
  static axes(A, E) {
    E.fill(0); E[0] = E[4] = E[8] = 1;
    for (let sweep = 0; sweep < 12; sweep++) {
      const off = A[1] * A[1] + A[2] * A[2] + A[5] * A[5], on = A[0] * A[0] + A[4] * A[4] + A[8] * A[8];
      if (!(off > 1e-32 * on)) break;
      for (let pq = 0; pq < 3; pq++) {
        const p = pq === 2 ? 1 : 0, q = pq === 0 ? 1 : 2, apq = A[3 * p + q];
        if (apq === 0) continue;
        const theta = (A[4 * q] - A[4 * p]) / (2 * apq), t = (theta >= 0 ? 1 : -1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1)), c = 1 / Math.sqrt(t * t + 1), sn = t * c;
        for (let k = 0; k < 3; k++) { const akp = A[3 * k + p], akq = A[3 * k + q]; A[3 * k + p] = c * akp - sn * akq; A[3 * k + q] = sn * akp + c * akq; }
        for (let k = 0; k < 3; k++) { const apk = A[3 * p + k], aqk = A[3 * q + k]; A[3 * p + k] = c * apk - sn * aqk; A[3 * q + k] = sn * apk + c * aqk; }
        for (let k = 0; k < 3; k++) { const ekp = E[3 * k + p], ekq = E[3 * k + q]; E[3 * k + p] = c * ekp - sn * ekq; E[3 * k + q] = sn * ekp + c * ekq; }
      }
    }
  }
  // alpha of the plane that holds the volume v, m >= 0 summing to 1.
  static alphaOf(m1, m2, m3, v) {
    let lo = 0, hi = 1;
    for (let q = 0; q < 52; q++) { const mid = 0.5 * (lo + hi); if (Links3D.vol(m1, m2, m3, mid) < v) lo = mid; else hi = mid; }
    return 0.5 * (lo + hi);
  }
  // Youngs' normals, with walls mirroring f, and alpha of each cut cell.
  normals() {
    const { nx, ny, nz, f, m, al } = this, [mx, my, mz] = m, sy = nx, sz = nx * ny;
    for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      const c = i + nx * (j + ny * k);
      const xm = i > 0 ? -1 : 0, xp = i < nx - 1 ? 1 : 0, ym = j > 0 ? -sy : 0, yp = j < ny - 1 ? sy : 0, zm = k > 0 ? -sz : 0, zp = k < nz - 1 ? sz : 0;
      let gx = 0, gy = 0, gz = 0;
      for (let b = 0; b < 3; b++) for (let a = 0; a < 3; a++) {
        const w = (a === 1 ? 2 : 1) * (b === 1 ? 2 : 1);
        const oy = a === 0 ? ym : a === 1 ? 0 : yp, oz = b === 0 ? zm : b === 1 ? 0 : zp, ox = a === 0 ? xm : a === 1 ? 0 : xp, oz2 = oz, ox2 = b === 0 ? xm : b === 1 ? 0 : xp;
        gx += w * (f[c + xp + oy + oz] - f[c + xm + oy + oz]);
        gy += w * (f[c + yp + ox + oz2] - f[c + ym + ox + oz2]);
        gz += w * (f[c + zp + ox2 + oy] - f[c + zm + ox2 + oy]);
      }
      mx[c] = -gx; my[c] = -gy; mz[c] = -gz;
      if (f[c] > 1e-12 && f[c] < 1 - 1e-12) {
        const s = Math.abs(gx) + Math.abs(gy) + Math.abs(gz);
        al[c] = s < 1e-14 ? f[c] : Links3D.alphaOf(Math.abs(gx) / s, Math.abs(gy) / s, Math.abs(gz) / s, f[c]);
      }
    }
  }
  // Water (in cells) of cell c inside the slab of width s at its upper
  // (side = 1) or lower (side = -1) end along axis d.
  strip(c, d, side, s) {
    const fc = this.f[c];
    if (fc <= 1e-12) return 0;
    if (fc >= 1 - 1e-12) return s;
    const m = this.m;
    let m1 = m[d][c], x0 = side > 0 ? 1 - s : 0;
    const m2 = Math.abs(m[(d + 1) % 3][c]), m3 = Math.abs(m[(d + 2) % 3][c]);
    if (m1 < 0) { m1 = -m1; x0 = 1 - x0 - s; }
    const sum = m1 + m2 + m3;
    if (sum < 1e-14) return fc * s;
    m1 /= sum;
    return s * Links3D.vol(m1 * s, m2 / sum, m3 / sum, this.al[c] - m1 * x0);
  }
  // theta of the link from wet cell w to dry cell d along axis ax, sg = +1
  // when d is the upper one. Leaves the normal in this.q.
  cross(w, d, ax, sg) {
    const { m, h, cut, D } = this, q = this.q ??= [0, 0, 0];
    let gx = m[0][w] + m[0][d], gy = m[1][w] + m[1][d], gz = m[2][w] + m[2][d];
    const len = Math.hypot(gx, gy, gz);
    if (len < 1e-12) { gx = ax === 0 ? sg : 0; gy = ax === 1 ? sg : 0; gz = ax === 2 ? sg : 0; } else { gx /= len; gy /= len; gz /= len; }
    q[0] = gx; q[1] = gy; q[2] = gz;
    const ne = Math.max(0, sg * q[ax]);
    // across: the plane that holds the water of the unit cube around the face
    let across = 0.5;
    if (ne > 1e-6) {
      const fill = this.strip(w, ax, sg, 0.5) + this.strip(d, ax, -sg, 0.5), s = Math.abs(gx) + Math.abs(gy) + Math.abs(gz);
      const m1 = Math.abs(gx) / s, m2 = Math.abs(gy) / s, m3 = Math.abs(gz) / s;
      across = Math.min(1, Math.max(0, 0.5 + (Links3D.alphaOf(m1, m2, m3, fill) - 0.5) / Math.hypot(m1, m2, m3) / ne));
    }
    // along: the distances of the two centres from the PLIC planes
    const nw = sg * h[ax][w], nd = sg * h[ax][d];
    const dw = Math.max(0, cut[w] ? D[w] : cut[d] ? D[d] + nd : 0.5), dd = Math.min(0, cut[d] ? D[d] : cut[w] ? D[w] - nw : -0.5);
    const along = dw - dd > 1e-12 ? dw / (dw - dd) : 0.5;
    return Math.min(1, Math.max(0, ne * ne * across + (1 - ne * ne) * along));
  }
  geometry() {
    const { nx, ny, nz, n, f, kind, cut, D, al, m, h, X, th, nq, N, S } = this;
    for (let c = 0; c < n; c++) { if (f[c] < 1e-10) f[c] = 0; else if (f[c] > 1 - 1e-10) f[c] = 1; }
    this.normals();
    for (let c = 0; c < n; c++) {
      kind[c] = f[c] > 0.5 ? 1 : 0; cut[c] = 0; D[c] = 0; h[0][c] = h[1][c] = h[2][c] = 0;
      if (!(f[c] > 0 && f[c] < 1)) continue;
      let gx = m[0][c], gy = m[1][c], gz = m[2][c];
      const len = Math.hypot(gx, gy, gz);
      if (len < 1e-12) { gx = 0; gy = 1; gz = 0; } else { gx /= len; gy /= len; gz /= len; }
      const s = Math.abs(gx) + Math.abs(gy) + Math.abs(gz), m1 = Math.abs(gx) / s, m2 = Math.abs(gy) / s, m3 = Math.abs(gz) / s;
      h[0][c] = gx; h[1][c] = gy; h[2][c] = gz; cut[c] = 1;
      D[c] = ((len < 1e-12 ? f[c] : al[c]) - 0.5) / Math.hypot(m1, m2, m3);
    }
    // Solved cells: a wet centre in a block of two by two by two wet
    // centres (a wall mirrors), or with such a cell next to it. Narrower
    // water is free (links2d.mjs).
    const { wet, blk, cls, lab } = this, idx = [0, 0, 0];
    wet.set(kind);
    if (this.free) {
      const cl = (v, m) => v < 0 ? 0 : v >= m ? m - 1 : v, at = (i, j, k) => wet[cl(i, nx) + nx * (cl(j, ny) + ny * cl(k, nz))];
      for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
        const c = i + nx * (j + ny * k);
        let ok = 0;
        if (wet[c]) for (let q = 0; q < 8 && !ok; q++) {
          const a = i - (q & 1), b = j - (q >> 1 & 1), e = k - (q >> 2);
          ok = at(a, b, e) && at(a + 1, b, e) && at(a, b + 1, e) && at(a + 1, b + 1, e) && at(a, b, e + 1) && at(a + 1, b, e + 1) && at(a, b + 1, e + 1) && at(a + 1, b + 1, e + 1) ? 1 : 0;
        }
        blk[c] = ok;
      }
      for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
        const c = i + nx * (j + ny * k);
        idx[0] = i; idx[1] = j; idx[2] = k;
        let ok = blk[c];
        if (wet[c] && !ok) for (let ax = 0; ax < 3 && !ok; ax++) ok = (idx[ax] > 0 && blk[c - S[ax]]) || (idx[ax] < N[ax] - 1 && blk[c + S[ax]]) ? 1 : 0;
        kind[c] = ok;
      }
    }
    // Water outside the solved cells is at their surface (2) in a cell next
    // to one, free (3) anywhere else.
    for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      const c = i + nx * (j + ny * k);
      idx[0] = i; idx[1] = j; idx[2] = k;
      let near = !this.free;
      for (let ax = 0; ax < 3 && !near; ax++) near = (idx[ax] > 0 && kind[c - S[ax]]) || (idx[ax] < N[ax] - 1 && kind[c + S[ax]]);
      cls[c] = kind[c] ? 1 : !(f[c] > 0) ? 0 : near ? 2 : 3;
    }
    // Bodies: the sets of solved cells joined through faces.
    const stack = [];
    lab.fill(-1);
    let nb = 0;
    for (let s0 = 0; s0 < n; s0++) {
      if (!kind[s0] || lab[s0] >= 0) continue;
      lab[s0] = nb; stack.push(s0);
      while (stack.length) {
        const c = stack.pop();
        for (let ax = 0; ax < 3; ax++) {
          const p = Math.floor(c / S[ax]) % N[ax];
          if (p > 0 && kind[c - S[ax]] && lab[c - S[ax]] < 0) { lab[c - S[ax]] = nb; stack.push(c - S[ax]); }
          if (p < N[ax] - 1 && kind[c + S[ax]] && lab[c + S[ax]] < 0) { lab[c + S[ax]] = nb; stack.push(c + S[ax]); }
        }
      }
      nb++;
    }
    this.bodies = nb;
    const links = this.links; links.length = 0;
    for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      const c = i + nx * (j + ny * k);
      idx[0] = i; idx[1] = j; idx[2] = k;
      for (let ax = 0; ax < 3; ax++) {
        const st = S[ax];
        X[ax][c] = NaN;
        if (idx[ax] === 0 || kind[c] === kind[c - st]) continue;
        const t = kind[c] ? this.cross(c, c - st, ax, -1) : this.cross(c - st, c, ax, 1);
        th[ax][c] = Math.max(this.floor, t);
        X[ax][c] = kind[c] ? idx[ax] + 0.5 - t : idx[ax] - 0.5 + t;
        nq[ax][0][c] = this.q[0]; nq[ax][1][c] = this.q[1]; nq[ax][2][c] = this.q[2];
        links.push(ax, c);
      }
    }
  }
  // The places a crossing counts at along an axis across its link: the two
  // corners (or faces) beside its cell j, and its image in a wall next to
  // it. Leaves positions in LP, corner indices in LV, -1 in LM for an image.
  beside(j, nb, LP, LV, LM) {
    LP[0] = j + 0.5; LV[0] = j; LM[0] = 1; LP[1] = j + 0.5; LV[1] = j + 1; LM[1] = 1;
    let cnt = 2;
    if (j === 0) { LP[cnt] = -0.5; LV[cnt] = 0; LM[cnt] = -1; cnt++; }
    if (j === nb - 1) { LP[cnt] = nb + 0.5; LV[cnt] = nb; LM[cnt] = -1; cnt++; }
    return cnt;
  }
  // The sums over the crossings on the edges of each corner's cube.
  hubs() {
    const { nx, ny, N, VS, links, X, ps, hc, hd, hp } = this;
    hc.fill(0); hp.fill(0);
    for (let a = 0; a < 3; a++) hd[a].fill(0);
    const P1 = [0, 0, 0, 0], V1 = [0, 0, 0, 0], M1 = [0, 0, 0, 0], P2 = [0, 0, 0, 0], V2 = [0, 0, 0, 0], M2 = [0, 0, 0, 0], idx = [0, 0, 0], d = [0, 0, 0];
    // each cube's crossings as a list: the link, where it counts (an image
    // in a wall is at another place), and the axes it is mirrored along
    const ev = this.ev ??= [], cst = this.cst;
    ev.length = 0;
    for (let l = 0; l < links.length; l += 2) {
      const ax = links[l], c = links[l + 1], b1 = (ax + 1) % 3, b2 = (ax + 2) % 3;
      idx[0] = c % nx; idx[1] = Math.floor(c / nx) % ny; idx[2] = Math.floor(c / (nx * ny));
      const p = ps[ax][c], n1 = this.beside(idx[b1], N[b1], P1, V1, M1), n2 = this.beside(idx[b2], N[b2], P2, V2, M2);
      d[ax] = X[ax][c] - idx[ax];
      for (let a = 0; a < n1; a++) for (let b = 0; b < n2; b++) {
        const v = idx[ax] * VS[ax] + V1[a] * VS[b1] + V2[b] * VS[b2];
        d[b1] = P1[a] - V1[a]; d[b2] = P2[b] - V2[b];
        hc[v]++; hp[v] += p;
        ev.push(v, l >> 1, (M1[a] < 0 ? 1 << b1 : 0) | (M2[b] < 0 ? 1 << b2 : 0), idx[ax] + (ax === 0 ? d[0] : ax === 1 ? d[1] : d[2]), V1[a] + d[b1], V2[b] + d[b2]);
        hd[0][v] += d[0]; hd[1][v] += d[1]; hd[2][v] += d[2];
      }
    }
    const ne = ev.length / 6;
    if (!this.cl || this.cl.length < ne) { this.cl = new Int32Array(2 * ne); this.cm = new Uint8Array(2 * ne); this.cx = new Float64Array(6 * ne); }
    const { cl, cm, cx } = this, at = this.cat ??= new Int32Array(this.nv);
    cst[0] = 0;
    for (let v = 0; v < this.nv; v++) { cst[v + 1] = cst[v] + hc[v]; at[v] = cst[v]; }
    for (let e = 0; e < ev.length; e += 6) {
      const o = at[ev[e]]++, ax = links[2 * ev[e + 1]], b1 = (ax + 1) % 3, b2 = (ax + 2) % 3;
      cl[o] = ev[e + 1]; cm[o] = ev[e + 2]; cx[3 * o + ax] = ev[e + 3]; cx[3 * o + b1] = ev[e + 4]; cx[3 * o + b2] = ev[e + 5];
    }
  }
  // The surface as it is now, as triangles (crossing, mean of a face, mean
  // of a cube) with psi at their corners, listed by the cell of the
  // crossing. 15 numbers a triangle: three corners (x, y, z, psi) and the
  // crossing's normal.
  surface() {
    const { nx, ny, n, N, VS, links, X, ps, nq, hc, hd, hp, fc, fs, fp, bin } = this;
    for (let a = 0; a < 3; a++) { fc[a].fill(0); fp[a].fill(0); for (let b = 0; b < 3; b++) fs[a][b].fill(0); }
    const P1 = [0, 0, 0, 0], V1 = [0, 0, 0, 0], M1 = [0, 0, 0, 0], idx = [0, 0, 0], pos = [0, 0, 0];
    const place = (ax, c) => { idx[0] = c % nx; idx[1] = Math.floor(c / nx) % ny; idx[2] = Math.floor(c / (nx * ny)); pos[0] = idx[0] + 0.5; pos[1] = idx[1] + 0.5; pos[2] = idx[2] + 0.5; pos[ax] = X[ax][c]; };
    for (let l = 0; l < links.length; l += 2) {
      const ax = links[l], c = links[l + 1], p = ps[ax][c];
      place(ax, c);
      // the faces across b2 hold this link and the axis b1, and the other way round
      for (let turn = 0; turn < 2; turn++) {
        const b1 = (ax + 1 + turn) % 3, b2 = (ax + 2 - turn) % 3, n1 = this.beside(idx[b1], N[b1], P1, V1, M1), keep = pos[b1];
        for (let a = 0; a < n1; a++) {
          const v = idx[ax] * VS[ax] + V1[a] * VS[b1] + idx[b2] * VS[b2];
          pos[b1] = P1[a];
          fc[b2][v]++; fp[b2][v] += p; fs[b2][0][v] += pos[0]; fs[b2][1][v] += pos[1]; fs[b2][2][v] += pos[2];
        }
        pos[b1] = keep;
      }
    }
    if (this.tri.length < 60 * links.length || !this.tb) { this.tri = new Float64Array(Math.max(this.tri.length, 120 * links.length)); this.tb = new Int32Array(this.tri.length / 15); }
    const tri = this.tri, tb = this.tb;
    let tn = 0, l = 0;
    for (let c = 0; c < n; c++) {
      bin[c] = tn;
      while (l < links.length && links[l + 1] === c) {
        const ax = links[l], b1 = (ax + 1) % 3, b2 = (ax + 2) % 3, p = ps[ax][c];
        place(ax, c);
        for (let a = 0; a < 2; a++) for (let b = 0; b < 2; b++) {
          const v1 = idx[b1] + a, v2 = idx[b2] + b, v = idx[ax] * VS[ax] + v1 * VS[b1] + v2 * VS[b2], cn = hc[v];
          const cx = (v % this.NV[0]) + hd[0][v] / cn, cy = (Math.floor(v / VS[1]) % this.NV[1]) + hd[1][v] / cn, cz = Math.floor(v / VS[2]) + hd[2][v] / cn, cp = hp[v] / cn;
          for (let turn = 0; turn < 2; turn++) {
            // the face across b2 beside corner v1, or the face across b1 beside corner v2
            const across = turn ? b1 : b2, fv = turn ? idx[ax] * VS[ax] + idx[b1] * VS[b1] + v2 * VS[b2] : idx[ax] * VS[ax] + v1 * VS[b1] + idx[b2] * VS[b2], fn = fc[across][fv];
            tb[tn] = this.lab[this.kind[c] ? c : c - this.S[ax]];
            const o = 15 * tn++;
            tri[o] = pos[0]; tri[o + 1] = pos[1]; tri[o + 2] = pos[2]; tri[o + 3] = p;
            tri[o + 4] = fs[across][0][fv] / fn; tri[o + 5] = fs[across][1][fv] / fn; tri[o + 6] = fs[across][2][fv] / fn; tri[o + 7] = fp[across][fv] / fn;
            tri[o + 8] = cx; tri[o + 9] = cy; tri[o + 10] = cz; tri[o + 11] = cp;
            tri[o + 12] = nq[ax][0][c]; tri[o + 13] = nq[ax][1][c]; tri[o + 14] = nq[ax][2][c];
          }
        }
        l += 2;
      }
    }
    bin[n] = tn;
  }
  // The nearest point of that surface to q, among the triangles whose
  // crossing faces the way a does. Leaves the point in this.pt and psi
  // there in this.pp; false when there is none within two cells.
  nearest(qx, qy, qz, ax, ay, az) {
    const { nx, ny, nz, tri, bin } = this, pt = this.pt ??= [0, 0, 0];
    const i0 = Math.min(nx - 1, Math.max(0, Math.floor(qx))), j0 = Math.min(ny - 1, Math.max(0, Math.floor(qy))), k0 = Math.min(nz - 1, Math.max(0, Math.floor(qz)));
    let best = Infinity;
    for (let any = 0; any < 2 && best === Infinity; any++) for (let k = Math.max(0, k0 - 2); k <= Math.min(nz - 1, k0 + 2); k++) for (let j = Math.max(0, j0 - 2); j <= Math.min(ny - 1, j0 + 2); j++) {
      const row = nx * (j + ny * k);
      for (let o = 15 * bin[row + Math.max(0, i0 - 2)], end = 15 * bin[row + Math.min(nx - 1, i0 + 2) + 1]; o < end; o += 15) {
        if (!any && !(tri[o + 12] * ax + tri[o + 13] * ay + tri[o + 14] * az > -0.5)) continue;
        // closest point of the triangle A B C to q, as weights (1 - v - w, v, w)
        const Ax = tri[o], Ay = tri[o + 1], Az = tri[o + 2], abx = tri[o + 4] - Ax, aby = tri[o + 5] - Ay, abz = tri[o + 6] - Az, acx = tri[o + 8] - Ax, acy = tri[o + 9] - Ay, acz = tri[o + 10] - Az;
        const apx = qx - Ax, apy = qy - Ay, apz = qz - Az;
        const d1 = abx * apx + aby * apy + abz * apz, d2 = acx * apx + acy * apy + acz * apz;
        let v = 0, w = 0;
        if (!(d1 <= 0 && d2 <= 0)) {
          const bb = abx * abx + aby * aby + abz * abz, bc = abx * acx + aby * acy + abz * acz, cc = acx * acx + acy * acy + acz * acz;
          const d3 = d1 - bb, d4 = d2 - bc, d5 = d1 - bc, d6 = d2 - cc;
          const vc = d1 * d4 - d3 * d2, vb = d5 * d2 - d1 * d6, va = d3 * d6 - d5 * d4;
          // a triangle with two corners at one place is a segment
          if (bb < 1e-24) { w = cc > 0 ? Math.min(1, Math.max(0, d2 / cc)) : 0; }
          else if (cc < 1e-24) { v = Math.min(1, Math.max(0, d1 / bb)); }
          else if (d3 >= 0 && d4 <= d3) { v = 1; }
          else if (vc <= 0 && d1 >= 0 && d3 <= 0) { v = d1 - d3 > 0 ? d1 / (d1 - d3) : 0; }
          else if (d6 >= 0 && d5 <= d6) { w = 1; }
          else if (vb <= 0 && d2 >= 0 && d6 <= 0) { w = d2 - d6 > 0 ? d2 / (d2 - d6) : 0; }
          else if (va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0) { const e = d4 - d3 + d5 - d6; w = e > 0 ? (d4 - d3) / e : 0; v = 1 - w; }
          else { const e = va + vb + vc; if (e > 0) { v = vb / e; w = vc / e; } }
        }
        const x = Ax + v * abx + w * acx, y = Ay + v * aby + w * acy, z = Az + v * abz + w * acz, d2q = (qx - x) ** 2 + (qy - y) ** 2 + (qz - z) ** 2;
        if (d2q < best) { best = d2q; pt[0] = x; pt[1] = y; pt[2] = z; this.pp = tri[o + 3] + v * (tri[o + 7] - tri[o + 3]) + w * (tri[o + 11] - tri[o + 3]); this.pb = this.tb[o / 15]; }
      }
    }
    return best < Infinity;
  }
  // Everything that follows from f and psi: Phi and the face velocities.
  // Where the iteration starts. Phi at a cell centre is smooth in time, so
  // the solve half a part on starts from the last two full solves carried
  // on along their line, and the full solve from the last full solve and
  // the half one after it. A cell that was dry takes the mean of its
  // neighbours that were wet. The line is not carried further than the time
  // between its two solves: after a part cut short to end at a given time
  // that would multiply the error of the solves. Changes the iteration count
  // only.
  guess(mode, hdt, x) {
    const { n, kind, phi, S, N, nx, ny } = this;
    const pA = this.gA ??= new Float64Array(n), pO = this.gO ??= new Float64Array(n), pB = this.gB ??= new Float64Array(n);
    const kA = this.gk ??= new Uint8Array(n), kO = this.gq ??= new Uint8Array(n);
    if (!this.extrap || !mode || !this.gn) { for (let c = 0; c < n; c++) x[c] = kind[c] ? phi[c] : 0; return; }
    if (mode === 1) { let r = this.gdt > 0 && this.gn > 1 ? hdt / this.gdt : 0; if (!(r <= 1)) r = 0; for (let c = 0; c < n; c++) x[c] = kind[c] ? (kO[c] ? pA[c] + r * (pA[c] - pO[c]) : pA[c]) : 0; return; }
    for (let c = 0; c < n; c++) x[c] = kind[c] && kA[c] ? 2 * pB[c] - pA[c] : 0;
    for (let c = 0; c < n; c++) {
      if (!kind[c] || kA[c]) continue;
      const id = [c % nx, Math.floor(c / nx) % ny, Math.floor(c / (nx * ny))];
      let s = 0, m = 0;
      for (let ax = 0; ax < 3; ax++) { if (id[ax] > 0 && kind[c - S[ax]] && kA[c - S[ax]]) { s += x[c - S[ax]]; m++; } if (id[ax] < N[ax] - 1 && kind[c + S[ax]] && kA[c + S[ax]]) { s += x[c + S[ax]]; m++; } }
      x[c] = m ? s / m : 0;
    }
  }
  kept(mode, hdt) {
    const { phi, kind } = this;
    if (mode === 1) { this.gB.set(phi); return; }
    this.gO.set(this.gA); this.gq.set(this.gk); this.gA.set(phi); this.gk.set(kind); this.gdt = hdt; this.gn = (this.gn || 0) + 1;
  }
  // One value of the potential of each body at each dry cell next to it, as
  // in links2d.mjs settle(): the parabolas along its crossed links miss
  // their crossings least in the sum of squares. The row of a wet cell is
  // the plain seven-point Laplacian over wet and dry neighbours. kick is the
  // time gravity has acted on the free water since its velocity was stored.
  settle(mode = 0, hdt = 0, kick = 0) {
    const { nx, ny, nz, n, N, S, phi, kind, x, dx, W, K, th, ps, links, lab } = this;
    const F = () => new Float64Array(n);
    const diag = this.diag ??= F(), b = this.b ??= F();
    const first = this.lk0 ??= new Int32Array(n + 1), L = this.lk ??= [];
    L.length = 0; diag.fill(0); b.fill(0);
    const idx = [0, 0, 0], sums = [0, 0, 0, 0, 0, 0];
    // the links of each dry cell: c, b (-1 a wall, -2 a crossing), L_d / sum over the body's links, L_c, L_b, psi, psi behind
    for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      const d = i + nx * (j + ny * k);
      first[d] = L.length;
      if (kind[d]) continue;
      idx[0] = i; idx[1] = j; idx[2] = k;
      for (let ax = 0; ax < 3; ax++) for (let sg = -1; sg <= 1; sg += 2) {
        const p = idx[ax] + sg, lim = N[ax], st = S[ax];
        if (p < 0 || p >= lim) continue;
        const c = d + sg * st;
        if (!kind[c]) continue;
        const up = sg > 0 ? c : d, t = th[ax][up], pb = p + sg;
        let bk = -1, hl = 1, psb = 0;
        if (pb >= 0 && pb < lim) { bk = c + sg * st; if (!kind[bk]) { const ub = sg > 0 ? bk : c; hl = th[ax][ub]; psb = ps[ax][ub]; bk = -2; } }
        L.push(c, bk, t * (hl + t) / (hl + 1), (1 - t) * (t + hl) / hl, -t * (1 - t) / (hl * (hl + 1)), ps[ax][up], psb);
      }
      for (let q = first[d], e = 0; q < L.length; q += 7, e++) { let sum = 0; for (let r = first[d]; r < L.length; r += 7) if (lab[L[r]] === lab[L[q]]) sum += L[r + 2] * L[r + 2]; sums[e] = sum; }
      for (let q = first[d], e = 0; q < L.length; q += 7, e++) L[q + 2] /= sums[e];
    }
    first[n] = L.length;
    const rows = this.rows ??= []; rows.length = 0;
    const rp = this.rp ??= new Int32Array(n + 1);
    let cells = 0;
    for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      const c = i + nx * (j + ny * k);
      rp[c] = rows.length >> 1;
      if (!kind[c]) continue;
      cells++; idx[0] = i; idx[1] = j; idx[2] = k;
      for (let ax = 0; ax < 3; ax++) for (let sg = -1; sg <= 1; sg += 2) {
        const p = idx[ax] + sg;
        if (p < 0 || p >= N[ax]) continue;
        const m = c + sg * S[ax];
        diag[c] += 1;
        if (kind[m]) { rows.push(m, -1); continue; }
        for (let q = first[m]; q < first[m + 1]; q += 7) {
          const w = L[q + 2], bk = L[q + 1], cq = L[q];
          if (lab[cq] !== lab[c]) continue;
          let onC = w * L[q + 3];
          if (bk >= 0) { if (bk === c) diag[c] += w * L[q + 4]; else rows.push(bk, w * L[q + 4]); } else if (bk === -1) onC += w * L[q + 4]; else b[c] -= w * L[q + 4] * L[q + 6];
          if (cq === c) diag[c] += onC; else rows.push(cq, onC);
          b[c] += w * L[q + 5];
        }
      }
    }
    rp[n] = rows.length >> 1;
    if (!this.rc || this.rc.length < rows.length >> 1) { this.rc = new Int32Array(rows.length); this.rv = new Float64Array(rows.length); }
    const { rc, rv } = this;
    for (let q = 0; q < rows.length; q += 2) { rc[q >> 1] = rows[q]; rv[q >> 1] = rows[q + 1]; }
    this.guess(mode, hdt, x);
    this.bicg(diag, rp, rc, rv, b, x);
    for (let c = 0; c < n; c++) phi[c] = kind[c] ? x[c] : 0;
    this.kept(mode, hdt);
    this.cells = cells; this.work += cells;
    // The potential of each body at the cells around it: up to eight bodies a cell.
    const mn = this.mn ??= new Uint8Array(n), mb = this.mb ??= new Int32Array(8 * n), mv = this.mv ??= new Float64Array(8 * n);
    const put = (c, body, v) => { const q = mn[c]; if (q < 8) { mb[8 * c + q] = body; mv[8 * c + q] = v; mn[c] = q + 1; } };
    const get = (c, body) => { for (let q = 8 * c, e = q + mn[c]; q < e; q++) if (mb[q] === body) return mv[q]; return NaN; };
    mn.fill(0);
    for (let d = 0; d < n; d++) {
      if (kind[d]) { put(d, lab[d], phi[d]); continue; }
      for (let q = first[d]; q < first[d + 1]; q += 7) {
        const body = lab[L[q]];
        if (get(d, body) === get(d, body)) continue;
        let e = 0;
        for (let r = q; r < first[d + 1]; r += 7) { if (lab[L[r]] !== body) continue; const bk = L[r + 1]; e += L[r + 2] * (L[r + 5] - L[r + 3] * phi[L[r]] - L[r + 4] * (bk >= 0 ? phi[bk] : bk === -1 ? phi[L[r]] : L[r + 6])); }
        put(d, body, e);
      }
    }
    // Further out, two cells: the parabola (or line) through the cells with
    // a value of the body along each axis, the mean of those of the highest
    // order there is.
    const got = [];
    for (let pass = 0; pass < 2; pass++) {
      got.length = 0;
      for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
        const d = i + nx * (j + ny * k);
        if (kind[d]) continue;
        idx[0] = i; idx[1] = j; idx[2] = k;
        const start = got.length;
        for (let nb = 0; nb < 6; nb++) {
          const a0 = nb >> 1, s0 = nb & 1 ? 1 : -1;
          if (idx[a0] + s0 < 0 || idx[a0] + s0 >= N[a0]) continue;
          const m = d + s0 * S[a0];
          for (let e = 8 * m, end = e + mn[m]; e < end; e++) {
            const body = mb[e];
            if (get(d, body) === get(d, body)) continue;
            let seen = false; for (let q = start; q < got.length; q += 3) if (got[q + 1] === body) { seen = true; break; }
            if (seen) continue;
            let best = 0, sum = 0, cnt = 0;
            for (let ax = 0; ax < 3; ax++) for (let sg = -1; sg <= 1; sg += 2) {
              const p = idx[ax], lim = N[ax], st = sg * S[ax];
              if (p + sg < 0 || p + sg >= lim) continue;
              const e1 = get(d + st, body);
              if (e1 !== e1) continue;
              let ord = 1, v = e1;
              if (p + 2 * sg >= 0 && p + 2 * sg < lim) { const e2 = get(d + 2 * st, body); if (e2 === e2) { ord = 2; v = 2 * e1 - e2; if (p + 3 * sg >= 0 && p + 3 * sg < lim) { const e3 = get(d + 3 * st, body); if (e3 === e3) { ord = 3; v = 3 * e1 - 3 * e2 + e3; } } } }
              if (ord > best) { best = ord; sum = 0; cnt = 0; }
              if (ord === best) { sum += v; cnt++; }
            }
            if (cnt) got.push(d, body, sum / cnt);
          }
        }
      }
      for (let q = 0; q < got.length; q += 3) put(got[q], got[q + 1], got[q + 2]);
    }
    // The faces of the wet cells are those of the transport.
    for (let a = 0; a < 3; a++) { W[a].fill(0); K[a].fill(0); }
    const kk = 1 / (dx * dx);
    for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      const c = i + nx * (j + ny * k);
      if (!kind[c]) continue;
      idx[0] = i; idx[1] = j; idx[2] = k;
      for (let ax = 0; ax < 3; ax++) {
        const st = S[ax];
        if (idx[ax] > 0) { W[ax][c] = (phi[c] - get(c - st, lab[c])) * kk; K[ax][c] = 1; }
        if (idx[ax] < N[ax] - 1) { W[ax][c + st] = (get(c + st, lab[c]) - phi[c]) * kk; K[ax][c + st] = 1; }
      }
    }
    // The velocity at each crossing (cells per second), for the half part,
    // and at the mean of the crossings of each cube: of each body there, the mean.
    const nl = links.length / 2, vel = this.iv ??= [0, 0, 0];
    if (!this.cv || this.cv.length < 3 * nl) this.cv = new Float64Array(6 * nl);
    const cv = this.cv, pos = [0, 0, 0];
    for (let li = 0; li < nl; li++) {
      const ax = links[2 * li], c = links[2 * li + 1];
      pos[0] = c % nx + 0.5; pos[1] = Math.floor(c / nx) % ny + 0.5; pos[2] = Math.floor(c / (nx * ny)) + 0.5; pos[ax] = this.X[ax][c];
      this.velocity(pos[0], pos[1], pos[2], lab[kind[c] ? c : c - S[ax]]);
      cv[3 * li] = vel[0] / dx; cv[3 * li + 1] = vel[1] / dx; cv[3 * li + 2] = vel[2] / dx;
    }
    const { NV, VS, hc, hd, hv, nv, cst, cl } = this, seen = [];
    for (let v = 0; v < nv; v++) {
      const cn = hc[v];
      if (!cn) continue;
      const px = (v % NV[0]) + hd[0][v] / cn, py = (Math.floor(v / VS[1]) % NV[1]) + hd[1][v] / cn, pz = Math.floor(v / VS[2]) + hd[2][v] / cn;
      seen.length = 0;
      let s0 = 0, s1 = 0, s2 = 0;
      for (let o = cst[v]; o < cst[v + 1]; o++) {
        const ax = links[2 * cl[o]], c = links[2 * cl[o] + 1], body = lab[kind[c] ? c : c - S[ax]];
        if (seen.includes(body)) continue;
        seen.push(body);
        this.velocity(px, py, pz, body); s0 += vel[0]; s1 += vel[1]; s2 += vel[2];
      }
      hv[0][v] = s0 / seen.length / dx; hv[1][v] = s1 / seen.length / dx; hv[2][v] = s2 / seen.length / dx;
    }
    // A face between two dry cells is in the air above the water it
    // carries, where the continued potential has every short wave larger
    // than at the surface. It takes the velocity at the surface: the mean of
    // the cubes at its four corners. Then the mean of the known parallel
    // faces next to it.
    const add = [];
    for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      const c = i + nx * (j + ny * k), v0 = i + VS[1] * j + VS[2] * k;
      idx[0] = i; idx[1] = j; idx[2] = k;
      for (let ax = 0; ax < 3; ax++) {
        if (idx[ax] === 0 || K[ax][c]) continue;
        const s1 = VS[(ax + 1) % 3], s2 = VS[(ax + 2) % 3];
        let sum = 0, m = 0;
        for (let q = 0; q < 4; q++) { const v = v0 + (q & 1 ? s1 : 0) + (q & 2 ? s2 : 0); if (hc[v]) { sum += hv[ax][v]; m++; } }
        if (m) add.push(ax, c, sum / m);
      }
    }
    for (let q = 0; q < add.length; q += 3) { W[add[q]][add[q + 1]] = add[q + 2]; K[add[q]][add[q + 1]] = 2; }
    for (let pass = 0; pass < this.passes; pass++) {
      add.length = 0;
      for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
        const c = i + nx * (j + ny * k);
        idx[0] = i; idx[1] = j; idx[2] = k;
        for (let ax = 0; ax < 3; ax++) {
          const Wa = W[ax], Ka = K[ax];
          if (idx[ax] === 0 || Ka[c]) continue;
          let sum = 0, m = 0;
          for (let d = 0; d < 3; d++) {
            const st = S[d];
            if (idx[d] > (d === ax ? 1 : 0) && Ka[c - st]) { sum += Wa[c - st]; m++; }
            if (idx[d] < N[d] - 1 && Ka[c + st]) { sum += Wa[c + st]; m++; }
          }
          if (m) add.push(ax, c, sum / m);
        }
      }
      for (let q = 0; q < add.length; q += 3) { W[add[q]][add[q + 1]] = add[q + 2]; K[add[q]][add[q + 1]] = pass + 3; }
    }
    // The velocity of the water of each solved cell and each cell at the
    // surface: the mean of its faces. Free water keeps its own.
    const { cls, u, f } = this;
    for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      const c = i + nx * (j + ny * k);
      if (cls[c] !== 1 && cls[c] !== 2) continue;
      idx[0] = i; idx[1] = j; idx[2] = k;
      for (let ax = 0; ax < 3; ax++) {
        let sum = 0, m = 0;
        if (idx[ax] === 0) m++; else if (K[ax][c]) { sum += W[ax][c]; m++; }
        if (idx[ax] === N[ax] - 1) m++; else if (K[ax][c + S[ax]]) { sum += W[ax][c + S[ax]]; m++; }
        if (m) u[ax][c] = sum / m;
      }
    }
    // A face of a free cell that is neither a face of the solve nor at the
    // surface: the velocity of the water on its two sides, by mass.
    const fall = this.g / dx * kick;
    for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      const c = i + nx * (j + ny * k);
      idx[0] = i; idx[1] = j; idx[2] = k;
      for (let ax = 0; ax < 3; ax++) {
        if (idx[ax] === 0) continue;
        const a = c - S[ax], Ka = K[ax];
        if (Ka[c] === 1 || Ka[c] === 2 || (cls[a] !== 3 && cls[c] !== 3)) continue;
        const wa = cls[a] ? f[a] : 0, wc = cls[c] ? f[c] : 0;
        const va = u[ax][a] - (ax === 1 && cls[a] === 3 ? fall : 0), vc = u[ax][c] - (ax === 1 && cls[c] === 3 ? fall : 0);
        W[ax][c] = (wa * va + wc * vc) / (wa + wc); Ka[c] = 4;
      }
    }
  }
  // The velocity (m/s) at the point nearest() left, in this.iv.
  along() { const P = this.pt; this.velocity(P[0], P[1], P[2], this.pb); }
  // BiCGStab over the wet cells with one symmetric Gauss-Seidel sweep as
  // the preconditioner. Stops when the largest residual over its diagonal
  // is tol times the largest right side over its diagonal.
  bicg(diag, rp, rc, rv, b, x) {
    const { n, kind } = this;
    const Wk = this.bw ??= Array.from({ length: 7 }, () => new Float64Array(n)), [r, r0, p, v, sv, t, y] = Wk;
    const mul = (q, out) => { for (let c = 0; c < n; c++) { if (!kind[c]) { out[c] = 0; continue; } let s = diag[c] * q[c]; for (let e = rp[c]; e < rp[c + 1]; e++) s += rv[e] * q[rc[e]]; out[c] = s; } };
    const pre = (q, out) => {
      for (let c = 0; c < n; c++) { if (!kind[c]) { out[c] = 0; continue; } let s = q[c]; for (let e = rp[c]; e < rp[c + 1]; e++) if (rc[e] < c) s -= rv[e] * out[rc[e]]; out[c] = s / diag[c]; }
      for (let c = n - 1; c >= 0; c--) { if (!kind[c]) continue; let s = 0; for (let e = rp[c]; e < rp[c + 1]; e++) if (rc[e] > c) s += rv[e] * out[rc[e]]; out[c] -= s / diag[c]; }
    };
    const dot = (p1, p2) => { let d = 0; for (let c = 0; c < n; c++) d += p1[c] * p2[c]; return d; };
    let top = 0; for (let c = 0; c < n; c++) if (kind[c]) top = Math.max(top, Math.abs(b[c]) / diag[c]);
    const lim = this.tol * top;
    const worst = () => { let m = 0; for (let c = 0; c < n; c++) if (kind[c]) m = Math.max(m, Math.abs(r[c]) / diag[c]); return m; };
    let rho = 1, alpha = 1, om = 1;
    const fresh = () => { mul(x, v); for (let c = 0; c < n; c++) { r[c] = kind[c] ? b[c] - v[c] : 0; r0[c] = r[c]; p[c] = 0; v[c] = 0; } rho = 1; alpha = 1; om = 1; };
    fresh();
    for (let it = 0; it < this.maxIter; it++) {
      if (!(worst() > lim)) { fresh(); if (!(worst() > lim)) return; }
      const rho1 = dot(r0, r);
      if (rho1 === 0) { r0.set(r); rho = 1; alpha = 1; om = 1; p.fill(0); v.fill(0); continue; }
      const beta = rho1 / rho * (alpha / om);
      for (let c = 0; c < n; c++) p[c] = r[c] + beta * (p[c] - om * v[c]);
      pre(p, y); mul(y, v);
      alpha = rho1 / dot(r0, v);
      for (let c = 0; c < n; c++) { x[c] += alpha * y[c]; r[c] -= alpha * v[c]; }
      this.iters++;
      if (!(worst() > lim)) continue;
      pre(r, sv); mul(sv, t);
      const tt = dot(t, t); om = tt > 0 ? dot(t, r) / tt : 0;
      for (let c = 0; c < n; c++) { x[c] += om * sv[c]; r[c] -= om * t[c]; }
      rho = rho1;
      if (om === 0) return;
    }
  }
  // The velocity (m/s) of a body at a point given in cells, left in
  // this.iv: each component linear between the eight faces around the point
  // across which the body's potential has a difference. Walls mirror.
  velocity(x, y, z, body) {
    const { N, S, mn, mb, mv, dx } = this, out = this.iv ??= [0, 0, 0], p = this.vp ??= [0, 0, 0], i0 = this.vi ??= [0, 0, 0], tt = this.vt ??= [0, 0, 0];
    const get = (c) => { for (let q = 8 * c, e = q + mn[c]; q < e; q++) if (mb[q] === body) return mv[q]; return NaN; };
    for (let ax = 0; ax < 3; ax++) {
      p[0] = x - 0.5; p[1] = y - 0.5; p[2] = z - 0.5; p[ax] += 0.5;
      for (let d = 0; d < 3; d++) { i0[d] = Math.floor(p[d]); tt[d] = p[d] - i0[d]; }
      let s = 0, w = 0;
      for (let q = 0; q < 8; q++) {
        let wt = 1, c = 0, wall = false;
        for (let d = 0; d < 3; d++) {
          const up = (q >> d) & 1;
          wt *= up ? tt[d] : 1 - tt[d];
          let a = i0[d] + up;
          if (d === ax) { if (a <= 0 || a >= N[d]) wall = true; }
          else if (a < 0) a = -1 - a; else if (a >= N[d]) a = 2 * N[d] - 1 - a;
          c += a * S[d];
        }
        if (!(wt > 0)) continue;
        if (wall) { w += wt; continue; }
        const hi = get(c), lo = get(c - S[ax]);
        if (hi === hi && lo === lo) { s += wt * (hi - lo); w += wt; }
      }
      out[ax] = w > 0 ? s / w / dx : 0;
    }
  }
  // One sweep of the transport along axis d (PLIC, Weymouth and Yue). A
  // cell that is not solved has no pressure to keep water out, so the water
  // that would fill it past 1 stays in the cells it was leaving.
  advect(d, cc) {
    const { n, N, S, f } = this, Ud = this.U[d], st = S[d], flux = this.flux ??= new Float64Array(n);
    this.normals();
    const at = (c) => Math.floor(c / st) % N[d];
    for (let c = 0; c < n; c++) { const s = Ud[c]; flux[c] = s > 0 ? this.strip(c - st, d, 1, s) : s < 0 ? -this.strip(c, d, -1, -s) : 0; }
    for (let pass = 0; pass < 2; pass++) for (let c = 0; c < n; c++) {
      if (cc[c]) continue;
      const lo = flux[c], hi = at(c) === N[d] - 1 ? 0 : flux[c + st], into = Math.max(lo, 0) + Math.max(-hi, 0), out = Math.max(-lo, 0) + Math.max(hi, 0);
      if (!(f[c] + into - out > 1) || !(into > 0)) continue;
      const k = Math.max(0, (1 - f[c] + out) / into);
      if (lo > 0) flux[c] = lo * k;
      if (hi < 0) flux[c + st] = hi * k;
      this.held += into * (1 - k);
    }
    for (let c = 0; c < n; c++) {
      const last = at(c) === N[d] - 1, out = last ? 0 : flux[c + st], so = last ? 0 : Ud[c + st];
      f[c] += flux[c] - out + cc[c] * (so - Ud[c]);
    }
  }
  start() { if (!this.started) { this.geometry(); this.hubs(); this.settle(); this.started = true; } }
  // The fastest face with water on one of its sides (cells per second).
  fastest() {
    const { n, N, S, f, W } = this;
    this.start();
    let top = 0;
    for (let a = 0; a < 3; a++) { const Wa = W[a], st = S[a]; for (let c = st; c < n; c++) { if (!(f[c] > 0 || f[c - st] > 0) || Math.floor(c / st) % N[a] === 0) continue; const v = Math.abs(Wa[c]); if (v > top) top = v; } }
    return top;
  }
  step(dt) {
    let left = dt;
    while (left > 1e-15) {
      const top = this.fastest();
      const part = Math.min(left, top > 0 ? this.cfl / top : left);
      this.part(part); left -= part;
    }
  }
  // Gives the water above a height (in cells) the velocity (u, v, w) in m/s: psi = u . x on its
  // surface, and the same velocity to its free water.
  launch(u, v, w, above = -Infinity) {
    const { nx, ny, n, dx, links, X, ps } = this;
    this.start();
    for (let l = 0; l < links.length; l += 2) {
      const ax = links[l], c = links[l + 1], pos = [c % nx + 0.5, Math.floor(c / nx) % ny + 0.5, Math.floor(c / (nx * ny)) + 0.5];
      pos[ax] = X[ax][c];
      if (pos[1] > above) ps[ax][c] = dx * (u * pos[0] + v * pos[1] + w * pos[2]);
    }
    for (let c = 0; c < n; c++) if (Math.floor(c / nx) % ny + 0.5 > above) { this.u[0][c] = u / dx; this.u[1][c] = v / dx; this.u[2][c] = w / dx; }
    this.hubs(); this.settle();
  }
  // One part, the steps of links2d.mjs part(): half a part of Bernoulli on
  // the crossings as they are, transport of f and of the water's momentum,
  // psi carried to the new crossings, bodies matched where they meet, free
  // water landing on the surface, the solve.
  part(dt) {
    const { nx, ny, nz, n, f, kind, g, dx, links, X, ps, nq, W, U, S, N, cls, ocls, lab, u, u0, pm, wm, wp } = this;
    this.start();
    const cc = this.cc ??= new Float64Array(n);
    for (let c = 0; c < n; c++) cc[c] = kind[c];
    ocls.set(cls);
    const size = [];
    for (let c = 0; c < n; c++) if (lab[c] >= 0) size[lab[c]] = (size[lab[c]] || 0) + 1;
    let ids = this.bodies;
    const vel = this.iv ??= [0, 0, 0], pos = [0, 0, 0];
    const place = (ax, c) => { pos[0] = c % nx + 0.5; pos[1] = Math.floor(c / nx) % ny + 0.5; pos[2] = Math.floor(c / (nx * ny)) + 0.5; pos[ax] = X[ax][c]; };
    // the surface before the part, for 3
    this.surface();
    // 1. The velocities half a part later, on the same wet cells.
    for (let l = 0; l < links.length; l += 2) {
      const ax = links[l], c = links[l + 1], cv = this.cv, o = 3 * (l >> 1);
      place(ax, c);
      ps[ax][c] -= 0.5 * dt * (0.5 * dx * dx * (cv[o] * cv[o] + cv[o + 1] * cv[o + 1] + cv[o + 2] * cv[o + 2]) + g * dx * pos[1]);
    }
    this.hubs(); this.settle(1, 0.5 * dt, 0.5 * dt);
    // 2. Transport with them, the three sweeps in a different order each
    // part. The water that passes a face takes the momentum of the cell it
    // leaves with it. wm, wp: the water of a cell that was free before the
    // part, and its momentum.
    for (let a = 0; a < 3; a++) for (let c = 0; c < n; c++) U[a][c] = W[a][c] * dt;
    const fall = g / dx * dt;
    for (let c = 0; c < n; c++) {
      wm[c] = cls[c] === 3 ? f[c] : 0;
      for (let a = 0; a < 3; a++) { u0[a][c] = u[a][c] - (a === 1 && cls[c] === 3 ? 0.5 * fall : 0); pm[a][c] = f[c] * u0[a][c]; wp[a][c] = wm[c] * u0[a][c]; }
    }
    const all = [pm[0], pm[1], pm[2], wm, wp[0], wp[1], wp[2]], per = this.per ??= Array.from({ length: 7 }, () => new Float64Array(n));
    const order = [[0, 1, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0], [0, 2, 1], [1, 0, 2]][this.sweep++ % 6];
    for (const d of order) {
      for (let c = 0; c < n; c++) { const m = f[c]; for (let q = 0; q < 7; q++) per[q][c] = m > 0 ? all[q][c] / m : 0; }
      this.advect(d, cc);
      const flux = this.flux, st = S[d];
      for (let c = st; c < n; c++) {
        const w = flux[c];
        if (w === 0 || Math.floor(c / st) % N[d] === 0) continue;
        const from = w > 0 ? c - st : c;
        for (let q = 0; q < 7; q++) { const t = w * per[q][from]; all[q][c] += t; all[q][c - st] -= t; }
      }
    }
    let lost = 0;
    for (let c = 0; c < n; c++) { if (f[c] < 0) { lost -= f[c]; f[c] = 0; } else if (f[c] > 1) { lost += f[c] - 1; f[c] = 1; } }
    this.clipped += lost;
    // 3. The new crossings, and psi carried to them from the surface before
    // the part with the velocities of 1.
    this.geometry();
    // The velocity of the water now in each cell, from its momentum; free
    // water takes the second half of gravity. A wall stops what moves into it.
    const idx = [0, 0, 0];
    for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      const c = i + nx * (j + ny * k);
      if (!(f[c] > 1e-12)) { u[0][c] = u[1][c] = u[2][c] = 0; continue; }
      idx[0] = i; idx[1] = j; idx[2] = k;
      for (let a = 0; a < 3; a++) {
        let v = pm[a][c] / f[c] - (a === 1 && cls[c] === 3 ? 0.5 * fall : 0);
        if (cls[c] === 3) { if (idx[a] === 0) v = Math.max(0, v); if (idx[a] === N[a] - 1) v = Math.min(0, v); }
        u[a][c] = v;
      }
    }
    // Each crossing keeps the body its psi came from and the velocity
    // there. A crossing at a solved cell all of whose water was free before
    // the part has no surface it moved from, even when another body's
    // surface is near: it is new (orph), and gets psi from its own water
    // below.
    const nl = links.length / 2;
    if (!this.src || this.src.length < nl) { this.src = new Int32Array(2 * nl); this.cu = new Float64Array(6 * nl); this.orph = new Uint8Array(2 * nl); }
    const { src, cu, orph } = this, todo = [], lof = this.lof ??= [new Int32Array(n), new Int32Array(n), new Int32Array(n)];
    for (let l = 0; l < links.length; l += 2) {
      const ax = links[l], c = links[l + 1], li = l >> 1;
      place(ax, c);
      const w = kind[c] ? c : c - S[ax];
      orph[li] = 0; lof[ax][c] = li;
      if (wm[w] > (1 - 1e-9) * f[w] || !this.nearest(pos[0], pos[1], pos[2], nq[ax][0][c], nq[ax][1][c], nq[ax][2][c])) { ps[ax][c] = NaN; orph[li] = 1; todo.push(l); this.orphans++; continue; }
      const P = this.pt;
      this.along();
      ps[ax][c] = this.pp - dt * (0.5 * (vel[0] * vel[0] + vel[1] * vel[1] + vel[2] * vel[2]) + 0.5 * g * dx * (P[1] + pos[1])) + dx * (vel[0] * (pos[0] - P[0]) + vel[1] * (pos[1] - P[1]) + vel[2] * (pos[2] - P[2]));
      src[li] = this.pb; cu[3 * li] = vel[0]; cu[3 * li + 1] = vel[1]; cu[3 * li + 2] = vel[2];
    }
    // A body none of whose crossings has a source was free water before the
    // part: velocities by cell, which need not be the gradient of anything.
    // Its potential is the one whose differences between its cells miss
    // those velocities least in the sum of squares, and psi at a crossing
    // is that potential taken from the cell to the crossing with the cell's
    // velocity. psi taken from crossing to crossing instead depends on the
    // path when the velocities differ; a ball 3 cells across, with crossings
    // 0.01 to 0.03 cells from the cell centres, reached 18 m/s with it.
    if (todo.length) {
      const state = new Uint8Array(this.bodies);
      for (let l = 0; l < links.length; l += 2) { const ax = links[l], c = links[l + 1]; state[lab[kind[c] ? c : c - S[ax]]] |= ps[ax][c] === ps[ax][c] ? 1 : 2; }
      const loc = this.loc ??= new Int32Array(n);
      for (let b = 0; b < this.bodies; b++) {
        if (state[b] !== 2) continue;
        const cells = [];
        for (let c = 0; c < n; c++) if (lab[c] === b) { loc[c] = cells.length; cells.push(c); }
        const m = cells.length, uc = new Float64Array(3 * m), rhs = new Float64Array(m), x = new Float64Array(m), r = new Float64Array(m), p = new Float64Array(m), Ap = new Float64Array(m);
        for (let e = 0; e < m; e++) { const c = cells[e]; for (let a = 0; a < 3; a++) uc[3 * e + a] = pm[a][c] / f[c] - (a === 1 ? 0.5 * fall * wm[c] / f[c] : 0); }
        const nbr = (c, a, sg) => { const q = Math.floor(c / S[a]) % N[a] + sg; return q >= 0 && q < N[a] && lab[c + sg * S[a]] === b ? loc[c + sg * S[a]] : -1; };
        for (let e = 0; e < m; e++) for (let a = 0; a < 3; a++) for (let sg = -1; sg <= 1; sg += 2) { const o = nbr(cells[e], a, sg); if (o >= 0) rhs[e] -= sg * 0.5 * (uc[3 * e + a] + uc[3 * o + a]); }
        const mul = (v, out) => { for (let e = 0; e < m; e++) { let t = 0; for (let a = 0; a < 3; a++) for (let sg = -1; sg <= 1; sg += 2) { const o = nbr(cells[e], a, sg); if (o >= 0) t += v[e] - v[o]; } out[e] = t; } };
        let rr = 0; for (let e = 0; e < m; e++) { r[e] = rhs[e]; p[e] = r[e]; rr += r[e] * r[e]; }
        const stop = 1e-24 * rr;
        for (let it = 0; it < 4 * m && rr > stop && rr > 0; it++) {
          mul(p, Ap);
          let pAp = 0; for (let e = 0; e < m; e++) pAp += p[e] * Ap[e];
          if (!(pAp > 0)) break;
          const al = rr / pAp; let r2 = 0;
          for (let e = 0; e < m; e++) { x[e] += al * p[e]; r[e] -= al * Ap[e]; r2 += r[e] * r[e]; }
          const be = r2 / rr; rr = r2;
          for (let e = 0; e < m; e++) p[e] = r[e] + be * p[e];
        }
        const id = ids++;
        for (let t = todo.length - 1; t >= 0; t--) {
          const l = todo[t], ax = links[l], c = links[l + 1], w = kind[c] ? c : c - S[ax];
          if (lab[w] !== b) continue;
          const e = loc[w], li = l >> 1;
          place(ax, c);
          const d0 = pos[0] - (w % nx + 0.5), d1 = pos[1] - (Math.floor(w / nx) % ny + 0.5), d2 = pos[2] - (Math.floor(w / (nx * ny)) + 0.5);
          ps[ax][c] = dx * dx * (x[e] + uc[3 * e] * d0 + uc[3 * e + 1] * d1 + uc[3 * e + 2] * d2);
          src[li] = id; cu[3 * li] = uc[3 * e] * dx; cu[3 * li + 1] = uc[3 * e + 1] * dx; cu[3 * li + 2] = uc[3 * e + 2] * dx;
          todo.splice(t, 1);
        }
        this.made = (this.made || 0) + 1;
      }
    }
    // A crossing with no surface near it before the part, on a body that
    // has others with one, is on water that was free. It takes psi from the
    // nearest crossing that has one, along the velocity of its own water,
    // and that crossing's body.
    const own = [0, 0, 0], q = [0, 0, 0];
    const water = (ax, c) => {
      const a = c - S[ax], fr = ocls[a] === 3 ? a : ocls[c] === 3 ? c : -1, w = kind[a] ? a : c;
      for (let e = 0; e < 3; e++) own[e] = fr >= 0 ? u0[e][fr] - (e === 1 ? 0.5 * fall : 0) : u[e][w];
    };
    while (todo.length) {
      const got = [];
      for (let e = 0; e < todo.length; e++) {
        const ax = links[todo[e]], c = links[todo[e] + 1];
        place(ax, c); q[0] = pos[0]; q[1] = pos[1]; q[2] = pos[2];
        let best = Infinity, bp = 0, bx = 0, by = 0, bz = 0, bs = -1;
        for (let l = 0; l < links.length; l += 2) {
          const a2 = links[l], c2 = links[l + 1];
          if (ps[a2][c2] !== ps[a2][c2]) continue;
          place(a2, c2);
          const d2 = (pos[0] - q[0]) ** 2 + (pos[1] - q[1]) ** 2 + (pos[2] - q[2]) ** 2;
          if (d2 < best) { best = d2; bp = ps[a2][c2]; bx = pos[0]; by = pos[1]; bz = pos[2]; bs = src[l >> 1]; }
        }
        if (best > 8) continue;
        water(ax, c);
        got.push(e, bp + dx * dx * (own[0] * (q[0] - bx) + own[1] * (q[1] - by) + own[2] * (q[2] - bz)), bs, own[0], own[1], own[2]);
      }
      const set = (l, val, body, w0, w1, w2) => { ps[links[l]][links[l + 1]] = val; src[l >> 1] = body; cu[3 * (l >> 1)] = w0 * dx; cu[3 * (l >> 1) + 1] = w1 * dx; cu[3 * (l >> 1) + 2] = w2 * dx; };
      if (!got.length) { const l = todo.shift(); water(links[l], links[l + 1]); set(l, 0, ids++, own[0], own[1], own[2]); continue; }
      for (let e = got.length - 6; e >= 0; e -= 6) { set(todo[got[e]], got[e + 1], got[e + 2], got[e + 3], got[e + 4], got[e + 5]); todo.splice(got[e], 1); }
    }
    // Two bodies that were apart before the part each hold psi up to their
    // own constant. Around each cube with crossings of two bodies, each
    // crossing's psi is taken to the mean point of the crossings with its
    // velocity, and the difference there is the constant between the two.
    // The largest body keeps its psi.
    this.hubs();
    const { cst, cl, cm, cx, nv } = this, pairs = new Map();
    for (let v = 0; v < nv; v++) {
      const o0 = cst[v], o1 = cst[v + 1];
      if (o1 - o0 < 2) continue;
      let two = false; for (let o = o0 + 1; o < o1 && !two; o++) two = src[cl[o]] !== src[cl[o0]];
      if (!two) continue;
      let m0 = 0, m1 = 0, m2 = 0, cnt = 0;
      for (let o = o0; o < o1; o++) { if (cm[o]) continue; m0 += cx[3 * o]; m1 += cx[3 * o + 1]; m2 += cx[3 * o + 2]; cnt++; }
      if (cnt < 2) continue;
      m0 /= cnt; m1 /= cnt; m2 /= cnt;
      const at = (o) => { const li = cl[o]; return ps[links[2 * li]][links[2 * li + 1]] + dx * (cu[3 * li] * (m0 - cx[3 * o]) + cu[3 * li + 1] * (m1 - cx[3 * o + 1]) + cu[3 * li + 2] * (m2 - cx[3 * o + 2])); };
      for (let a = o0; a < o1; a++) for (let b2 = a + 1; b2 < o1; b2++) {
        if (cm[a] || cm[b2] || src[cl[a]] === src[cl[b2]]) continue;
        const lo = src[cl[a]] < src[cl[b2]] ? a : b2, hi = a + b2 - lo, key = src[cl[lo]] + ',' + src[cl[hi]], e = pairs.get(key) || [src[cl[lo]], src[cl[hi]], 0, 0];
        e[2] += at(lo) - at(hi); e[3]++; pairs.set(key, e);
      }
    }
    if (pairs.size) {
      const adj = new Map(), shift = new Map();
      const join = (a, b2, d) => { if (!adj.has(a)) adj.set(a, []); adj.get(a).push(b2, d); };
      for (const [lo, hi, sum, cnt] of pairs.values()) { join(lo, hi, sum / cnt); join(hi, lo, -sum / cnt); }
      for (const a of [...adj.keys()].sort((p1, p2) => (size[p2] || 0) - (size[p1] || 0))) {
        if (shift.has(a)) continue;
        shift.set(a, 0);
        for (const queue = [a]; queue.length;) {
          const b2 = queue.pop(), l = adj.get(b2);
          for (let e = 0; e < l.length; e += 2) if (!shift.has(l[e])) { shift.set(l[e], shift.get(b2) + l[e + 1]); queue.push(l[e]); }
        }
      }
      for (let l = 0; l < links.length; l += 2) if (shift.has(src[l >> 1])) ps[links[l]][links[l + 1]] += shift.get(src[l >> 1]);
      this.matched += pairs.size;
    }
    // Free water that is now in a cell of the surface has joined it. It
    // takes the velocity u of the flow there, and the part of the impulse
    // m (u_free - u) along the normal passes to psi at the crossings of the
    // cell, each standing for the area dx^2 / |n_axis| (links2d.mjs). A
    // new crossing already has psi from the free water itself.
    const hits = [];
    for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      const e = i + nx * (j + ny * k), m = wm[e];
      if (!(m > 1e-14) || cls[e] === 3) continue;
      idx[0] = i; idx[1] = j; idx[2] = k;
      hits.length = 0;
      for (let ax = 0; ax < 3; ax++) { if (X[ax][e] === X[ax][e]) hits.push(ax, e); if (idx[ax] < N[ax] - 1 && X[ax][e + S[ax]] === X[ax][e + S[ax]]) hits.push(ax, e + S[ax]); }
      if (!hits.length) { this.sunk += m; continue; }
      const uf = wp[0][e] / m * dx, vf = (wp[1][e] / m - 0.5 * fall) * dx, wf = wp[2][e] / m * dx, cnt = hits.length / 2;
      for (let h = 0; h < hits.length; h += 2) {
        const ax = hits[h], c = hits[h + 1], n0 = nq[ax][0][c], n1 = nq[ax][1][c], n2 = nq[ax][2][c];
        place(ax, c);
        if (orph[lof[ax][c]] || !this.nearest(pos[0], pos[1], pos[2], n0, n1, n2)) continue;
        this.along();
        ps[ax][c] += m / cnt * dx * ((uf - vel[0]) * n0 + (vf - vel[1]) * n1 + (wf - vel[2]) * n2) * Math.abs(nq[ax][ax][c]);
      }
      this.landed += m;
    }
    this.hubs();
    // 4. Phi and the velocities of the new state.
    this.settle(2, dt);
    this.t += dt; this.steps++;
  }
  // Kinetic energy from the faces (each face's velocity squared times the
  // water in the unit cube around it), potential energy with the centroid
  // of the water under each cell's PLIC plane, volume, the volume of the
  // free water.
  energy() {
    this.start();
    const { nx, ny, nz, f, g, dx, K, W, S } = this;
    let t2 = 0, pe = 0, vol = 0;
    const idx = [0, 0, 0];
    for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      const c = i + nx * (j + ny * k);
      idx[0] = i; idx[1] = j; idx[2] = k;
      for (let ax = 0; ax < 3; ax++) {
        if (idx[ax] === 0 || !K[ax][c]) continue;
        const a = c - S[ax];
        t2 += W[ax][c] ** 2 * (this.strip(a, ax, 1, 0.5) + this.strip(c, ax, -1, 0.5));
      }
      vol += f[c];
      if (f[c] >= 1) pe += j + 0.5;
      else if (f[c] > 0) {
        // the integral over s of the water below the height s, three Gauss points in each of 16 intervals
        let below = 0;
        for (let q = 0; q < 16; q++) below += (5 * this.strip(c, 1, -1, (q + 0.5 - 0.5 * Math.sqrt(0.6)) / 16) + 8 * this.strip(c, 1, -1, (q + 0.5) / 16) + 5 * this.strip(c, 1, -1, (q + 0.5 + 0.5 * Math.sqrt(0.6)) / 16)) / 288;
        pe += j * f[c] + f[c] - below;
      }
    }
    let fv = 0;
    for (let c = 0; c < this.n; c++) if (this.cls[c] === 3) fv += f[c];
    const ke = 0.5 * t2 * dx ** 5;
    return { ke, ke2: ke, pe: pe * g * dx ** 4, vol: vol * dx ** 3, free: fv * dx ** 3 };
  }
}
