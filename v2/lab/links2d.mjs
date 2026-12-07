// The v2 scheme in two dimensions. State: the volume fraction f of each
// cell, and the potential psi ON the water surface (Zakharov 1968: the
// surface potential is the variable conjugate to the surface height),
// stored at the points where the surface crosses the links between cell
// centres. No velocity is stored and no pressure is solved for.
//
// Geometry. A cell is wet when its centre is under water, f > 1/2 (a line
// through the centre of a square halves it). A link between the centres of
// a wet and a dry cell is crossed by the surface at the share theta of its
// length from the wet centre. theta comes from f: for a surface across the
// link, the plane with the mean normal of the two cells that holds the
// water of the unit square around the face between them; for a surface
// along the link, the distances of the two centres from the PLIC lines of
// their cells; the two weighted by the square of the normal's component
// along the link. Both are exact for a plane.
//
// The solve. Phi at the centres of the wet cells is the harmonic function
// with the value psi on the surface: the five-point Laplacian, and for a
// crossed link the difference (psi - Phi) / theta (the ghost fluid method
// of Gibou et al. 2002). The matrix is symmetric and positive definite. A
// linear potential is reproduced exactly whatever the shape of the
// surface, because every link difference is exact for it: a uniform flow
// through the grid is exact, and the scheme has no preferred frame.
//
// Transport. The faces of the cells are the links, so the four faces of a
// wet cell sum to zero: they are its row of the solve. f moves with them
// (PLIC, split, Weymouth and Yue 2010, whose correction applies to the
// cells with f > 1/2, the wet ones). A face between two dry cells next to
// the surface takes the velocity of the surface there: across the surface
// from the links around, along it the derivative of psi along the
// polyline below. Faces further out continue those.
//
// Time. The crossings of a corner's four links are joined to their mean,
// which makes the surface a polyline with psi linear along each piece. The
// velocity u at a point is the velocities of the links of the solve, linear
// between the links around it. After f has moved, each new crossing Q takes for P the nearest
// point of the polyline before the step, and
//   psi(Q, t + dt) = psi(P, t) - dt (|u(P)|^2 / 2 + g y_Q) + u(P) . (Q - P),
// Bernoulli at zero pressure along the path from P to Q. psi and u are
// continuous functions of position, so two crossings that are close hold
// values that differ in proportion to their distance, and the difference
// (psi - Phi) / theta of a short link stays a velocity.
//
// Not in this file yet: water with no wet cell (a film thinner than half a
// cell, a drop smaller than a cell) has no surface point and moves only
// with the velocity continued from wet water nearby; two bodies of water
// that meet are not brought to one gauge; closed cavities; solids.
import { Luke2D } from './luke2d.mjs';
export class Links2D extends Luke2D {
  constructor(o) {
    super(o);
    const { nx, ny, n } = this, nv = this.nv = (nx + 1) * (ny + 1), F = (m = n) => new Float64Array(m), B = (m = n) => new Uint8Array(m);
    Object.assign(this, { x: F(), FU: F(), FV: F(), KU: B(), KV: B(), D: F(), hx: F(), hy: F(), cut: B(),
      // per link: the crossing (x on the link between c - 1 and c, y on the link between c - nx and c; NaN without one), theta, psi, the normal
      XU: F(), YV: F(), thU: F(), thV: F(), psU: F(), psV: F(), nUx: F(), nUy: F(), nVx: F(), nVy: F(),
      oXU: F(), oYV: F(), opU: F(), opV: F(), oUx: F(), oUy: F(), oVx: F(), oVy: F(),
      // per corner: the mean of the crossings around it
      hub: B(nv), hubx: F(nv), huby: F(nv), hubp: F(nv), htx: F(nv), hty: F(nv), htp: F(nv), hu: F(nv), hv: F(nv), ohub: B(nv), ohubx: F(nv), ohuby: F(nv), ohubp: F(nv) });
    this.passes = o.passes ?? 4; this.cfl = o.cfl ?? 0.4; this.floor = o.floor ?? 1e-4; this.tol = o.tol ?? 1e-12;
  }
  // theta of the link from wet cell w to dry cell d along axis ax (0: x, 1:
  // y), sg = +1 when d is the upper one. Leaves the normal in this.qx, qy.
  cross(w, d, ax, sg) {
    const { mx, my, hx, hy, cut, D } = this;
    let gx = mx[w] + mx[d], gy = my[w] + my[d];
    const len = Math.hypot(gx, gy);
    if (len < 1e-12) { gx = ax ? 0 : sg; gy = ax ? sg : 0; } else { gx /= len; gy /= len; }
    this.qx = gx; this.qy = gy;
    const ne = Math.max(0, sg * (ax ? gy : gx));
    // across: the plane that holds the water of the square around the face
    let across = 0.5;
    if (ne > 1e-6) {
      const fill = this.strip(w, ax, sg, 0.5) + this.strip(d, ax, -sg, 0.5), s = Math.abs(gx) + Math.abs(gy), m1 = Math.abs(gx) / s, m2 = Math.abs(gy) / s;
      across = Math.min(1, Math.max(0, 0.5 + (Luke2D.alphaOf(m1, m2, fill) - 0.5) / Math.hypot(m1, m2) / ne));
    }
    // along: the distances of the two centres from the PLIC lines
    const nw = sg * (ax ? hy[w] : hx[w]), nd = sg * (ax ? hy[d] : hx[d]);
    const dw = Math.max(0, cut[w] ? D[w] : cut[d] ? D[d] + nd : 0.5), dd = Math.min(0, cut[d] ? D[d] : cut[w] ? D[w] - nw : -0.5);
    const along = dw - dd > 1e-12 ? dw / (dw - dd) : 0.5;
    return Math.min(1, Math.max(0, ne * ne * across + (1 - ne * ne) * along));
  }
  // Wet cells (kind 1), the PLIC lines, the crossings of the links.
  geometry() {
    const { nx, ny, n, f, kind, D, hx, hy, cut, XU, YV, thU, thV, nUx, nUy, nVx, nVy } = this;
    for (let c = 0; c < n; c++) { if (f[c] < 1e-10) f[c] = 0; else if (f[c] > 1 - 1e-10) f[c] = 1; }
    this.normals();
    for (let c = 0; c < n; c++) {
      kind[c] = f[c] > 0.5 ? 1 : 0; cut[c] = 0; D[c] = 0; hx[c] = hy[c] = 0;
      if (!(f[c] > 0 && f[c] < 1)) continue;
      let mx = this.mx[c], my = this.my[c];
      const len = Math.hypot(mx, my);
      if (len < 1e-12) { mx = 0; my = 1; } else { mx /= len; my /= len; }
      const s = Math.abs(mx) + Math.abs(my), m1 = Math.abs(mx) / s, m2 = Math.abs(my) / s;
      hx[c] = mx; hy[c] = my; cut[c] = 1; D[c] = (Luke2D.alphaOf(m1, m2, f[c]) - 0.5) / Math.hypot(m1, m2);
    }
    for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      const c = i + nx * j;
      XU[c] = NaN; YV[c] = NaN;
      if (i > 0 && kind[c] !== kind[c - 1]) {
        const th = kind[c] ? this.cross(c, c - 1, 0, -1) : this.cross(c - 1, c, 0, 1);
        thU[c] = Math.max(this.floor, th); XU[c] = kind[c] ? i + 0.5 - th : i - 0.5 + th; nUx[c] = this.qx; nUy[c] = this.qy;
      }
      if (j > 0 && kind[c] !== kind[c - nx]) {
        const th = kind[c] ? this.cross(c, c - nx, 1, -1) : this.cross(c - nx, c, 1, 1);
        thV[c] = Math.max(this.floor, th); YV[c] = kind[c] ? j + 0.5 - th : j - 0.5 + th; nVx[c] = this.qx; nVy[c] = this.qy;
      }
    }
  }
  // The mean of the crossings around each corner, and of their psi. A wall
  // mirrors the links.
  hubs() {
    const { nx, ny, XU, YV, psU, psV, hub, hubx, huby, hubp } = this, NV = nx + 1;
    const X = [0, 0, 0, 0], Y = [0, 0, 0, 0], P = [0, 0, 0, 0];
    for (let J = 0; J <= ny; J++) for (let I = 0; I <= nx; I++) {
      const v = I + NV * J;
      let sx = 0, sy = 0, sp = 0, cnt = 0;
      const add = (x, y, p) => { X[cnt & 3] = x; Y[cnt & 3] = y; P[cnt & 3] = p; sx += x; sy += y; sp += p; cnt++; };
      if (I > 0 && I < nx) {
        const lo = J > 0 ? I + nx * (J - 1) : I + nx * J, hi = J < ny ? I + nx * J : I + nx * (J - 1);
        if (XU[lo] === XU[lo]) add(XU[lo], J - 0.5, psU[lo]);
        if (XU[hi] === XU[hi]) add(XU[hi], J + 0.5, psU[hi]);
      }
      if (J > 0 && J < ny) {
        const le = I > 0 ? I - 1 + nx * J : I + nx * J, ri = I < nx ? I + nx * J : I - 1 + nx * J;
        if (YV[le] === YV[le]) add(I - 0.5, YV[le], psV[le]);
        if (YV[ri] === YV[ri]) add(I + 0.5, YV[ri], psV[ri]);
      }
      hub[v] = cnt;
      if (cnt) { hubx[v] = sx / cnt; huby[v] = sy / cnt; hubp[v] = sp / cnt; }
      if (cnt === 2) {
        // two crossings: the direction from one to the other and the derivative of psi along it
        const ex = X[1] - X[0], ey = Y[1] - Y[0], l = Math.hypot(ex, ey);
        if (l > 1e-9) { this.htx[v] = ex / l; this.hty[v] = ey / l; this.htp[v] = (P[1] - P[0]) / l; } else hub[v] = 1;
      }
    }
  }
  // Everything that follows from f and psi: Phi and the link velocities per
  // unit time (cells per second).
  settle() {
    const { nx, ny, n, phi, kind, x, dx, FU, FV, KU, KV, thU, thV, psU, psV } = this;
    const diag = this.diag ??= new Float64Array(n), ax = this.ax ??= new Float64Array(n), ay = this.ay ??= new Float64Array(n), b = this.b ??= new Float64Array(n);
    diag.fill(0); ax.fill(0); ay.fill(0); b.fill(0);
    let cells = 0;
    for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      const c = i + nx * j;
      if (!kind[c]) continue;
      cells++;
      if (i > 0) { if (kind[c - 1]) diag[c] += 1; else { diag[c] += 1 / thU[c]; b[c] += psU[c] / thU[c] } }
      if (i < nx - 1) { const m = c + 1; if (kind[m]) { diag[c] += 1; ax[c] = -1; } else { diag[c] += 1 / thU[m]; b[c] += psU[m] / thU[m] } }
      if (j > 0) { if (kind[c - nx]) diag[c] += 1; else { diag[c] += 1 / thV[c]; b[c] += psV[c] / thV[c] } }
      if (j < ny - 1) { const m = c + nx; if (kind[m]) { diag[c] += 1; ay[c] = -1; } else { diag[c] += 1 / thV[m]; b[c] += psV[m] / thV[m] } }
    }
    for (let c = 0; c < n; c++) x[c] = kind[c] ? phi[c] : 0;
    this.pcg(diag, ax, ay, b, x);
    for (let c = 0; c < n; c++) phi[c] = kind[c] ? x[c] : 0;
    this.cells = cells; this.work += cells;
    FU.fill(0); FV.fill(0); KU.fill(0); KV.fill(0);
    const k = 1 / (dx * dx);
    for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      const c = i + nx * j;
      if (i > 0) {
        const a = c - 1;
        if (kind[a] && kind[c]) { FU[c] = (phi[c] - phi[a]) * k; KU[c] = 1; }
        else if (kind[a]) { FU[c] = (psU[c] - phi[a]) / thU[c] * k; KU[c] = 1; }
        else if (kind[c]) { FU[c] = (phi[c] - psU[c]) / thU[c] * k; KU[c] = 1; }
      }
      if (j > 0) {
        const a = c - nx;
        if (kind[a] && kind[c]) { FV[c] = (phi[c] - phi[a]) * k; KV[c] = 1; }
        else if (kind[a]) { FV[c] = (psV[c] - phi[a]) / thV[c] * k; KV[c] = 1; }
        else if (kind[c]) { FV[c] = (phi[c] - psV[c]) / thV[c] * k; KV[c] = 1; }
      }
    }
    // The velocity of the surface at each corner with crossings (cells per
    // second): across the surface from the links around it, along the
    // surface the derivative of psi from one crossing to the other.
    const { hub, hubx, huby, htx, hty, htp, hu, hv } = this, NV = nx + 1;
    for (let v = 0; v < this.nv; v++) {
      if (!hub[v]) continue;
      this.velocity(hubx[v], huby[v]);
      let u = this.iu / dx, w = this.iv / dx;
      if (hub[v] === 2) { const along = htp[v] * k - (u * htx[v] + w * hty[v]); u += along * htx[v]; w += along * hty[v]; }
      hu[v] = u; hv[v] = w;
    }
    // Links between dry cells: the velocity of the surface at their two
    // sides, then the mean of the known parallel links next to them.
    const side = [];
    for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      const c = i + nx * j;
      if (i > 0 && !KU[c]) { const lo = i + NV * j, hi = lo + NV, m = (hub[lo] ? 1 : 0) + (hub[hi] ? 1 : 0); if (m) side.push(0, c, ((hub[lo] ? hu[lo] : 0) + (hub[hi] ? hu[hi] : 0)) / m); }
      if (j > 0 && !KV[c]) { const le = i + NV * j, ri = le + 1, m = (hub[le] ? 1 : 0) + (hub[ri] ? 1 : 0); if (m) side.push(1, c, ((hub[le] ? hv[le] : 0) + (hub[ri] ? hv[ri] : 0)) / m); }
    }
    for (let q = 0; q < side.length; q += 3) { if (side[q]) { FV[side[q + 1]] = side[q + 2]; KV[side[q + 1]] = 2; } else { FU[side[q + 1]] = side[q + 2]; KU[side[q + 1]] = 2; } }
    for (let pass = 0; pass < this.passes; pass++) {
      const add = [];
      for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
        const c = i + nx * j;
        for (let tag = 0; tag < 2; tag++) {
          const W = tag ? FV : FU, K = tag ? KV : KU;
          if ((tag ? j : i) === 0 || K[c]) continue;
          let s = 0, m = 0;
          if (i > (tag === 0 ? 1 : 0) && K[c - 1]) { s += W[c - 1]; m++; }
          if (i < nx - 1 && K[c + 1]) { s += W[c + 1]; m++; }
          if (j > (tag === 1 ? 1 : 0) && K[c - nx]) { s += W[c - nx]; m++; }
          if (j < ny - 1 && K[c + nx]) { s += W[c + nx]; m++; }
          if (m) add.push(tag, c, s / m);
        }
      }
      for (let q = 0; q < add.length; q += 3) { const W = add[q] ? FV : FU, K = add[q] ? KV : KU; W[add[q + 1]] = add[q + 2]; K[add[q + 1]] = pass + 3; }
    }
  }
  // The velocity (m/s) at the point (x, y), in cells: each component linear
  // between the four links around the point that carry it. Walls mirror.
  velocity(x, y) {
    const { nx, ny, FU, FV, KU, KV, dx } = this;
    for (let tag = 0; tag < 2; tag++) {
      const W = tag ? FV : FU, K = tag ? KV : KU;
      const p = tag ? x - 0.5 : x, q = tag ? y : y - 0.5, i0 = Math.floor(p), j0 = Math.floor(q), tx = p - i0, ty = q - j0;
      let s = 0, w = 0;
      for (let b = 0; b < 2; b++) for (let a = 0; a < 2; a++) {
        const wt = (a ? tx : 1 - tx) * (b ? ty : 1 - ty);
        if (!(wt > 0)) continue;
        let i = i0 + a, j = j0 + b;
        if (tag) { if (i < 0) i = -1 - i; else if (i >= nx) i = 2 * nx - 1 - i; if (j <= 0 || j >= ny) { w += wt; continue; } }
        else { if (j < 0) j = -1 - j; else if (j >= ny) j = 2 * ny - 1 - j; if (i <= 0 || i >= nx) { w += wt; continue; } }
        const c = i + nx * j;
        if (K[c] === 1) { s += wt * W[c]; w += wt; }
      }
      const v = w > 0 ? s / w * dx : 0;
      if (tag) this.iv = v; else this.iu = v;
    }
  }
  // The nearest point of the polyline before the step to (qx, qy), among the
  // pieces whose surface faces the way (ax, ay) does. Leaves the point in
  // this.px, py and psi there in this.pp; false when there is none near.
  nearest(qx, qy, ax, ay) {
    const { nx, ny, oXU, oYV, opU, opV, oUx, oUy, oVx, oVy, ohub, ohubx, ohuby, ohubp } = this, NV = nx + 1;
    const i0 = Math.min(nx - 1, Math.max(0, Math.floor(qx))), j0 = Math.min(ny - 1, Math.max(0, Math.floor(qy)));
    let best = Infinity;
    const piece = (x0, y0, p0, h) => {
      if (!ohub[h]) return;
      const ex = ohubx[h] - x0, ey = ohuby[h] - y0, l2 = ex * ex + ey * ey;
      const t = l2 > 1e-24 ? Math.min(1, Math.max(0, ((qx - x0) * ex + (qy - y0) * ey) / l2)) : 0;
      const x = x0 + t * ex, y = y0 + t * ey, d2 = (qx - x) ** 2 + (qy - y) ** 2;
      if (d2 < best) { best = d2; this.px = x; this.py = y; this.pp = p0 + t * (ohubp[h] - p0); }
    };
    for (let j = Math.max(0, j0 - 2); j <= Math.min(ny - 1, j0 + 2); j++) for (let i = Math.max(0, i0 - 2); i <= Math.min(nx - 1, i0 + 2); i++) {
      const c = i + nx * j;
      if (oXU[c] === oXU[c] && oUx[c] * ax + oUy[c] * ay > -0.5) { piece(oXU[c], j + 0.5, opU[c], i + NV * j); piece(oXU[c], j + 0.5, opU[c], i + NV * (j + 1)); }
      if (oYV[c] === oYV[c] && oVx[c] * ax + oVy[c] * ay > -0.5) { piece(i + 0.5, oYV[c], opV[c], i + NV * j); piece(i + 0.5, oYV[c], opV[c], i + 1 + NV * j); }
    }
    return best < Infinity;
  }
  start() { if (!this.started) { this.geometry(); this.hubs(); this.settle(); this.started = true; } }
  faces(dt) {
    const { n, FU, FV } = this, U = this.U ??= new Float64Array(n), V = this.V ??= new Float64Array(n);
    this.start();
    for (let c = 0; c < n; c++) { U[c] = FU[c] * dt; V[c] = FV[c] * dt; }
  }
  // Kinetic energy as the solve has it: half the sum over the links of the
  // difference squared, over theta for a crossed link. Potential energy with
  // the centroid of the water under each cell's PLIC line.
  energy() {
    const { nx, ny, f, g, dx, kind, phi, KU, KV, psU, psV, thU, thV } = this;
    this.start();
    let t = 0, pe = 0, vol = 0;
    for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      const c = i + nx * j;
      if (i > 0 && KU[c] === 1) t += kind[c] && kind[c - 1] ? (phi[c] - phi[c - 1]) ** 2 : (psU[c] - phi[kind[c] ? c : c - 1]) ** 2 / thU[c];
      if (j > 0 && KV[c] === 1) t += kind[c] && kind[c - nx] ? (phi[c] - phi[c - nx]) ** 2 : (psV[c] - phi[kind[c] ? c : c - nx]) ** 2 / thV[c];
      vol += f[c];
      if (f[c] >= 1) pe += j + 0.5;
      else if (f[c] > 0) { let below = 0; for (let q = 0; q < 8; q++) below += this.strip(c, 1, -1, (q + 0.5) / 8) / 8; pe += j * f[c] + f[c] - below; }
    }
    return { ke: 0.5 * t, pe: pe * g * dx * dx * dx, vol: vol * dx * dx };
  }
  // One step of length dt, in parts that keep the fastest face below the
  // share cfl of a cell.
  step(dt) {
    let left = dt;
    while (left > 1e-15) {
      this.faces(1);
      let top = 0; for (let c = 0; c < this.n; c++) top = Math.max(top, Math.abs(this.U[c]), Math.abs(this.V[c]));
      const part = Math.min(left, top > 0 ? this.cfl / top : left);
      this.part(part); left -= part;
    }
  }
  part(dt) {
    const { nx, ny, n, f, kind, g, dx, XU, YV, psU, psV, nUx, nUy, nVx, nVy } = this;
    this.faces(dt);
    // 1. Transport.
    const cc = this.cc ??= new Float64Array(n);
    for (let c = 0; c < n; c++) cc[c] = kind[c];
    this.oXU.set(XU); this.oYV.set(YV); this.opU.set(psU); this.opV.set(psV); this.oUx.set(nUx); this.oUy.set(nUy); this.oVx.set(nVx); this.oVy.set(nVy);
    this.ohub.set(this.hub); this.ohubx.set(this.hubx); this.ohuby.set(this.huby); this.ohubp.set(this.hubp);
    if (this.sweep++ & 1) { this.advect(1, cc); this.advect(0, cc); } else { this.advect(0, cc); this.advect(1, cc); }
    let lost = 0;
    for (let c = 0; c < n; c++) { if (f[c] < 0) { lost -= f[c]; f[c] = 0; } else if (f[c] > 1) { lost += f[c] - 1; f[c] = 1; } }
    this.clipped = (this.clipped || 0) + lost;
    // 2. The new crossings, and psi carried to them from the old polyline.
    // The link velocities are still those before the step.
    this.geometry();
    const carry = (qx, qy, ax, ay) => {
      if (!this.nearest(qx, qy, ax, ay)) { this.orphans = (this.orphans || 0) + 1; return -dt * g * dx * qy; }
      this.velocity(this.px, this.py);
      const u = this.iu, v = this.iv;
      return this.pp - 0.5 * dt * (u * u + v * v) + dx * (u * (qx - this.px) + v * (qy - this.py)) - dt * g * dx * qy;
    };
    for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      const c = i + nx * j;
      psU[c] = XU[c] === XU[c] ? carry(XU[c], j + 0.5, nUx[c], nUy[c]) : 0;
      psV[c] = YV[c] === YV[c] ? carry(i + 0.5, YV[c], nVx[c], nVy[c]) : 0;
    }
    this.hubs();
    // 3. Phi and the velocities of the new state.
    this.settle();
    this.t += dt; this.steps++;
  }
}
