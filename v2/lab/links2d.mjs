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
// with the value psi on the surface: the five-point Laplacian over the wet
// cells and the dry cells next to them. A dry cell d next to a body has one
// value E_d of that body's potential, continued through the surface. Along
// each crossed link from a wet cell c to d the potential is the parabola
// through the cell behind c, c and d, and E_d is the value for which these
// parabolas miss psi at their crossings least in the sum of squares. With
// one link that is the face of Shortley and Weller (1938). With several, a
// crossing at the share theta of its link has the weight theta^2 at most,
// so crossings that lie close to one cell centre on different links do not
// divide their difference of psi by their distance. The matrix is not
// symmetric. A linear potential is reproduced exactly whatever the shape of
// the surface: a uniform flow through the grid is exact, and the scheme has
// no preferred frame.
//
// The velocity. The potential of a body is continued two cells further
// into the air, along each axis by the cubic, parabola or line through the
// values there are. The velocity at a point is the difference of that
// potential across the faces around it, linear between them. It is what
// the crossings use in 1 and 3 below.
//
// Transport. The four faces of a wet cell sum to zero: they are its row of
// the solve. f moves with them (PLIC, split, Weymouth and Yue 2010, whose
// correction applies to the solved cells). A face between two dry cells is
// in the air above the water it carries, where the continued potential has
// every short wave larger than at the surface, so it takes the velocity at
// the surface instead: at the means of the crossings around its two ends.
// Faces further out continue those.
//
// Time. The crossings of a corner's four links are joined to their mean,
// which makes the surface a polyline with psi linear along each piece. The
// velocity u at a point is linear between the faces of the solve around
// it. A part of length dt:
//   1. psi at the crossings as they are takes half a part of the change of
//      Phi at a fixed point, -(|u|^2 / 2 + g y), and the solve is repeated
//      on the same wet cells: the velocities at t + dt / 2.
//   2. f moves with them.
//   3. Each new crossing Q takes for P the nearest point of the polyline
//      before the part, and
//        psi(Q, t + dt) = psi(P, t) - dt (|u|^2 / 2 + g (y_P + y_Q) / 2) + u . (Q - P)
//      with u of 1 at P: Bernoulli at zero pressure along the path.
//   4. The solve on the new wet cells.
// For a wave of small amplitude this is kick, drift, kick. psi and u are
// continuous functions of position, so two crossings that are close hold
// values that differ in proportion to their distance.
//
// Free water. A wet cell is solved when it is in a block of two by two wet
// centres or next to such a cell. Any narrower water has no values of Phi
// but those on its own links, and the pressure across it is of the order
// of its width. It moves in free flight: each cell of it holds its own
// velocity, its momentum moves with the water through the faces, and
// gravity acts as half a part before and after the transport. A cell with
// no solve does not keep water out, so water that would fill it past 1
// stays where it was.
//
// Bodies. The solved cells joined through faces are a body, and psi of a
// body is free by a constant. Each body has its own values in the dry
// cells around it. When the surface first runs from one body to another,
// the constant between them is the difference of psi where they meet, and
// the smaller body is shifted by it. A body made of water that was free
// gets the potential whose differences between its cells miss the cells'
// velocities least in the sum of squares.
//
// Landing. Free water that comes to a cell of the surface joins it at the
// velocity u of the flow there. The momentum of a potential flow is the
// integral of psi n over its surface, so the part of the impulse
// m (u_free - u) along the normal n passes to psi at that place. The part
// along the surface has no potential flow to go to and is lost: it is the
// vortex sheet a potential cannot hold.
//
// Not in this file yet: a body that meets itself (a jet that lands on its
// own water) closes a loop, and the jump of psi left where it closes is the
// circulation around the loop, which a single-valued Phi cannot hold;
// closed cavities; solids.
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
      hub: B(nv), hubx: F(nv), huby: F(nv), hubp: F(nv), hu: F(nv), hv: F(nv), ohub: B(nv), ohubx: F(nv), ohuby: F(nv), ohubp: F(nv) });
    this.passes = o.passes ?? 4; this.free = o.free ?? true; this.rule = o.rule ?? 3;
    // free water: the class of each cell (0 no water, 1 solved, 2 at the surface of solved water, 3 free), its velocity in cells per second, its momentum during transport
    Object.assign(this, { cls: B(), ocls: B(), ux: F(), uy: F(), ux0: F(), uy0: F(), pu: F(), pv: F() }); this.cfl = o.cfl ?? 0.4; this.floor = o.floor ?? 1e-4; this.tol = o.tol ?? 1e-12;
    // the velocity at each crossing (cells per second)
    Object.assign(this, { cUx: F(), cUy: F(), cVx: F(), cVy: F() });
    this.elvira = o.elvira ?? true;          // PLIC normals exact for a straight surface
    this.gx = o.gx ?? 0;                     // gravity along -x, for a box at an angle (tilt.mjs); free water does not have it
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
    // Solved cells: a wet centre that is in a block of two by two wet
    // centres (a wall mirrors), or has such a cell next to it. Water
    // narrower than that cannot hold a potential on this grid: a body of
    // one or two wet cells has no values but those on its own links. The
    // pressure across it is of the order of its width, and it moves in
    // free flight. (rule 1: any wet centre with a wet centre next to it.
    // rule 2: only the cells of the blocks.)
    const { cls } = this, wet = this.wet ??= new Uint8Array(n);
    wet.set(kind);
    if (this.free) {
      const at = (i, j) => wet[Math.min(nx - 1, Math.max(0, i)) + nx * Math.min(ny - 1, Math.max(0, j))];
      for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
        const c = i + nx * j;
        if (!wet[c]) continue;
        let ok = 0;
        if (this.rule >= 2) { for (let b = -1; b <= 0 && !ok; b++) for (let a = -1; a <= 0 && !ok; a++) ok = at(i + a, j + b) && at(i + a + 1, j + b) && at(i + a, j + b + 1) && at(i + a + 1, j + b + 1); }
        else ok = (i > 0 && wet[c - 1]) || (i < nx - 1 && wet[c + 1]) || (j > 0 && wet[c - nx]) || (j < ny - 1 && wet[c + nx]);
        kind[c] = ok ? 1 : 0;
      }
      if (this.rule === 3) {
        const more = [];
        for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) { const c = i + nx * j; if (wet[c] && !kind[c] && ((i > 0 && kind[c - 1]) || (i < nx - 1 && kind[c + 1]) || (j > 0 && kind[c - nx]) || (j < ny - 1 && kind[c + nx]))) more.push(c); }
        for (const c of more) kind[c] = 1;
      }
    }
    // Water outside the solved cells is at their surface (2) in a cell at
    // the dry end of a crossed link, where the crossing counts it; free (3)
    // anywhere else.
    for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      const c = i + nx * j;
      cls[c] = kind[c] ? 1 : !(f[c] > 0) ? 0 : !this.free || (i > 0 && kind[c - 1]) || (i < nx - 1 && kind[c + 1]) || (j > 0 && kind[c - nx]) || (j < ny - 1 && kind[c + nx]) ? 2 : 3;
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
    // Bodies: the sets of solved cells joined through faces. The solve
    // leaves Phi of each body free by a constant.
    const lab = this.lab ??= new Int32Array(n), stack = [];
    lab.fill(-1);
    let nb = 0;
    for (let s = 0; s < n; s++) {
      if (!kind[s] || lab[s] >= 0) continue;
      lab[s] = nb; stack.push(s);
      while (stack.length) {
        const c = stack.pop(), i = c % nx;
        if (i > 0 && kind[c - 1] && lab[c - 1] < 0) { lab[c - 1] = nb; stack.push(c - 1); }
        if (i < nx - 1 && kind[c + 1] && lab[c + 1] < 0) { lab[c + 1] = nb; stack.push(c + 1); }
        if (c >= nx && kind[c - nx] && lab[c - nx] < 0) { lab[c - nx] = nb; stack.push(c - nx); }
        if (c + nx < n && kind[c + nx] && lab[c + nx] < 0) { lab[c + nx] = nb; stack.push(c + nx); }
      }
      nb++;
    }
    this.bodies = nb;
  }
  // The mean of the crossings around each corner, and of their psi. A wall
  // mirrors the links.
  hubs() {
    const { nx, ny, XU, YV, psU, psV, hub, hubx, huby, hubp } = this, NV = nx + 1;
    for (let J = 0; J <= ny; J++) for (let I = 0; I <= nx; I++) {
      const v = I + NV * J;
      let sx = 0, sy = 0, sp = 0, cnt = 0;
      const add = (x, y, p) => { sx += x; sy += y; sp += p; cnt++; };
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
    }
  }
  // The solve with one value of the potential at each dry cell next to a
  // wet one. Along a crossed link from the wet cell c to the dry cell d the
  // potential is the parabola through the cell behind c, c and d; it should
  // pass through psi at the crossing. A dry cell with several wet cells
  // around it has several such parabolas and one value E_d: the one for
  // which they miss their crossings least in the sum of squares. With one
  // link this is the face of Shortley and Weller. The row of a wet cell is
  // the plain five-point Laplacian over wet and dry neighbours.
  settle(kick = 0) {
    const { nx, ny, n, phi, kind, x, dx, FU, FV, KU, KV, thU, thV, psU, psV, lab } = this;
    const diag = this.diag ??= new Float64Array(n), b = this.b ??= new Float64Array(n);
    const first = this.lk0 ??= new Int32Array(n + 1), L = this.lk ??= [];
    L.length = 0; diag.fill(0); b.fill(0);
    const ST = [1, nx], TH = [thU, thV], PS = [psU, psV], sums = [0, 0, 0, 0];
    // the links of each dry cell: c, b (-1 a wall, -2 a crossing), L_d / sum, L_c, L_b, psi, psi behind.
    // The sum is over the links to one body: two bodies that have not met
    // hold potentials that differ by a constant nothing has set.
    for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      const d = i + nx * j;
      first[d] = L.length;
      if (kind[d]) continue;
      for (let ax = 0; ax < 2; ax++) for (let sg = -1; sg <= 1; sg += 2) {
        const p = (ax ? j : i) + sg, lim = ax ? ny : nx, st = ST[ax];
        if (p < 0 || p >= lim) continue;
        const c = d + sg * st;
        if (!kind[c]) continue;
        const up = sg > 0 ? c : d, th = TH[ax][up], ps = PS[ax][up], pb = p + sg;
        let bk = -1, hl = 1, psb = 0;
        if (pb >= 0 && pb < lim) { bk = c + sg * st; if (!kind[bk]) { const ub = sg > 0 ? bk : c; hl = TH[ax][ub]; psb = PS[ax][ub]; bk = -2; } }
        L.push(c, bk, th * (hl + th) / (hl + 1), (1 - th) * (th + hl) / hl, -th * (1 - th) / (hl * (hl + 1)), ps, psb);
      }
      for (let q = first[d], e = 0; q < L.length; q += 7, e++) { let sum = 0; for (let r = first[d]; r < L.length; r += 7) if (lab[L[r]] === lab[L[q]]) sum += L[r + 2] * L[r + 2]; sums[e] = sum; }
      for (let q = first[d], e = 0; q < L.length; q += 7, e++) L[q + 2] /= sums[e];
    }
    first[n] = L.length;
    // rows
    const rows = this.rows ??= []; rows.length = 0;
    const rp = this.rp ??= new Int32Array(n + 1);
    let cells = 0;
    for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      const c = i + nx * j;
      rp[c] = rows.length >> 1;
      if (!kind[c]) continue;
      cells++;
      const add = (col, v) => { if (col === c) diag[c] += v; else rows.push(col, v); };
      for (let ax = 0; ax < 2; ax++) for (let sg = -1; sg <= 1; sg += 2) {
        const p = (ax ? j : i) + sg;
        if (p < 0 || p >= (ax ? ny : nx)) continue;
        const m = c + sg * ST[ax];
        diag[c] += 1;
        if (kind[m]) { rows.push(m, -1); continue; }
        for (let q = first[m]; q < first[m + 1]; q += 7) {
          if (lab[L[q]] !== lab[c]) continue;
          const w = L[q + 2], bk = L[q + 1];
          add(L[q], w * L[q + 3]);
          if (bk >= 0) add(bk, w * L[q + 4]); else if (bk === -1) add(L[q], w * L[q + 4]); else b[c] -= w * L[q + 4] * L[q + 6];
          b[c] += w * L[q + 5];
        }
      }
    }
    rp[n] = rows.length >> 1;
    if (!this.rc || this.rc.length < rows.length >> 1) { this.rc = new Int32Array(rows.length); this.rv = new Float64Array(rows.length); }
    const { rc, rv } = this;
    for (let q = 0; q < rows.length; q += 2) { rc[q >> 1] = rows[q]; rv[q >> 1] = rows[q + 1]; }
    for (let c = 0; c < n; c++) x[c] = kind[c] ? phi[c] : 0;
    this.bicg(diag, rp, rc, rv, b, x);
    for (let c = 0; c < n; c++) phi[c] = kind[c] ? x[c] : 0;
    this.cells = cells; this.work += cells;
    // The potential of each body at the cells around it: up to four bodies a cell.
    const mn = this.mn ??= new Uint8Array(n), mb = this.mb ??= new Int32Array(4 * n), mv = this.mv ??= new Float64Array(4 * n);
    const put = (c, body, v) => { const q = mn[c]; if (q < 4) { mb[4 * c + q] = body; mv[4 * c + q] = v; mn[c] = q + 1; } };
    const get = (c, body) => { for (let q = 4 * c, e = q + mn[c]; q < e; q++) if (mb[q] === body) return mv[q]; return NaN; };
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
    for (let pass = 0; pass < 2; pass++) {
      const got = [];
      for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
        const d = i + nx * j;
        if (kind[d]) continue;
        for (let nb = 0; nb < 4; nb++) {
          const pn = (nb & 2 ? j : i) + (nb & 1 ? 1 : -1);
          if (pn < 0 || pn >= (nb & 2 ? ny : nx)) continue;
          const m = d + (nb & 1 ? 1 : -1) * ST[nb >> 1];
          for (let e = 4 * m, end = e + mn[m]; e < end; e++) {
            const body = mb[e];
            if (get(d, body) === get(d, body)) continue;
            let seen = false; for (let q = 0; q < got.length; q += 3) if (got[q] === d && got[q + 1] === body) { seen = true; break; }
            if (seen) continue;
            let best = 0, s = 0, cnt = 0;
            for (let ax = 0; ax < 2; ax++) for (let sg = -1; sg <= 1; sg += 2) {
              const p = ax ? j : i, lim = ax ? ny : nx, st = sg * ST[ax];
              if (p + sg < 0 || p + sg >= lim) continue;
              const e1 = get(d + st, body);
              if (e1 !== e1) continue;
              let ord = 1, v = e1;
              if (p + 2 * sg >= 0 && p + 2 * sg < lim) { const e2 = get(d + 2 * st, body); if (e2 === e2) { ord = 2; v = 2 * e1 - e2; if (p + 3 * sg >= 0 && p + 3 * sg < lim) { const e3 = get(d + 3 * st, body); if (e3 === e3) { ord = 3; v = 3 * e1 - 3 * e2 + e3; } } } }
              if (ord > best) { best = ord; s = 0; cnt = 0; }
              if (ord === best) { s += v; cnt++; }
            }
            if (cnt) got.push(d, body, s / cnt);
          }
        }
      }
      for (let q = 0; q < got.length; q += 3) put(got[q], got[q + 1], got[q + 2]);
    }
    // The faces of the wet cells are those of the transport. A face between
    // two dry cells is in the air above the water it carries, where the
    // continued potential has every short wave larger than at the surface,
    // so the transport takes the velocity at the surface instead: at the
    // corners' means of crossings.
    FU.fill(0); FV.fill(0); KU.fill(0); KV.fill(0);
    const k = 1 / (dx * dx);
    for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      const c = i + nx * j;
      if (!kind[c]) continue;
      if (i > 0) { FU[c] = (phi[c] - get(c - 1, lab[c])) * k; KU[c] = 1; }
      if (i < nx - 1) { FU[c + 1] = (get(c + 1, lab[c]) - phi[c]) * k; KU[c + 1] = 1; }
      if (j > 0) { FV[c] = (phi[c] - get(c - nx, lab[c])) * k; KV[c] = 1; }
      if (j < ny - 1) { FV[c + nx] = (get(c + nx, lab[c]) - phi[c]) * k; KV[c + nx] = 1; }
    }
    // the velocity at each crossing, for the half part, and at each corner
    const { XU, YV, cUx, cUy, cVx, cVy, hub, hubx, huby, hu, hv } = this, NV = nx + 1;
    hu.fill(0); hv.fill(0);
    const cnt = this.hcnt ??= new Uint8Array(this.nv);
    cnt.fill(0);
    const at = (v, body) => { if (!hub[v]) return; this.velocity(hubx[v], huby[v], body); hu[v] += this.iu / dx; hv[v] += this.iv / dx; cnt[v]++; };
    for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      const c = i + nx * j;
      if (XU[c] === XU[c]) { const body = lab[kind[c] ? c : c - 1]; this.velocity(XU[c], j + 0.5, body); cUx[c] = this.iu / dx; cUy[c] = this.iv / dx; at(i + NV * j, body); at(i + NV * (j + 1), body); }
      if (YV[c] === YV[c]) { const body = lab[kind[c] ? c : c - nx]; this.velocity(i + 0.5, YV[c], body); cVx[c] = this.iu / dx; cVy[c] = this.iv / dx; at(i + NV * j, body); at(i + 1 + NV * j, body); }
    }
    for (let v = 0; v < this.nv; v++) if (cnt[v]) { hu[v] /= cnt[v]; hv[v] /= cnt[v]; }
    this.outer(kick);
  }
  // BiCGStab over the wet cells with one symmetric Gauss-Seidel sweep as
  // the preconditioner. Stops when the largest residual over its diagonal
  // is tol times the largest right side over its diagonal.
  bicg(diag, rp, rc, rv, b, x) {
    const { n, kind } = this;
    const W = this.bw ??= Array.from({ length: 7 }, () => new Float64Array(n)), [r, r0, p, v, sv, t, y] = W;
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
  // The faces the solve does not give, and the velocity of each cell.
  outer(kick) {
    const { nx, ny, FU, FV, KU, KV, dx, hub, hu, hv } = this, NV = nx + 1;
    // Links between dry cells: the velocity of the surface at their two
    // sides, then the mean of the known parallel links next to them.
    const edge = [];
    for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      const c = i + nx * j;
      if (i > 0 && !KU[c]) { const lo = i + NV * j, hi = lo + NV, m = (hub[lo] ? 1 : 0) + (hub[hi] ? 1 : 0); if (m) edge.push(0, c, ((hub[lo] ? hu[lo] : 0) + (hub[hi] ? hu[hi] : 0)) / m); }
      if (j > 0 && !KV[c]) { const le = i + NV * j, ri = le + 1, m = (hub[le] ? 1 : 0) + (hub[ri] ? 1 : 0); if (m) edge.push(1, c, ((hub[le] ? hv[le] : 0) + (hub[ri] ? hv[ri] : 0)) / m); }
    }
    for (let q = 0; q < edge.length; q += 3) { if (edge[q]) { FV[edge[q + 1]] = edge[q + 2]; KV[edge[q + 1]] = 2; } else { FU[edge[q + 1]] = edge[q + 2]; KU[edge[q + 1]] = 2; } }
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
    // The velocity of the water of each solved cell and each cell at the
    // surface: the mean of its faces. Free water keeps its own.
    const { cls, ux, uy, f } = this;
    for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      const c = i + nx * j;
      if (cls[c] !== 1 && cls[c] !== 2) continue;
      let su = 0, mu = 0, sv = 0, mv = 0;
      if (i === 0) mu++; else if (KU[c]) { su += FU[c]; mu++; }
      if (i === nx - 1) mu++; else if (KU[c + 1]) { su += FU[c + 1]; mu++; }
      if (j === 0) mv++; else if (KV[c]) { sv += FV[c]; mv++; }
      if (j === ny - 1) mv++; else if (KV[c + nx]) { sv += FV[c + nx]; mv++; }
      if (mu) ux[c] = su / mu;
      if (mv) uy[c] = sv / mv;
    }
    // A face of a free cell that is neither a face of the solve nor at the
    // surface: the velocity of the water on its two sides, by mass. kick is
    // the time gravity has acted on the free water since its velocity was
    // stored.
    const fall = this.g / dx * kick;
    for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      const c = i + nx * j;
      for (let tag = 0; tag < 2; tag++) {
        if ((tag ? j : i) === 0) continue;
        const a = c - (tag ? nx : 1), K = tag ? KV : KU;
        if (K[c] === 1 || K[c] === 2 || (cls[a] !== 3 && cls[c] !== 3)) continue;
        const wa = cls[a] ? f[a] : 0, wc = cls[c] ? f[c] : 0, U = tag ? uy : ux;
        const va = U[a] - (tag && cls[a] === 3 ? fall : 0), vc = U[c] - (tag && cls[c] === 3 ? fall : 0);
        (tag ? FV : FU)[c] = (wa * va + wc * vc) / (wa + wc); K[c] = 4;
      }
    }
  }
  // The velocity (m/s) at the point nearest() left.
  along() { this.velocity(this.px, this.py, this.pb); }
  // The velocity (m/s) at the point (x, y), in cells: each component linear
  // between the four links around the point that carry it. Walls mirror.
  velocity(x, y, body) {
    const { nx, ny, dx, mn, mb, mv } = this, k = 1 / dx;
    const get = (c) => { for (let q = 4 * c, e = q + mn[c]; q < e; q++) if (mb[q] === body) return mv[q]; return NaN; };
    for (let tag = 0; tag < 2; tag++) {
      const p = tag ? x - 0.5 : x, q = tag ? y : y - 0.5, i0 = Math.floor(p), j0 = Math.floor(q), tx = p - i0, ty = q - j0, st = tag ? nx : 1;
      let s = 0, w = 0;
      for (let b = 0; b < 2; b++) for (let a = 0; a < 2; a++) {
        const wt = (a ? tx : 1 - tx) * (b ? ty : 1 - ty);
        if (!(wt > 0)) continue;
        let i = i0 + a, j = j0 + b;
        if (tag) { if (i < 0) i = -1 - i; else if (i >= nx) i = 2 * nx - 1 - i; if (j <= 0 || j >= ny) { w += wt; continue; } }
        else { if (j < 0) j = -1 - j; else if (j >= ny) j = 2 * ny - 1 - j; if (i <= 0 || i >= nx) { w += wt; continue; } }
        const c = i + nx * j, hi = get(c), lo = get(c - st);
        if (hi === hi && lo === lo) { s += wt * (hi - lo); w += wt; }
      }
      const v = w > 0 ? s / w * k : 0;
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
    let tag = 0, cell = 0;
    const piece = (x0, y0, p0, h, body) => {
      if (!ohub[h]) return;
      const ex = ohubx[h] - x0, ey = ohuby[h] - y0, l2 = ex * ex + ey * ey;
      const t = l2 > 1e-24 ? Math.min(1, Math.max(0, ((qx - x0) * ex + (qy - y0) * ey) / l2)) : 0;
      const x = x0 + t * ex, y = y0 + t * ey, d2 = (qx - x) ** 2 + (qy - y) ** 2;
      if (d2 < best) { best = d2; this.px = x; this.py = y; this.pp = p0 + t * (ohubp[h] - p0); this.pb = body; this.pc = cell; this.ptag = tag; this.pt = t; this.ph = h; }
    };
    // first the pieces that face the same way, then, if there is none, any piece
    for (let any = 0; any < 2 && best === Infinity; any++) for (let j = Math.max(0, j0 - 2); j <= Math.min(ny - 1, j0 + 2); j++) for (let i = Math.max(0, i0 - 2); i <= Math.min(nx - 1, i0 + 2); i++) {
      const c = i + nx * j;
      tag = 0; cell = c;
      if (oXU[c] === oXU[c] && (any || oUx[c] * ax + oUy[c] * ay > -0.5)) { piece(oXU[c], j + 0.5, opU[c], i + NV * j, this.obU[c]); piece(oXU[c], j + 0.5, opU[c], i + NV * (j + 1), this.obU[c]); }
      tag = 1;
      if (oYV[c] === oYV[c] && (any || oVx[c] * ax + oVy[c] * ay > -0.5)) { piece(i + 0.5, oYV[c], opV[c], i + NV * j, this.obV[c]); piece(i + 0.5, oYV[c], opV[c], i + 1 + NV * j, this.obV[c]); }
    }
    return best < Infinity;
  }
  // Gives the water above the height `above` (cells) the velocity (u, v) in
  // m/s: psi = u x + v y on its surface, and the same velocity to its free
  // water.
  launch(u, v, above = -Infinity) {
    const { nx, ny, dx, XU, YV, psU, psV } = this;
    this.start();
    for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      const c = i + nx * j;
      if (XU[c] === XU[c] && j + 0.5 > above) psU[c] = dx * (u * XU[c] + v * (j + 0.5));
      if (YV[c] === YV[c] && YV[c] > above) psV[c] = dx * (u * (i + 0.5) + v * YV[c]);
      if (j + 0.5 > above) { this.ux[c] = u / dx; this.uy[c] = v / dx; }
    }
    this.hubs(); this.settle();
  }
  // The transport of the base class, with one addition. A cell that is not
  // solved has no pressure to keep water out, so the water that would fill
  // it past 1 stays in the cells it was leaving.
  advect(d, cc) {
    const { nx, ny, n, f } = this, W = d === 0 ? this.U : this.V, st = d === 0 ? 1 : nx;
    const flux = this.flux ??= new Float64Array(n);
    this.normals();
    for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      const c = i + nx * j, s = W[c];
      flux[c] = s > 0 ? this.strip(c - st, d, 1, s) : s < 0 ? -this.strip(c, d, -1, -s) : 0;
    }
    for (let pass = 0; pass < 2; pass++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      const c = i + nx * j, last = d === 0 ? i === nx - 1 : j === ny - 1;
      if (cc[c]) continue;
      const lo = flux[c], hi = last ? 0 : flux[c + st], into = Math.max(lo, 0) + Math.max(-hi, 0), out = Math.max(-lo, 0) + Math.max(hi, 0);
      if (!(f[c] + into - out > 1) || !(into > 0)) continue;
      const k = Math.max(0, (1 - f[c] + out) / into);
      if (lo > 0) flux[c] = lo * k;
      if (hi < 0) flux[c + st] = hi * k;
      this.held = (this.held || 0) + into * (1 - k);
    }
    for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      const c = i + nx * j, last = d === 0 ? i === nx - 1 : j === ny - 1;
      const out = last ? 0 : flux[c + st], so = last ? 0 : W[c + st];
      f[c] += flux[c] - out + cc[c] * (so - W[c]);
    }
  }
  // The normal of each cut cell: of the six lines whose slope is a
  // difference of the sums of f over the three columns or the three rows
  // around the cell (backward, centred, forward), the one that, holding
  // the cell's own f, leaves the smallest sum of squared differences from f
  // over the cells around it (ELVIRA, Pilliod and Puckett 2004). One of the
  // six is exact for a straight surface, which the 3 x 3 gradient of f
  // (Youngs) is not: its error in the wet length of a face does not shrink
  // with the grid, and where the water runs along the surface the fluxes
  // leave a ripple a few cells long that grows with the distance run.
  // Cells past a wall are left out of the sums of squares.
  normals() {
    super.normals();
    if (!this.elvira) return;
    const { nx, ny, f, mx, my } = this, col = [0, 0, 0], row = [0, 0, 0];
    for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      const c = i + nx * j, fc = f[c];
      if (!(fc > 1e-10 && fc < 1 - 1e-10)) continue;
      const F = (a, b) => f[this.at(i + a, j + b)];
      for (let q = 0; q < 3; q++) { col[q] = F(q - 1, -1) + F(q - 1, 0) + F(q - 1, 1); row[q] = F(-1, q - 1) + F(0, q - 1) + F(1, q - 1); }
      // water below (sy = 1) or above, to the left (sx = 1) or the right
      const sy = row[0] >= row[2] ? 1 : -1, sx = col[0] >= col[2] ? 1 : -1;
      let best = Infinity, bx = mx[c], by = my[c];
      for (let q = 0; q < 6; q++) {
        let ax, ay;
        if (q < 3) { const m = q === 0 ? col[1] - col[0] : q === 1 ? 0.5 * (col[2] - col[0]) : col[2] - col[1]; ax = -sy * m * sy; ay = sy; }
        else { const m = q === 3 ? row[1] - row[0] : q === 4 ? 0.5 * (row[2] - row[0]) : row[2] - row[1]; ax = sx; ay = -sx * m * sx; }
        // columns hold sy times the height: the surface y = sy m x has the normal sy (-sy m, 1)
        const sum = Math.abs(ax) + Math.abs(ay), m1 = Math.abs(ax) / sum, m2 = Math.abs(ay) / sum, ex = ax >= 0 ? 1 : -1, ey = ay >= 0 ? 1 : -1;
        const alpha = Luke2D.alphaOf(m1, m2, fc);
        let err = 0;
        for (let b = -1; b <= 1; b++) for (let a = -1; a <= 1; a++) {
          if ((a === 0 && b === 0) || i + a < 0 || i + a >= nx || j + b < 0 || j + b >= ny) continue;
          const d = Luke2D.area(m1, m2, alpha - m1 * a * ex - m2 * b * ey) - f[c + a + nx * b];
          err += d * d;
        }
        if (err < best) { best = err; bx = ax; by = ay; }
      }
      mx[c] = bx; my[c] = by;
    }
  }
  start() { if (!this.started) { this.geometry(); this.hubs(); this.settle(); this.started = true; } }
  faces(dt) {
    const { n, FU, FV } = this, U = this.U ??= new Float64Array(n), V = this.V ??= new Float64Array(n);
    this.start();
    for (let c = 0; c < n; c++) { U[c] = FU[c] * dt; V[c] = FV[c] * dt; }
  }
  // Kinetic energy and momentum from the faces (each face's velocity times
  // the water in the unit square around it), potential energy with the
  // centroid of the water under each cell's PLIC line, volume, the volume of
  // the free water.
  energy() {
    this.start();
    const { nx, ny, f, g, dx, KU, KV, FU, FV } = this;
    let pe = 0, vol = 0, t2 = 0, px = 0, py = 0, fv = 0;
    for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      const c = i + nx * j;
      vol += f[c];
      if (this.cls[c] === 3) fv += f[c];
      if (f[c] >= 1) pe += j + 0.5;
      else if (f[c] > 0) { let below = 0; for (let q = 0; q < 8; q++) below += this.strip(c, 1, -1, (q + 0.5) / 8) / 8; pe += j * f[c] + f[c] - below; }
      // each face's velocity, and its square, times the water in the unit square around it
      if (i > 0 && KU[c]) { const w = this.strip(c - 1, 0, 1, 0.5) + this.strip(c, 0, -1, 0.5); t2 += FU[c] ** 2 * w; px += FU[c] * w; }
      if (j > 0 && KV[c]) { const w = this.strip(c - nx, 1, 1, 0.5) + this.strip(c, 1, -1, 0.5); t2 += FV[c] ** 2 * w; py += FV[c] * w; }
    }
    const ke = 0.5 * t2 * dx ** 4;
    return { ke, ke2: ke, pe: pe * g * dx * dx * dx, vol: vol * dx * dx, free: fv * dx * dx, px: px * dx ** 3, py: py * dx ** 3 };
  }
  // The fastest face with water on one of its sides (cells per second).
  fastest() {
    const { nx, n, f, FU, FV } = this;
    this.start();
    let top = 0;
    for (let c = 0; c < n; c++) {
      if (c % nx > 0 && (f[c] > 0 || f[c - 1] > 0)) top = Math.max(top, Math.abs(FU[c]));
      if (c >= nx && (f[c] > 0 || f[c - nx] > 0)) top = Math.max(top, Math.abs(FV[c]));
    }
    return top;
  }
  // One step of length dt, in parts that keep the fastest face below the
  // share cfl of a cell.
  step(dt) {
    let left = dt;
    while (left > 1e-15) {
      const top = this.fastest();
      const part = Math.min(left, top > 0 ? this.cfl / top : left);
      this.part(part); left -= part;
    }
  }
  // One part. Along the path of a surface point from P at t to Q at t + dt
  // the pressure is zero, so
  //   psi(Q, t + dt) = psi(P, t) - dt (|u|^2 / 2 + g y) + u . (Q - P)
  // with u and y at the middle of the path.
  part(dt) {
    const { nx, ny, n, f, kind, g, dx, XU, YV, psU, psV, nUx, nUy, nVx, nVy } = this;
    this.start();
    const cc = this.cc ??= new Float64Array(n);
    for (let c = 0; c < n; c++) cc[c] = kind[c];
    this.oXU.set(XU); this.oYV.set(YV); this.opU.set(psU); this.opV.set(psV); this.oUx.set(nUx); this.oUy.set(nUy); this.oVx.set(nVx); this.oVy.set(nVy);
    this.ohub.set(this.hub); this.ohubx.set(this.hubx); this.ohuby.set(this.huby); this.ohubp.set(this.hubp);
    const { cls, ocls, ux, uy, ux0, uy0, pu, pv } = this;
    ocls.set(cls);
    // the body of each crossing before the part, and the cells of each body
    const I32 = () => new Int32Array(n), F64 = () => new Float64Array(n);
    const obU = this.obU ??= I32(), obV = this.obV ??= I32(), srcU = this.srcU ??= I32(), srcV = this.srcV ??= I32();
    const cuU = this.cuU ??= F64(), cvU = this.cvU ??= F64(), cuV = this.cuV ??= F64(), cvV = this.cvV ??= F64(), size = [];
    for (let c = 0; c < n; c++) {
      const l = this.lab[c];
      if (l >= 0) size[l] = (size[l] || 0) + 1;
      obU[c] = XU[c] === XU[c] ? (l >= 0 ? l : this.lab[c - 1]) : -1;
      obV[c] = YV[c] === YV[c] ? (l >= 0 ? l : this.lab[c - nx]) : -1;
    }
    let ids = this.bodies;
    // 1. The velocities half a part later, on the same wet cells: at a
    // fixed point Phi changes at the rate -(|u|^2 / 2 + g y), so the
    // crossings as they are take half a part of it and the solve is
    // repeated. Its faces sum to zero on the same cells as before.
    const half = (x, y, cu, cv, c) => {
      this.iu = cu[c] * dx; this.iv = cv[c] * dx;
      return 0.5 * dt * (0.5 * (this.iu * this.iu + this.iv * this.iv) + dx * (g * y + this.gx * x));
    };
    const hU = this.hU ??= new Float64Array(n), hV = this.hV ??= new Float64Array(n);
    for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      const c = i + nx * j;
      hU[c] = XU[c] === XU[c] ? half(XU[c], j + 0.5, this.cUx, this.cUy, c) : 0;
      hV[c] = YV[c] === YV[c] ? half(i + 0.5, YV[c], this.cVx, this.cVy, c) : 0;
    }
    for (let c = 0; c < n; c++) { psU[c] -= hU[c]; psV[c] -= hV[c]; }
    this.hubs(); this.settle(0.5 * dt);
    // 2. Transport with them. The water that passes a face takes the
    // momentum of the cell it leaves with it.
    this.faces(dt);
    const fall = g / dx * dt;
    const fm = this.fm ??= new Float64Array(n), fpu = this.fpu ??= new Float64Array(n), fpv = this.fpv ??= new Float64Array(n), per = this.per ??= Array.from({ length: 5 }, () => new Float64Array(n));
    for (let c = 0; c < n; c++) {
      ux0[c] = ux[c]; uy0[c] = uy[c] - (cls[c] === 3 ? 0.5 * fall : 0); pu[c] = f[c] * ux0[c]; pv[c] = f[c] * uy0[c];
      fm[c] = cls[c] === 3 ? f[c] : 0; fpu[c] = fm[c] * ux0[c]; fpv[c] = fm[c] * uy0[c];
    }
    // fm, fpu, fpv: the part of the water of a cell that was free before
    // the part, and its momentum.
    const all = [pu, pv, fm, fpu, fpv];
    const move = (d) => {
      for (let c = 0; c < n; c++) { const m = f[c]; for (let q = 0; q < 5; q++) per[q][c] = m > 0 ? all[q][c] / m : 0; }
      this.advect(d, cc);
      const flux = this.flux, st = d ? nx : 1;
      for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
        const c = i + nx * j, w = flux[c];
        if ((d ? j : i) === 0 || w === 0) continue;
        const from = w > 0 ? c - st : c;
        for (let q = 0; q < 5; q++) { const t = w * per[q][from]; all[q][c] += t; all[q][c - st] -= t; }
      }
    };
    if (this.sweep++ & 1) { move(1); move(0); } else { move(0); move(1); }
    let lost = 0;
    for (let c = 0; c < n; c++) { if (f[c] < 0) { lost -= f[c]; f[c] = 0; } else if (f[c] > 1) { lost += f[c] - 1; f[c] = 1; } }
    this.clipped = (this.clipped || 0) + lost;
    // 3. The new crossings, and psi carried to them from the polyline
    // before the part, with the velocities of 1.
    this.geometry();
    // The velocity of the water now in each cell, from its momentum; free
    // water takes the second half of gravity. A wall stops what moves into it.
    for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      const c = i + nx * j;
      if (!(f[c] > 1e-12)) { ux[c] = uy[c] = 0; continue; }
      let u = pu[c] / f[c], v = pv[c] / f[c] - (cls[c] === 3 ? 0.5 * fall : 0);
      if (cls[c] === 3) { if (i === 0) u = Math.max(0, u); if (i === nx - 1) u = Math.min(0, u); if (j === 0) v = Math.max(0, v); if (j === ny - 1) v = Math.min(0, v); }
      ux[c] = u; uy[c] = v;
    }
    // Each crossing keeps the body its psi came from and the velocity there.
    const carry = (qx, qy, ax, ay) => {
      this.pb = -1; this.iu = this.iv = 0;
      if (!this.nearest(qx, qy, ax, ay)) return NaN;
      this.along();
      const u = this.iu, v = this.iv;
      return this.pp - dt * (0.5 * (u * u + v * v) + 0.5 * dx * (g * (this.py + qy) + this.gx * (this.px + qx))) + dx * (u * (qx - this.px) + v * (qy - this.py));
    };
    // A crossing at a solved cell all of whose water was free before the
    // part has no surface it moved from, even when another body's surface
    // is near: it is new (orU, orV), and gets psi from its own water below.
    const orU = this.orU ??= new Uint8Array(n), orV = this.orV ??= new Uint8Array(n);
    const fresh = (w) => fm[w] > (1 - 1e-9) * f[w];
    const todo = [];
    this.orphans ??= 0;
    for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      const c = i + nx * j;
      psU[c] = 0; psV[c] = 0; orU[c] = 0; orV[c] = 0;
      if (XU[c] === XU[c]) { psU[c] = fresh(kind[c] ? c : c - 1) ? NaN : carry(XU[c], j + 0.5, nUx[c], nUy[c]); srcU[c] = this.pb; cuU[c] = this.iu; cvU[c] = this.iv; if (psU[c] !== psU[c]) { orU[c] = 1; todo.push(c, 0); this.orphans++; } }
      if (YV[c] === YV[c]) { psV[c] = fresh(kind[c] ? c : c - nx) ? NaN : carry(i + 0.5, YV[c], nVx[c], nVy[c]); srcV[c] = this.pb; cuV[c] = this.iu; cvV[c] = this.iv; if (psV[c] !== psV[c]) { orV[c] = 1; todo.push(c, 1); this.orphans++; } }
    }
    // A body none of whose crossings has a source was free water before the
    // part: velocities by cell, which need not be the gradient of anything.
    // Its potential is the one whose differences between its cells miss
    // those velocities least in the sum of squares, and psi at a crossing
    // is that potential taken from the cell to the crossing with the cell's
    // velocity. psi taken from crossing to crossing instead depends on the
    // path (links3d.mjs).
    if (todo.length) {
      const lab = this.lab, state = new Uint8Array(this.bodies), loc = this.loc ??= new Int32Array(n);
      const wetOf = (c, tag) => kind[c] ? c : c - (tag ? nx : 1);
      for (let c = 0; c < n; c++) { if (XU[c] === XU[c]) state[lab[wetOf(c, 0)]] |= psU[c] === psU[c] ? 1 : 2; if (YV[c] === YV[c]) state[lab[wetOf(c, 1)]] |= psV[c] === psV[c] ? 1 : 2; }
      for (let b = 0; b < this.bodies; b++) {
        if (state[b] !== 2) continue;
        const cells = [];
        for (let c = 0; c < n; c++) if (lab[c] === b) { loc[c] = cells.length; cells.push(c); }
        const m = cells.length, uc = new Float64Array(2 * m), rhs = new Float64Array(m), x = new Float64Array(m), r = new Float64Array(m), p = new Float64Array(m), Ap = new Float64Array(m);
        for (let e = 0; e < m; e++) { const c = cells[e]; uc[2 * e] = pu[c] / f[c]; uc[2 * e + 1] = pv[c] / f[c] - 0.5 * fall * fm[c] / f[c]; }
        const nbr = (c, a, sg) => { const q = (a ? Math.floor(c / nx) : c % nx) + sg, st = a ? nx : 1; return q >= 0 && q < (a ? ny : nx) && lab[c + sg * st] === b ? loc[c + sg * st] : -1; };
        for (let e = 0; e < m; e++) for (let a = 0; a < 2; a++) for (let sg = -1; sg <= 1; sg += 2) { const o = nbr(cells[e], a, sg); if (o >= 0) rhs[e] -= sg * 0.5 * (uc[2 * e + a] + uc[2 * o + a]); }
        const mul = (v, out) => { for (let e = 0; e < m; e++) { let t = 0; for (let a = 0; a < 2; a++) for (let sg = -1; sg <= 1; sg += 2) { const o = nbr(cells[e], a, sg); if (o >= 0) t += v[e] - v[o]; } out[e] = t; } };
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
        for (let t = todo.length - 2; t >= 0; t -= 2) {
          const c = todo[t], tag = todo[t + 1], w = wetOf(c, tag);
          if (lab[w] !== b) continue;
          const e = loc[w], i = c % nx, j = (c - i) / nx, qx = tag ? i + 0.5 : XU[c], qy = tag ? YV[c] : j + 0.5;
          const val = dx * dx * (x[e] + uc[2 * e] * (qx - (w % nx + 0.5)) + uc[2 * e + 1] * (qy - (Math.floor(w / nx) + 0.5)));
          if (tag) { psV[c] = val; srcV[c] = id; cuV[c] = uc[2 * e] * dx; cvV[c] = uc[2 * e + 1] * dx; } else { psU[c] = val; srcU[c] = id; cuU[c] = uc[2 * e] * dx; cvU[c] = uc[2 * e + 1] * dx; }
          todo.splice(t, 2);
        }
        this.made = (this.made || 0) + 1;
      }
    }
    // A crossing with no surface near it before the part, on a body that
    // has others with one, is on water that was free. It takes psi from the
    // nearest crossing that has one, along the velocity of its own water,
    // and that crossing's body.
    let wu = 0, wv = 0;
    const own = (c, tag) => {
      const a = c - (tag ? nx : 1), fr = ocls[a] === 3 ? a : ocls[c] === 3 ? c : -1, w = kind[a] ? a : c;
      wu = fr >= 0 ? ux0[fr] : ux[w]; wv = fr >= 0 ? uy0[fr] - 0.5 * fall : uy[w];
    };
    const put = (c, tag, val, src) => { if (tag) { psV[c] = val; srcV[c] = src; cuV[c] = wu * dx; cvV[c] = wv * dx; } else { psU[c] = val; srcU[c] = src; cuU[c] = wu * dx; cvU[c] = wv * dx; } };
    while (todo.length) {
      const got = [];
      for (let q = 0; q < todo.length; q += 2) {
        const c = todo[q], tag = todo[q + 1], i = c % nx, j = (c - i) / nx;
        const qx = tag ? i + 0.5 : XU[c], qy = tag ? YV[c] : j + 0.5;
        let best = Infinity, bx = 0, by = 0, bp = 0, bs = -1;
        for (let jj = Math.max(0, j - 2); jj <= Math.min(ny - 1, j + 2); jj++) for (let ii = Math.max(0, i - 2); ii <= Math.min(nx - 1, i + 2); ii++) {
          const e = ii + nx * jj;
          if (XU[e] === XU[e] && psU[e] === psU[e]) { const d2 = (XU[e] - qx) ** 2 + (jj + 0.5 - qy) ** 2; if (d2 < best) { best = d2; bx = XU[e]; by = jj + 0.5; bp = psU[e]; bs = srcU[e]; } }
          if (YV[e] === YV[e] && psV[e] === psV[e]) { const d2 = (ii + 0.5 - qx) ** 2 + (YV[e] - qy) ** 2; if (d2 < best) { best = d2; bx = ii + 0.5; by = YV[e]; bp = psV[e]; bs = srcV[e]; } }
        }
        if (best === Infinity) continue;
        own(c, tag);
        got.push(q, bp + dx * dx * (wu * (qx - bx) + wv * (qy - by)), bs, wu, wv);
      }
      if (!got.length) { own(todo[0], todo[1]); put(todo[0], todo[1], 0, ids++); todo.splice(0, 2); continue; }
      for (let q = got.length - 5; q >= 0; q -= 5) { const at = got[q]; wu = got[q + 3]; wv = got[q + 4]; put(todo[at], todo[at + 1], got[q + 1], got[q + 2]); todo.splice(at, 2); }
    }
    // Two bodies that were apart before the part each hold psi up to their
    // own constant. Where the surface now runs from one to the other, psi
    // has to be continuous. Around each corner with crossings of two
    // bodies, each crossing's psi is taken to the mean point M of the
    // crossings with its velocity, and the difference there is the
    // constant between the two bodies. The largest body keeps its psi.
    const pairs = new Map(), X = [], Y = [], P = [], S = [], CU = [], CV = [], NV = nx + 1;
    for (let J = 0; J <= ny; J++) for (let I = 0; I <= nx; I++) {
      let k = 0;
      const addU = (c, y) => { if (XU[c] === XU[c]) { X[k] = XU[c]; Y[k] = y; P[k] = psU[c]; S[k] = srcU[c]; CU[k] = cuU[c]; CV[k] = cvU[c]; k++; } };
      const addV = (c, x) => { if (YV[c] === YV[c]) { X[k] = x; Y[k] = YV[c]; P[k] = psV[c]; S[k] = srcV[c]; CU[k] = cuV[c]; CV[k] = cvV[c]; k++; } };
      if (I > 0 && I < nx) { if (J > 0) addU(I + nx * (J - 1), J - 0.5); if (J < ny) addU(I + nx * J, J + 0.5); }
      if (J > 0 && J < ny) { if (I > 0) addV(I - 1 + nx * J, I - 0.5); if (I < nx) addV(I + nx * J, I + 0.5); }
      if (k < 2) continue;
      let Mx = 0, My = 0;
      for (let q = 0; q < k; q++) { Mx += X[q] / k; My += Y[q] / k; }
      for (let a = 0; a < k; a++) for (let b = a + 1; b < k; b++) {
        if (S[a] === S[b]) continue;
        const lo = S[a] < S[b] ? a : b, hi = a + b - lo;
        const at = (q) => P[q] + dx * (CU[q] * (Mx - X[q]) + CV[q] * (My - Y[q]));
        const key = S[lo] + ',' + S[hi], e = pairs.get(key) || [S[lo], S[hi], 0, 0];
        e[2] += at(lo) - at(hi); e[3]++; pairs.set(key, e);
      }
    }
    if (pairs.size) {
      const adj = new Map(), shift = new Map();
      const link = (a, b, d) => { if (!adj.has(a)) adj.set(a, []); adj.get(a).push(b, d); };
      for (const [lo, hi, sum, cnt] of pairs.values()) { link(lo, hi, sum / cnt); link(hi, lo, -sum / cnt); }
      for (const a of [...adj.keys()].sort((p, q) => (size[q] || 0) - (size[p] || 0))) {
        if (shift.has(a)) continue;
        shift.set(a, 0);
        for (const queue = [a]; queue.length;) {
          const b = queue.pop(), l = adj.get(b);
          for (let q = 0; q < l.length; q += 2) if (!shift.has(l[q])) { shift.set(l[q], shift.get(b) + l[q + 1]); queue.push(l[q]); }
        }
      }
      for (let c = 0; c < n; c++) {
        if (XU[c] === XU[c] && shift.has(srcU[c])) psU[c] += shift.get(srcU[c]);
        if (YV[c] === YV[c] && shift.has(srcV[c])) psV[c] += shift.get(srcV[c]);
      }
      this.matched = (this.matched || 0) + pairs.size;
    }
    // Free water that is now in a cell of the surface has joined it. It
    // takes the velocity u of the flow there, and its momentum relative to
    // it, m (u_free - u), is an impulse on the surface. The momentum of a
    // potential flow is the integral of psi n over its surface, so a change
    // of psi on a piece of surface gives momentum along the normal only:
    // the part of the impulse along n passes to psi at the crossings of the
    // cell, each standing for the length dx / |n_axis|. The part along the
    // surface has no potential flow to go to and is lost here. A new
    // crossing already has psi from the free water itself.
    for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      const e = i + nx * j, m = fm[e];
      if (!(m > 1e-14) || cls[e] === 3) continue;
      const uf = fpu[e] / m * dx, vf = (fpv[e] / m - 0.5 * fall) * dx;
      const hasW = XU[e] === XU[e], hasE = i < nx - 1 && XU[e + 1] === XU[e + 1], hasS = YV[e] === YV[e], hasN = j < ny - 1 && YV[e + nx] === YV[e + nx];
      const k = hasW + hasE + hasS + hasN;
      if (!k) { this.sunk = (this.sunk || 0) + m; continue; }
      const hit = (ps, c, qx, qy, ax, ay, along) => {
        if ((ps === psU ? orU : orV)[c] || !this.nearest(qx, qy, ax, ay)) return;
        this.along();
        ps[c] += m / k * dx * ((uf - this.iu) * ax + (vf - this.iv) * ay) * Math.abs(along);
      };
      if (hasW) hit(psU, e, XU[e], j + 0.5, nUx[e], nUy[e], nUx[e]);
      if (hasE) hit(psU, e + 1, XU[e + 1], j + 0.5, nUx[e + 1], nUy[e + 1], nUx[e + 1]);
      if (hasS) hit(psV, e, i + 0.5, YV[e], nVx[e], nVy[e], nVy[e]);
      if (hasN) hit(psV, e + nx, i + 0.5, YV[e + nx], nVx[e + nx], nVy[e + nx], nVy[e + nx]);
      this.landed = (this.landed || 0) + m;
    }
    this.hubs();
    // 4. Phi and the velocities of the new state.
    this.settle();
    this.t += dt; this.steps++;
  }
}
